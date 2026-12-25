import asyncio
import csv
import gc
import logging
import time
from pathlib import Path
import torch

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnablePassthrough
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# ==============================================================================
# 1. Глобальные переменные состояния и настройки
# ==============================================================================
vector_store = None
retriever = None
chunks: list[Document] = []
cross_encoder = None
_embeddings = None
_llm = None

CROSS_ENCODER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Укажите путь к вашему локальному GGUF-файлу TinyLlama Q4
TINYLAMA_Q4_PATH = r""

# ==============================================================================
# 2. Встроенный корпус без PDF
# ==============================================================================
def load_demo_documents() -> list[Document]:
    return [
        Document(
            page_content="Философия — это дисциплина, изучающая наиболее общие принципы бытия, познания, ценностей и человеческого мышления.",
            metadata={"source": "philosophy_intro.txt", "page": 1},
        ),
        Document(
            page_content="Онтология — раздел философии, который изучает природу бытия, существования и фундаментальные категории реальности.",
            metadata={"source": "philosophy_branches.txt", "page": 2},
        ),
        Document(
            page_content="Гносеология (эпистемология) — раздел философии, исследующий природу познания, его границы, источники и критерии истины.",
            metadata={"source": "philosophy_branches.txt", "page": 3},
        ),
        Document(
            page_content="Этика изучает мораль, добро и зло, а также принципы правильного поведения человека в обществе.",
            metadata={"source": "philosophy_branches.txt", "page": 4},
        ),
        Document(
            page_content="Логика исследует формы и законы правильного мышления, способы доказательства и аргументации.",
            metadata={"source": "philosophy_branches.txt", "page": 5},
        ),
        Document(
            page_content="Эстетика занимается изучением прекрасного, искусства и закономерностей художественного восприятия.",
            metadata={"source": "philosophy_branches.txt", "page": 6},
        ),
        Document(
            page_content="RAG (Retrieval-Augmented Generation) объединяет поиск релевантных фрагментов по базе знаний и генерацию ответа с помощью LLM.",
            metadata={"source": "rag_notes.txt", "page": 1},
        ),
        Document(
            page_content="Cross-Encoder оценивает пару (запрос, документ) совместно и используется для точного reranking после первичного поиска.",
            metadata={"source": "rag_notes.txt", "page": 2},
        ),
        Document(
            page_content="Для приготовления шарлотки нужны яблоки, яйца, сахар и мука.",
            metadata={"source": "noise.txt", "page": 1},
        ),
    ]


def split_documents(pages: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
    )
    return splitter.split_documents(pages)


# ==============================================================================
# 3. Embeddings и локальная TinyLlama Q4
# ==============================================================================
def get_embeddings():
    global _embeddings
    if _embeddings is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("Загрузка embeddings: %s (%s)", EMBEDDING_MODEL, device)
        _embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": device},
        )
    return _embeddings


def get_llm():
    global _llm
    if _llm is not None:
        return _llm

    model_file = Path(TINYLAMA_Q4_PATH)
    if not model_file.exists():
        logger.warning(
            "Файл TinyLlama Q4 не найден по пути '%s'. Включён fallback-режим без LLM.",
            model_file.resolve(),
        )
        return None

    try:
        from langchain_community.llms import LlamaCpp

        n_gpu_layers = -1 if torch.cuda.is_available() else 0
        logger.info("Загрузка TinyLlama Q4: %s (gpu_layers=%d)", model_file, n_gpu_layers)
        _llm = LlamaCpp(
            model_path=str(model_file),
            n_ctx=2048,
            n_gpu_layers=n_gpu_layers,
            temperature=0.1,
            max_tokens=256,
            verbose=False,
        )
        return _llm
    except Exception as exc:
        logger.warning("Ошибка загрузки LlamaCpp (%s). Включён fallback-режим.", exc)
        return None


# ==============================================================================
# 4. Cross-Encoder и reranking
# ==============================================================================
def get_cross_encoder():
    global cross_encoder
    if cross_encoder is None:
        from sentence_transformers import CrossEncoder

        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("Загрузка CrossEncoder: %s (%s)", CROSS_ENCODER_MODEL, device)
        cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL, device=device)
    return cross_encoder


def set_cross_encoder_model(model_name: str):
    global CROSS_ENCODER_MODEL, cross_encoder
    CROSS_ENCODER_MODEL = model_name
    if cross_encoder is not None:
        del cross_encoder
        cross_encoder = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def rerank_documents_with_scores(query: str, documents: list[Document], top_k: int = 5):
    if not documents:
        return []
    encoder = get_cross_encoder()
    pairs = [(query, doc.page_content) for doc in documents]
    scores = encoder.predict(pairs)
    ranked = sorted(zip(documents, scores), key=lambda x: x[1], reverse=True)
    return ranked[:top_k]


def rerank_documents(query: str, documents: list[Document], top_k: int = 5) -> list[Document]:
    return [doc for doc, _ in rerank_documents_with_scores(query, documents, top_k=top_k)]


# ==============================================================================
# 5. Гибридный ретривер (Semantic + BM25 через RRF)
# ==============================================================================
class SimpleHybridRetriever:
    def __init__(self, semantic_retriever, bm25_retriever, k: int = 10, rrf_k: int = 60):
        self.semantic_retriever = semantic_retriever
        self.bm25_retriever = bm25_retriever
        self.k = k
        self.rrf_k = rrf_k

    def invoke(self, query: str) -> list[Document]:
        sem_docs = self.semantic_retriever.invoke(query)
        bm25_docs = self.bm25_retriever.invoke(query)

        scores: dict[tuple[str, int], float] = {}
        doc_map: dict[tuple[str, int], Document] = {}

        for rank, doc in enumerate(sem_docs):
            key = (str(doc.metadata.get("source", "")), int(doc.metadata.get("page", 0)))
            doc_map[key] = doc
            scores[key] = scores.get(key, 0.0) + 1.0 / (self.rrf_k + rank + 1)

        for rank, doc in enumerate(bm25_docs):
            key = (str(doc.metadata.get("source", "")), int(doc.metadata.get("page", 0)))
            doc_map[key] = doc
            scores[key] = scores.get(key, 0.0) + 1.0 / (self.rrf_k + rank + 1)

        ranked_keys = sorted(scores.keys(), key=lambda k_: scores[k_], reverse=True)
        return [doc_map[k_] for k_ in ranked_keys[: self.k]]


async def create_vector_store(chunks_list: list[Document]):
    embeddings = get_embeddings()
    return await asyncio.to_thread(
        InMemoryVectorStore.from_documents,
        documents=chunks_list,
        embedding=embeddings,
    )


def create_hybrid_retriever(chunks_list: list[Document], vs):
    semantic = vs.as_retriever(search_kwargs={"k": 10})
    bm25 = BM25Retriever.from_documents(chunks_list)
    bm25.k = 10
    return SimpleHybridRetriever(semantic_retriever=semantic, bm25_retriever=bm25, k=10)


# ==============================================================================
# 6. Форматирование и RAG-цепочка
# ==============================================================================
def format_chunks(docs: list[Document]) -> str:
    return "\n\n".join([
        f"[Источник: {Path(str(d.metadata.get('source', '?'))).name}, стр. {d.metadata.get('page', '?')}]\n{d.page_content}"
        for d in docs
    ])


def format_sources(documents: list[Document]) -> str:
    if not documents:
        return "Источники не найдены"
    sources = {
        f"{Path(str(d.metadata.get('source', ''))).name} (стр. {d.metadata.get('page', '?')})"
        for d in documents
    }
    return "Источники: " + ", ".join(sorted(sources))


def get_rag_chain():
    if retriever is None:
        raise ValueError("Retriever не инициализирован! Сначала запустите reindex_all()")

    llm = get_llm()

    def transform_query(x):
        last_q = x["messages"][-1].content
        if llm is None:
            return last_q
        prompt = (
            "Сформулируй один короткий поисковый запрос на основе вопроса.\n"
            f"Вопрос: {last_q}\nЗапрос:"
        )
        try:
            text = llm.invoke(prompt).strip()
            return text or last_q
        except Exception:
            return last_q

    def generate_answer(x):
        ctx = format_chunks(x["documents"])
        last_q = x["messages"][-1].content
        if llm is None:
            top_text = x["documents"][0].page_content if x["documents"] else "Нет контекста."
            return f"[FALLBACK без LLM] {top_text}"
        prompt = (
            "Ты ассистент. Отвечай строго на основе контекста.\n\n"
            f"Контекст:\n{ctx}\n\n"
            f"Вопрос: {last_q}\nОтвет:"
        )
        return llm.invoke(prompt).strip()

    return (
        RunnablePassthrough.assign(transformed_query=transform_query)
        | RunnablePassthrough.assign(raw_docs=lambda x: retriever.invoke(x["transformed_query"]))
        | RunnablePassthrough.assign(
            documents=lambda x: rerank_documents(
                query=x["transformed_query"],
                documents=x["raw_docs"],
                top_k=5,
            )
        )
        | RunnablePassthrough.assign(answer=generate_answer)
        | (lambda x: {"answer": x["answer"], "documents": x["documents"]})
    )


# ==============================================================================
# 7. Запуск эксперимента и сохранение отчёта
# ==============================================================================
async def reindex_all():
    global vector_store, retriever, chunks
    pages = load_demo_documents()
    chunks = split_documents(pages)
    logger.info("Документов: %d, чанков: %d", len(pages), len(chunks))
    vector_store = await create_vector_store(chunks)
    retriever = create_hybrid_retriever(chunks, vector_store)
    logger.info("Индексация завершена.")


async def run_experiment(questions: list[str], models: list[str], top_k: int = 5):
    if retriever is None:
        raise RuntimeError("Ретривер не инициализирован.")

    chain = get_rag_chain()
    records = []

    for model_name in models:
        t_load = time.perf_counter()
        set_cross_encoder_model(model_name)
        _ = get_cross_encoder()
        load_sec = round(time.perf_counter() - t_load, 2)
        logger.info("Модель %s загружена за %.2f с", model_name, load_sec)

        for q in questions:
            raw_docs = retriever.invoke(q)
            t0 = time.perf_counter()
            ranked_pairs = rerank_documents_with_scores(q, raw_docs, top_k=top_k)
            rerank_ms = round((time.perf_counter() - t0) * 1000, 1)

            order_preview = [
                f"{Path(str(d.metadata.get('source', '?'))).name}:p{d.metadata.get('page', '?')}({score:.2f})"
                for d, score in ranked_pairs
            ]

            t1 = time.perf_counter()
            result = await chain.ainvoke({"messages": [HumanMessage(content=q)]})
            total_sec = round(time.perf_counter() - t1, 2)

            print(f"\n[{model_name}] Вопрос: {q}")
            print(f"  Порядок ({rerank_ms} ms): {' -> '.join(order_preview)}")
            print(f"  Ответ ({total_sec} с): {result['answer']}")
            print(f"  {format_sources(result['documents'])}")

            records.append({
                "llm_quant": "TinyLlama-Q4",
                "cross_encoder": model_name,
                "load_sec": load_sec,
                "question": q,
                "rerank_ms": rerank_ms,
                "total_sec": total_sec,
                "order": " -> ".join(order_preview),
                "sources": format_sources(result["documents"]),
                "answer": result["answer"],
            })

    out_csv = Path("reranker_experiment_results.csv")
    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "llm_quant",
                "cross_encoder",
                "load_sec",
                "question",
                "rerank_ms",
                "total_sec",
                "order",
                "sources",
                "answer",
            ],
        )
        writer.writeheader()
        writer.writerows(records)

    logger.info("Отчёт сохранён в %s", out_csv.resolve())
    return records


async def main():
    await reindex_all()

    questions = [
        "Что такое философия?",
        "В чём разница между онтологией и гносеологией?",
        "Зачем нужен Cross-Encoder в RAG?",
    ]

    models_to_compare = [
        "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ]

    await run_experiment(questions=questions, models=models_to_compare, top_k=5)


if __name__ == "__main__":
    asyncio.run(main())