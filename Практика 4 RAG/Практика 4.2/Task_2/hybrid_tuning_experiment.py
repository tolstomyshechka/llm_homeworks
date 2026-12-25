import asyncio
import csv
import gc
import logging
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import torch

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# ==============================================================================
# 1. Конфигурация путей и фиксированного Reranker
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
TINYLAMA_Q4_PATH = BASE_DIR / "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"

# Фиксируем лучший reranker из Задания 1, чтобы менять только гибридный поиск
CROSS_ENCODER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
TOP_K_RERANK = 5

_cross_encoder = None
_llm = None


@dataclass(frozen=True)
class HybridConfig:
    name: str
    embedding_model: str
    weights: tuple[float, float]  # (semantic_weight, bm25_weight)
    k_semantic: int
    k_bm25: int


# ==============================================================================
# 2. Встроенный корпус (без PDF)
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


# ==============================================================================
# 3. Загрузка моделей с очисткой VRAM/RAM
# ==============================================================================
def clear_torch_cache():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def get_cross_encoder():
    global _cross_encoder
    if _cross_encoder is None:
        from sentence_transformers import CrossEncoder
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("Загрузка CrossEncoder: %s (%s)", CROSS_ENCODER_MODEL, device)
        _cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL, device=device)
    return _cross_encoder


def get_llm():
    global _llm
    if _llm is not None:
        return _llm
    if not TINYLAMA_Q4_PATH.exists():
        logger.warning("GGUF не найден (%s) — fallback-режим.", TINYLAMA_Q4_PATH)
        return None
    try:
        from langchain_community.llms import LlamaCpp
        n_gpu_layers = -1 if torch.cuda.is_available() else 0
        _llm = LlamaCpp(
            model_path=str(TINYLAMA_Q4_PATH),
            n_ctx=2048,
            n_gpu_layers=n_gpu_layers,
            temperature=0.1,
            max_tokens=200,
            verbose=False,
        )
        return _llm
    except Exception as exc:
        logger.warning("LlamaCpp недоступна (%s) — fallback-режим.", exc)
        return None


def build_embeddings(model_name: str) -> HuggingFaceEmbeddings:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": device},
    )


# ==============================================================================
# 4. Гибридный ретривер со взвешенным RRF (аналог весов EnsembleRetriever)
# ==============================================================================
class WeightedHybridRetriever:
    def __init__(
        self,
        semantic_retriever,
        bm25_retriever,
        weights: tuple[float, float] = (0.5, 0.5),
        rrf_k: int = 60,
    ):
        self.semantic_retriever = semantic_retriever
        self.bm25_retriever = bm25_retriever
        self.w_sem, self.w_bm25 = weights
        self.rrf_k = rrf_k

    def invoke(self, query: str) -> list[Document]:
        sem_docs = self.semantic_retriever.invoke(query)
        bm25_docs = self.bm25_retriever.invoke(query)

        scores: dict[tuple[str, int], float] = {}
        doc_map: dict[tuple[str, int], Document] = {}

        for rank, doc in enumerate(sem_docs):
            key = (Path(str(doc.metadata.get("source", ""))).name, int(doc.metadata.get("page", 0)))
            doc_map[key] = doc
            scores[key] = scores.get(key, 0.0) + self.w_sem / (self.rrf_k + rank + 1)

        for rank, doc in enumerate(bm25_docs):
            key = (Path(str(doc.metadata.get("source", ""))).name, int(doc.metadata.get("page", 0)))
            doc_map[key] = doc
            scores[key] = scores.get(key, 0.0) + self.w_bm25 / (self.rrf_k + rank + 1)

        ranked_keys = sorted(scores.keys(), key=lambda k_: scores[k_], reverse=True)
        return [doc_map[k_] for k_ in ranked_keys]


def rerank_docs(query: str, docs: list[Document], top_k: int = 5) -> list[tuple[Document, float]]:
    if not docs:
        return []
    encoder = get_cross_encoder()
    pairs = [(query, d.page_content) for d in docs]
    scores = encoder.predict(pairs)
    ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
    return ranked[:top_k]


def format_doc_id(doc: Document) -> str:
    src = Path(str(doc.metadata.get("source", "?"))).name
    page = doc.metadata.get("page", "?")
    return f"{src}:p{page}"


def generate_answer(question: str, docs: list[Document], llm) -> str:
    if not docs:
        return "Контекст не найден."
    if llm is None:
        return f"[FALLBACK без LLM] {docs[0].page_content}"

    ctx = "\n\n".join(f"[{format_doc_id(d)}] {d.page_content}" for d in docs)
    prompt = (
        "Отвечай кратко и строго на основе контекста.\n\n"
        f"Контекст:\n{ctx}\n\n"
        f"Вопрос: {question}\nОтвет:"
    )
    try:
        return llm.invoke(prompt).strip()
    except Exception as exc:
        return f"[FALLBACK ошибка LLM: {exc}] {docs[0].page_content}"


# ==============================================================================
# 5. Прогон сетки гиперпараметров
# ==============================================================================
async def run_hybrid_tuning(configs: list[HybridConfig], questions: list[str]):
    pages = load_demo_documents()
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
    chunks = splitter.split_documents(pages)

    llm = get_llm()
    all_rows = []
    doc_frequency_by_cfg: dict[str, Counter] = {}

    # Кэшируем индекс по модели эмбеддингов, чтобы не пересчитывать векторы зря
    vs_cache: dict[str, InMemoryVectorStore] = {}

    for cfg in configs:
        if cfg.embedding_model not in vs_cache:
            t_emb = time.perf_counter()
            logger.info("Строим векторный индекс для кодировщика: %s", cfg.embedding_model)
            embeddings = build_embeddings(cfg.embedding_model)
            vs_cache[cfg.embedding_model] = await asyncio.to_thread(
                InMemoryVectorStore.from_documents,
                documents=chunks,
                embedding=embeddings,
            )
            logger.info("Индекс готов за %.2f с", time.perf_counter() - t_emb)

        vs = vs_cache[cfg.embedding_model]
        semantic = vs.as_retriever(search_kwargs={"k": cfg.k_semantic})
        bm25 = BM25Retriever.from_documents(chunks)
        bm25.k = cfg.k_bm25
        hybrid = WeightedHybridRetriever(semantic, bm25, weights=cfg.weights)

        freq = Counter()

        for q in questions:
            t0 = time.perf_counter()
            raw_docs = hybrid.invoke(q)
            retrieve_ms = (time.perf_counter() - t0) * 1000

            t1 = time.perf_counter()
            ranked = rerank_docs(q, raw_docs, top_k=TOP_K_RERANK)
            rerank_ms = (time.perf_counter() - t1) * 1000

            top_docs = [d for d, _ in ranked]
            for d in top_docs:
                freq[format_doc_id(d)] += 1

            t2 = time.perf_counter()
            _ = HumanMessage(content=q)
            answer = generate_answer(q, top_docs, llm)
            gen_ms = (time.perf_counter() - t2) * 1000

            order_str = " -> ".join(f"{format_doc_id(d)}({s:.2f})" for d, s in ranked)
            total_ms = retrieve_ms + rerank_ms + gen_ms

            print(
                f"\n[{cfg.name}] {q}\n"
                f"  weights={cfg.weights} | k=({cfg.k_semantic}, {cfg.k_bm25}) | emb={cfg.embedding_model}\n"
                f"  timing: retrieve={retrieve_ms:.1f}ms, rerank={rerank_ms:.1f}ms, gen={gen_ms:.1f}ms, total={total_ms:.1f}ms\n"
                f"  order: {order_str}\n"
                f"  answer: {answer}"
            )

            all_rows.append({
                "config_name": cfg.name,
                "embedding_model": cfg.embedding_model,
                "w_semantic": cfg.weights[0],
                "w_bm25": cfg.weights[1],
                "k_semantic": cfg.k_semantic,
                "k_bm25": cfg.k_bm25,
                "question": q,
                "retrieve_ms": round(retrieve_ms, 1),
                "rerank_ms": round(rerank_ms, 1),
                "gen_ms": round(gen_ms, 1),
                "total_ms": round(total_ms, 1),
                "top1_doc": format_doc_id(top_docs[0]) if top_docs else "",
                "order": order_str,
                "answer": answer,
            })

        doc_frequency_by_cfg[cfg.name] = freq

    out_csv = BASE_DIR / "hybrid_tuning_results.csv"
    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    print("\n=== ЧАСТОТА ПОПАДАНИЯ ДОКУМЕНТОВ В TOP-5 ПО КОНФИГУРАЦИЯМ ===")
    for cfg_name, counter in doc_frequency_by_cfg.items():
        top_freq = ", ".join(f"{doc}:{cnt}" for doc, cnt in counter.most_common(5))
        print(f"  {cfg_name}: {top_freq}")

    # Освобождаем кэш эмбеддингов после завершения сетки
    vs_cache.clear()
    clear_torch_cache()
    logger.info("Сохранено в %s", out_csv)


async def main():
    questions = [
        "Что такое философия?",
        "В чём разница между онтологией и гносеологией?",
        "Зачем нужен Cross-Encoder в RAG?",
    ]

    configs = [
        HybridConfig(
            name="base_50_50_k10",
            embedding_model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            weights=(0.5, 0.5),
            k_semantic=10,
            k_bm25=10,
        ),
        HybridConfig(
            name="sem_70_bm25_30_k10",
            embedding_model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            weights=(0.7, 0.3),
            k_semantic=10,
            k_bm25=10,
        ),
        HybridConfig(
            name="sem_30_bm25_70_k10",
            embedding_model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            weights=(0.3, 0.7),
            k_semantic=10,
            k_bm25=10,
        ),
        HybridConfig(
            name="sem_70_bm25_30_k5_mpnet",
            embedding_model="sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
            weights=(0.7, 0.3),
            k_semantic=5,
            k_bm25=5,
        ),
    ]

    await run_hybrid_tuning(configs, questions)


if __name__ == "__main__":
    asyncio.run(main())