from __future__ import annotations

import csv
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, TypeVar

import chromadb
import numpy as np
import psutil
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue, PointStruct, VectorParams

DIM = 384
BATCH_SIZE = 256
TOP_K = 5
T = TypeVar("T")


def dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024 * 1024), 2)


def process_rss_mb() -> float:
    return round(psutil.Process().memory_info().rss / (1024 * 1024), 2)


def _qdrant_retry(fn: Callable[[], T], attempts: int = 4, delay_sec: float = 1.0) -> T:
    last_exc: Exception | None = None
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt == attempts - 1:
                raise
            time.sleep(delay_sec * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def make_dataset(n_docs: int, seed: int = 42) -> tuple[list[str], np.ndarray, list[dict]]:
    rng = np.random.default_rng(seed)
    vecs = rng.normal(size=(n_docs, DIM)).astype(np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
    vecs /= norms

    topics = ["rag", "llm", "agents", "infra", "eval"]
    sources = ["pdf", "docx", "txt"]
    ids = [f"doc_{i}" for i in range(n_docs)]
    payloads = [
        {
            "text": f"Sample document {i} about {topics[i % len(topics)]}",
            "topic": topics[i % len(topics)],
            "source_type": sources[i % len(sources)],
            "year": 2024 + (i % 3),
        }
        for i in range(n_docs)
    ]
    return ids, vecs, payloads


def run_queries_stats(
    query_fn: Callable[[np.ndarray, str], list[str]],
    queries: np.ndarray,
    topics: list[str],
) -> dict:
    # Прогон 1 (15 запросов)
    latencies_1: list[float] = []
    hits_1: list[list[str]] = []
    for q, t in zip(queries, topics):
        t0 = time.perf_counter()
        hits_1.append(query_fn(q, t))
        latencies_1.append((time.perf_counter() - t0) * 1000)

    # Прогон 2 (те же 15 запросов — проверка стабильности)
    hits_2: list[list[str]] = []
    for q, t in zip(queries, topics):
        hits_2.append(query_fn(q, t))

    overlaps = []
    for a, b in zip(hits_1, hits_2):
        sa, sb = set(a), set(b)
        overlaps.append(len(sa & sb) / max(1, len(sa | sb)))

    # Стресс: 20 последовательных
    seq_lat: list[float] = []
    for i in range(20):
        q = queries[i % len(queries)]
        t = topics[i % len(topics)]
        t0 = time.perf_counter()
        query_fn(q, t)
        seq_lat.append((time.perf_counter() - t0) * 1000)

    # Стресс: 5 параллельных (20 вызовов)
    def worker(idx: int) -> float:
        q = queries[idx % len(queries)]
        t = topics[idx % len(topics)]
        t0 = time.perf_counter()
        query_fn(q, t)
        return (time.perf_counter() - t0) * 1000

    t_par0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=5) as ex:
        par_lat = list(ex.map(worker, range(20)))
    par_wall_ms = (time.perf_counter() - t_par0) * 1000

    return {
        "avg_15_ms": round(statistics.mean(latencies_1), 3),
        "p95_15_ms": round(float(np.percentile(latencies_1, 95)), 3),
        "stability_jaccard": round(statistics.mean(overlaps), 3),
        "seq_20_total_ms": round(sum(seq_lat), 2),
        "seq_20_avg_ms": round(statistics.mean(seq_lat), 3),
        "par_5x4_wall_ms": round(par_wall_ms, 2),
        "par_5x4_avg_ms": round(statistics.mean(par_lat), 3),
    }


def bench_qdrant(name: str, n_docs: int, queries: np.ndarray, topics: list[str], storage_dir: Path) -> dict:
    client = QdrantClient(url="http://localhost:6333", timeout=30.0)
    try:
        _qdrant_retry(lambda: client.delete_collection(name))
    except Exception:
        pass

    _qdrant_retry(
        lambda: client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=DIM, distance=Distance.COSINE),
        )
    )

    ids, vecs, payloads = make_dataset(n_docs, seed=100 + n_docs)
    _ = ids
    rss_before = process_rss_mb()

    t0 = time.perf_counter()
    for start in range(0, n_docs, BATCH_SIZE):
        end = min(start + BATCH_SIZE, n_docs)
        points = [
            PointStruct(id=i, vector=vecs[i].tolist(), payload=payloads[i])
            for i in range(start, end)
        ]
        _qdrant_retry(lambda pts=points: client.upsert(collection_name=name, points=pts))
    index_sec = round(time.perf_counter() - t0, 4)
    rss_after = process_rss_mb()

    def q_fn(q: np.ndarray, topic: str) -> list[str]:
        res = _qdrant_retry(
            lambda: client.query_points(
                collection_name=name,
                query=q.tolist(),
                query_filter=Filter(must=[FieldCondition(key="topic", match=MatchValue(value=topic))]),
                limit=TOP_K,
            )
        )
        return [str(p.id) for p in res.points]

    stats = run_queries_stats(q_fn, queries, topics)
    return {
        "db": "qdrant",
        "collection": name,
        "docs": n_docs,
        "index_sec": index_sec,
        "client_rss_delta_mb": round(rss_after - rss_before, 2),
        "disk_mb": dir_size_mb(storage_dir),
        **stats,
    }


def bench_chroma(name: str, n_docs: int, queries: np.ndarray, topics: list[str], chroma_dir: Path) -> dict:
    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_dir))
    try:
        client.delete_collection(name)
    except Exception:
        pass

    col = client.create_collection(name=name, metadata={"hnsw:space": "cosine"})
    ids, vecs, payloads = make_dataset(n_docs, seed=100 + n_docs)
    rss_before = process_rss_mb()

    t0 = time.perf_counter()
    for start in range(0, n_docs, BATCH_SIZE):
        end = min(start + BATCH_SIZE, n_docs)
        col.add(
            ids=ids[start:end],
            embeddings=vecs[start:end].tolist(),
            metadatas=payloads[start:end],
            documents=[p["text"] for p in payloads[start:end]],
        )
    index_sec = round(time.perf_counter() - t0, 4)
    rss_after = process_rss_mb()

    def q_fn(q: np.ndarray, topic: str) -> list[str]:
        res = col.query(
            query_embeddings=[q.tolist()],
            where={"topic": topic},
            n_results=TOP_K,
        )
        return list(res["ids"][0]) if res["ids"] else []

    stats = run_queries_stats(q_fn, queries, topics)
    return {
        "db": "chroma",
        "collection": name,
        "docs": n_docs,
        "index_sec": index_sec,
        "client_rss_delta_mb": round(rss_after - rss_before, 2),
        "disk_mb": dir_size_mb(chroma_dir),
        **stats,
    }


def main() -> None:
    rng = np.random.default_rng(2026)
    queries = rng.normal(size=(15, DIM)).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True) + 1e-12
    topics = ["rag", "llm", "agents", "infra", "eval"] * 3

    qdrant_dir = Path("qdrant_storage")
    results: list[dict] = []
    for col_name, n_docs in [("collection_small", 1000), ("collection_large", 6000)]:
        print(f"Running Qdrant {col_name} ({n_docs})...")
        results.append(bench_qdrant(col_name, n_docs, queries, topics, qdrant_dir))

        chroma_dir = Path(f"chroma_storage_{col_name}")
        print(f"Running ChromaDB {col_name} ({n_docs})...")
        results.append(bench_chroma(col_name, n_docs, queries, topics, chroma_dir))

    out_csv = Path("vectordb_benchmark.csv")
    with out_csv.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()