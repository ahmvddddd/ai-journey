from collections.abc import Callable
from dataclasses import dataclass
import math
import random
import time
from typing import Any

from day_122_cosine_similarity import safe_cosine_similarity
from day_124_semantic_search import IndexedRecord
from day_127_pgvector_setup import PostgresConfig, detect_postgres_driver
from day_128_storing_embeddings import format_pgvector_literal, validate_vector
from day_129_similarity_queries import DistanceMetric, OPERATOR_MAP


@dataclass(frozen=True)
class BenchmarkReport:
    label: str
    query_count: int
    top_k: int
    p50_ms: float
    p95_ms: float
    p99_ms: float
    mean_ms: float
    qps: float
    mean_recall_at_k: float
    mode: str


def compute_percentile(sorted_values: list[float], percentile: float) -> float:
    """Computes linear-interpolated percentile from a non-empty sorted list of floats."""
    if not sorted_values:
        raise ValueError("Cannot compute percentile of an empty sequence.")
    if not (0.0 <= percentile <= 100.0):
        raise ValueError("percentile must be in [0.0, 100.0].")
    if len(sorted_values) == 1:
        return sorted_values[0]

    rank = (percentile / 100.0) * (len(sorted_values) - 1)
    lower_idx = math.floor(rank)
    upper_idx = math.ceil(rank)
    if lower_idx == upper_idx:
        return sorted_values[lower_idx]
    weight = rank - lower_idx
    return sorted_values[lower_idx] * (1.0 - weight) + sorted_values[upper_idx] * weight


def compute_recall_at_k(returned_ids: list[str], exact_top_k_ids: list[str], k: int) -> float:
    """Computes Recall@k = |returned_top_k & exact_top_k| / k."""
    if k < 1:
        raise ValueError("k must be >= 1.")
    ret_set = set(returned_ids[:k])
    truth_set = set(exact_top_k_ids[:k])
    if not truth_set:
        return 1.0
    return len(ret_set & truth_set) / float(min(k, len(truth_set)))


def _distance_for_metric(q_vec: list[float], doc_vec: list[float], metric: DistanceMetric) -> float:
    if metric == "cosine":
        return 1.0 - safe_cosine_similarity(q_vec, doc_vec)
    if metric == "l2":
        return math.sqrt(sum((a - b) ** 2 for a, b in zip(q_vec, doc_vec)))
    if metric == "inner_product":
        return -sum(a * b for a, b in zip(q_vec, doc_vec))
    raise ValueError(f"Unsupported metric: {metric!r}")


def exact_top_k_ids(
    records: list[IndexedRecord],
    vectors: list[list[float]],
    query_vec: list[float],
    top_k: int,
    metric: DistanceMetric = "cosine",
) -> list[str]:
    """Computes exact brute-force top-k record IDs as ground truth for recall evaluation."""
    scored: list[tuple[float, str]] = []
    for rec, vec in zip(records, vectors):
        dist = _distance_for_metric(query_vec, vec, metric)
        scored.append((dist, rec.record_id))
    scored.sort(key=lambda pair: (pair[0], pair[1]))
    return [rid for _, rid in scored[:top_k]]


def run_latency_and_recall_benchmark(
    label: str,
    queries: list[list[float]],
    search_fn: Callable[[list[float], int], list[str]],
    ground_truth_fn: Callable[[list[float], int], list[str]],
    top_k: int = 5,
    warmup_queries: int = 3,
    mode: str = "simulated",
) -> BenchmarkReport:
    """Runs warmup + measured search iterations, recording latency percentiles, QPS, and Recall@k."""
    if not queries:
        raise ValueError("queries must not be empty.")
    if top_k < 1:
        raise ValueError("top_k must be >= 1.")

    for q_vec in queries[: min(warmup_queries, len(queries))]:
        search_fn(q_vec, top_k)

    latencies_ms: list[float] = []
    recalls: list[float] = []

    wall_start = time.perf_counter()
    for q_vec in queries:
        truth_ids = ground_truth_fn(q_vec, top_k)
        t0 = time.perf_counter()
        returned_ids = search_fn(q_vec, top_k)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        latencies_ms.append(elapsed_ms)
        recalls.append(compute_recall_at_k(returned_ids, truth_ids, top_k))
    total_wall_sec = max(time.perf_counter() - wall_start, 1e-9)

    sorted_lat = sorted(latencies_ms)
    p50 = compute_percentile(sorted_lat, 50.0)
    p95 = compute_percentile(sorted_lat, 95.0)
    p99 = compute_percentile(sorted_lat, 99.0)
    mean_ms = sum(sorted_lat) / len(sorted_lat)
    qps = len(queries) / total_wall_sec
    mean_recall = sum(recalls) / len(recalls)

    return BenchmarkReport(
        label=label,
        query_count=len(queries),
        top_k=top_k,
        p50_ms=round(p50, 4),
        p95_ms=round(p95, 4),
        p99_ms=round(p99, 4),
        mean_ms=round(mean_ms, 4),
        qps=round(qps, 2),
        mean_recall_at_k=round(mean_recall, 4),
        mode=mode,
    )


def _generate_synthetic_corpus(
    num_items: int,
    dim: int,
    seed: int = 132,
) -> tuple[list[IndexedRecord], list[list[float]]]:
    rng = random.Random(seed)
    categories = ("electronics", "household", "food", "fashion")
    records: list[IndexedRecord] = []
    vectors: list[list[float]] = []

    for i in range(num_items):
        cat = categories[i % len(categories)]
        rec = IndexedRecord(
            record_id=f"ITEM-{i:05d}",
            title=f"Catalog Item {i}",
            body=f"Synthetic {cat} entry {i}",
            metadata={"category": cat, "in_stock": (i % 5 != 0), "price": round(10.0 + (i % 90), 2)},
        )
        raw = [rng.gauss(0.0, 1.0) for _ in range(dim)]
        norm = math.sqrt(sum(x * x for x in raw)) or 1.0
        unit_vec = [x / norm for x in raw]
        records.append(rec)
        vectors.append(unit_vec)

    return records, vectors


def run_pgvector_live_benchmark(
    config: PostgresConfig,
    query_vectors: list[list[float]],
    ground_truth_ids_per_query: list[list[str]],
    top_k: int = 5,
    metric: DistanceMetric = "cosine",
    table_name: str = "catalog_items",
    session_settings: list[str] | None = None,
    label: str = "pgvector_live",
) -> BenchmarkReport | None:
    """Executes benchmark queries against a live PostgreSQL database when a driver is available."""
    driver = detect_postgres_driver()
    if driver is None:
        return None

    op = OPERATOR_MAP[metric]
    sql = (
        f"SELECT record_id FROM {table_name}\n"
        f"ORDER BY embedding {op} %s::vector ASC\n"
        f"LIMIT %s;"
    )

    latencies_ms: list[float] = []
    recalls: list[float] = []

    try:
        if driver == "psycopg":
            import psycopg  # type: ignore[import-not-found]

            with psycopg.connect(
                host=config.host,
                port=config.port,
                dbname=config.dbname,
                user=config.user,
                password=config.password,
                connect_timeout=config.connect_timeout_sec,
            ) as conn:
                with conn.cursor() as cur:
                    for setting in session_settings or []:
                        cur.execute(setting)

                    # Warmup
                    for q_vec in query_vectors[: min(3, len(query_vectors))]:
                        q_lit = format_pgvector_literal(validate_vector(q_vec, config.vector_dim, "<warmup>"))
                        cur.execute(sql, (q_lit, top_k))
                        cur.fetchall()

                    wall_start = time.perf_counter()
                    for q_vec, truth_ids in zip(query_vectors, ground_truth_ids_per_query):
                        q_lit = format_pgvector_literal(validate_vector(q_vec, config.vector_dim, "<bench>"))
                        t0 = time.perf_counter()
                        cur.execute(sql, (q_lit, top_k))
                        rows = cur.fetchall()
                        elapsed_ms = (time.perf_counter() - t0) * 1000.0
                        returned_ids = [str(r[0]) for r in rows]
                        latencies_ms.append(elapsed_ms)
                        recalls.append(compute_recall_at_k(returned_ids, truth_ids, top_k))
                    total_wall_sec = max(time.perf_counter() - wall_start, 1e-9)
        else:
            import psycopg2  # type: ignore[import-not-found]

            conn = psycopg2.connect(
                host=config.host,
                port=config.port,
                dbname=config.dbname,
                user=config.user,
                password=config.password,
                connect_timeout=config.connect_timeout_sec,
            )
            try:
                with conn.cursor() as cur:
                    for setting in session_settings or []:
                        cur.execute(setting)

                    for q_vec in query_vectors[: min(3, len(query_vectors))]:
                        q_lit = format_pgvector_literal(validate_vector(q_vec, config.vector_dim, "<warmup>"))
                        cur.execute(sql, (q_lit, top_k))
                        cur.fetchall()

                    wall_start = time.perf_counter()
                    for q_vec, truth_ids in zip(query_vectors, ground_truth_ids_per_query):
                        q_lit = format_pgvector_literal(validate_vector(q_vec, config.vector_dim, "<bench>"))
                        t0 = time.perf_counter()
                        cur.execute(sql, (q_lit, top_k))
                        rows = cur.fetchall()
                        elapsed_ms = (time.perf_counter() - t0) * 1000.0
                        returned_ids = [str(r[0]) for r in rows]
                        latencies_ms.append(elapsed_ms)
                        recalls.append(compute_recall_at_k(returned_ids, truth_ids, top_k))
                    total_wall_sec = max(time.perf_counter() - wall_start, 1e-9)
            finally:
                conn.close()
    except Exception:
        return None

    sorted_lat = sorted(latencies_ms)
    return BenchmarkReport(
        label=label,
        query_count=len(query_vectors),
        top_k=top_k,
        p50_ms=round(compute_percentile(sorted_lat, 50.0), 4),
        p95_ms=round(compute_percentile(sorted_lat, 95.0), 4),
        p99_ms=round(compute_percentile(sorted_lat, 99.0), 4),
        mean_ms=round(sum(sorted_lat) / len(sorted_lat), 4),
        qps=round(len(query_vectors) / total_wall_sec, 2),
        mean_recall_at_k=round(sum(recalls) / len(recalls), 4),
        mode="live",
    )


if __name__ == "__main__":
    corpus_recs, corpus_vecs = _generate_synthetic_corpus(num_items=400, dim=32, seed=132)
    _, bench_queries = _generate_synthetic_corpus(num_items=25, dim=32, seed=999)
    top_k = 5
    metric: DistanceMetric = "cosine"

    truth_per_query = [
        exact_top_k_ids(corpus_recs, corpus_vecs, q_vec, top_k=top_k, metric=metric)
        for q_vec in bench_queries
    ]

    # Exact scan baseline (100% recall)
    def exact_search(q_vec: list[float], k: int) -> list[str]:
        return exact_top_k_ids(corpus_recs, corpus_vecs, q_vec, top_k=k, metric=metric)

    # Simulated bounded-candidate ANN probe (truncates candidate pool to simulate lower ef_search / probes)
    def simulated_ann_search(candidate_cap: int) -> Callable[[list[float], int], list[str]]:
        def _fn(q_vec: list[float], k: int) -> list[str]:
            subset_recs = corpus_recs[:candidate_cap]
            subset_vecs = corpus_vecs[:candidate_cap]
            return exact_top_k_ids(subset_recs, subset_vecs, q_vec, top_k=k, metric=metric)
        return _fn

    rep_exact = run_latency_and_recall_benchmark(
        label="exact_full_scan",
        queries=bench_queries,
        search_fn=exact_search,
        ground_truth_fn=lambda q, k: exact_top_k_ids(corpus_recs, corpus_vecs, q, top_k=k, metric=metric),
        top_k=top_k,
        mode="simulated",
    )
    rep_ann_narrow = run_latency_and_recall_benchmark(
        label="ann_narrow_pool(cap=120)",
        queries=bench_queries,
        search_fn=simulated_ann_narrow := simulated_ann_search(120),
        ground_truth_fn=lambda q, k: exact_top_k_ids(corpus_recs, corpus_vecs, q, top_k=k, metric=metric),
        top_k=top_k,
        mode="simulated",
    )
    rep_ann_wider = run_latency_and_recall_benchmark(
        label="ann_wider_pool(cap=320)",
        queries=bench_queries,
        search_fn=simulated_ann_search(320),
        ground_truth_fn=lambda q, k: exact_top_k_ids(corpus_recs, corpus_vecs, q, top_k=k, metric=metric),
        top_k=top_k,
        mode="simulated",
    )

    cfg = PostgresConfig.from_env()
    live_rep = run_pgvector_live_benchmark(
        config=cfg,
        query_vectors=bench_queries,
        ground_truth_ids_per_query=truth_per_query,
        top_k=top_k,
        metric=metric,
    )

    print("--- Day 132: Vector Search Performance Testing ---")
    for rep in (rep_exact, rep_ann_narrow, rep_ann_wider):
        print(
            f"  {rep.label:26s} | p50={rep.p50_ms:6.3f}ms | p95={rep.p95_ms:6.3f}ms | "
            f"p99={rep.p99_ms:6.3f}ms | qps={rep.qps:7.1f} | recall@{rep.top_k}={rep.mean_recall_at_k:.3f}"
        )
    if live_rep is not None:
        print(
            f"  {live_rep.label:26s} | p50={live_rep.p50_ms:6.3f}ms | p95={live_rep.p95_ms:6.3f}ms | "
            f"p99={live_rep.p99_ms:6.3f}ms | qps={live_rep.qps:7.1f} | recall@{live_rep.top_k}={live_rep.mean_recall_at_k:.3f} (live)"
        )
    else:
        print("  Live PostgreSQL benchmark skipped (no active driver/connection); local benchmark completed.")