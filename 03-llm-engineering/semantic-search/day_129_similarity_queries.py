from dataclasses import dataclass
from typing import Any, Literal

from day_122_cosine_similarity import safe_cosine_similarity
from day_124_semantic_search import IndexedRecord
from day_127_pgvector_setup import PostgresConfig, detect_postgres_driver
from day_128_storing_embeddings import format_pgvector_literal, validate_vector


DistanceMetric = Literal["cosine", "l2", "inner_product"]

OPERATOR_MAP: dict[DistanceMetric, str] = {
    "cosine": "<=>",
    "l2": "<->",
    "inner_product": "<#>",
}


@dataclass(frozen=True)
class PgVectorHit:
    rank: int
    record_id: str
    title: str
    category: str
    in_stock: bool
    price: float
    distance: float
    similarity: float


def distance_to_similarity(distance: float, metric: DistanceMetric) -> float:
    """Converts pgvector distance values into human-readable similarity scores."""
    if metric == "cosine":
        # Cosine distance = 1 - cosine_similarity
        return round(max(-1.0, min(1.0, 1.0 - distance)), 4)
    if metric == "inner_product":
        # <#> returns -(dot_product)
        return round(-distance, 4)
    if metric == "l2":
        # Bounded monotonic transform in (0, 1] for L2 distance >= 0
        return round(1.0 / (1.0 + max(0.0, distance)), 4)
    raise ValueError(f"Unsupported metric: {metric!r}")


def similarity_threshold_to_max_distance(min_similarity: float, metric: DistanceMetric) -> float:
    """Converts a minimum similarity threshold into a maximum pgvector distance predicate."""
    if metric == "cosine":
        if not (-1.0 <= min_similarity <= 1.0):
            raise ValueError("min_similarity for cosine must be in [-1.0, 1.0].")
        return round(1.0 - min_similarity, 6)
    if metric == "inner_product":
        return round(-min_similarity, 6)
    if metric == "l2":
        if not (0.0 < min_similarity <= 1.0):
            raise ValueError("min_similarity for l2 must be in (0.0, 1.0].")
        return round((1.0 / min_similarity) - 1.0, 6)
    raise ValueError(f"Unsupported metric: {metric!r}")


def build_similarity_query(
    table_name: str = "catalog_items",
    metric: DistanceMetric = "cosine",
    use_distance_cutoff: bool = True,
) -> str:
    """
    Constructs a parameterized SQL similarity search query ordered by ascending pgvector distance
    so index scans remain eligible.
    """
    if not table_name.replace("_", "").isalnum():
        raise ValueError(f"Unsafe table_name identifier: {table_name!r}")
    if metric not in OPERATOR_MAP:
        raise ValueError(f"Unsupported metric: {metric!r}")

    op = OPERATOR_MAP[metric]
    where_clause = f"WHERE (embedding {op} %s::vector) <= %s\n" if use_distance_cutoff else ""

    return f"""
SELECT
    record_id,
    title,
    category,
    in_stock,
    price,
    (embedding {op} %s::vector) AS distance
FROM {table_name}
{where_clause}ORDER BY embedding {op} %s::vector ASC
LIMIT %s;
""".strip()


def _simulate_pgvector_rows(
    records: list[IndexedRecord],
    vectors: list[list[float]],
    query_vec: list[float],
    metric: DistanceMetric,
    max_distance: float | None,
    top_k: int,
) -> list[tuple[Any, ...]]:
    """Offline simulator reproducing exact pgvector operator values (<=>, <->, <#>)."""
    rows: list[tuple[Any, ...]] = []
    for rec, vec in zip(records, vectors):
        if metric == "cosine":
            dist = 1.0 - safe_cosine_similarity(query_vec, vec)
        elif metric == "l2":
            dist = sum((a - b) ** 2 for a, b in zip(query_vec, vec)) ** 0.5
        elif metric == "inner_product":
            dist = -sum(a * b for a, b in zip(query_vec, vec))
        else:
            raise ValueError(f"Unsupported metric: {metric!r}")

        if max_distance is not None and dist > max_distance:
            continue

        rows.append((
            rec.record_id,
            rec.title,
            str(rec.metadata.get("category", "general")),
            bool(rec.metadata.get("in_stock", True)),
            float(rec.metadata.get("price", 0.0)),
            float(dist),
        ))

    rows.sort(key=lambda r: (r[5], r[0]))
    return rows[:top_k]


def query_similar_items(
    config: PostgresConfig,
    query_vector: list[float],
    top_k: int = 3,
    metric: DistanceMetric = "cosine",
    min_similarity: float | None = 0.0,
    table_name: str = "catalog_items",
    offline_corpus: tuple[list[IndexedRecord], list[list[float]]] | None = None,
) -> dict[str, Any]:
    """
    Executes a parameterized pgvector similarity query against PostgreSQL when connected,
    or runs against offline_corpus when no database driver/instance is active.
    """
    if top_k < 1:
        raise ValueError("top_k must be >= 1.")

    clean_q = validate_vector(query_vector, expected_dim=config.vector_dim, record_id="<query>")
    q_literal = format_pgvector_literal(clean_q)
    use_cutoff = min_similarity is not None
    max_dist = similarity_threshold_to_max_distance(min_similarity, metric) if use_cutoff else None
    sql = build_similarity_query(
        table_name=table_name,
        metric=metric,
        use_distance_cutoff=use_cutoff,
    )

    params: tuple[Any, ...] = (
        (q_literal, q_literal, max_dist, q_literal, top_k)
        if use_cutoff
        else (q_literal, q_literal, top_k)
    )

    driver = detect_postgres_driver()
    raw_rows: list[tuple[Any, ...]] = []
    mode = "dry_run"

    if driver is not None and offline_corpus is None:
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
                        cur.execute(sql, params)
                        raw_rows = cur.fetchall()
                        mode = "live"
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
                        cur.execute(sql, params)
                        raw_rows = cur.fetchall()
                        mode = "live"
                finally:
                    conn.close()
        except Exception:
            if offline_corpus is None:
                raise

    if mode != "live" and offline_corpus is not None:
        recs, vecs = offline_corpus
        raw_rows = _simulate_pgvector_rows(
            records=recs,
            vectors=vecs,
            query_vec=clean_q,
            metric=metric,
            max_distance=max_dist,
            top_k=top_k,
        )

    hits = [
        PgVectorHit(
            rank=idx + 1,
            record_id=str(row[0]),
            title=str(row[1]),
            category=str(row[2]),
            in_stock=bool(row[3]),
            price=float(row[4]),
            distance=round(float(row[5]), 4),
            similarity=distance_to_similarity(float(row[5]), metric),
        )
        for idx, row in enumerate(raw_rows)
    ]

    return {
        "mode": mode,
        "metric": metric,
        "operator": OPERATOR_MAP[metric],
        "max_distance": max_dist,
        "sql": sql,
        "hits": hits,
    }


if __name__ == "__main__":
    cfg = PostgresConfig(vector_dim=4)
    corpus_records = [
        IndexedRecord("SKU-ELEC-101", "65W GaN USB-C Charger", "Fast laptop power adapter", {"category": "electronics", "in_stock": True, "price": 28.5}),
        IndexedRecord("SKU-ELEC-105", "Wireless Bluetooth Earbuds", "Audio earphones", {"category": "electronics", "in_stock": False, "price": 45.0}),
        IndexedRecord("SKU-HOME-202", "Electric Stainless Kettle", "Kitchen appliance", {"category": "household", "in_stock": True, "price": 32.0}),
        IndexedRecord("SKU-FOOD-301", "Jasmine Rice 5kg", "Long-grain rice", {"category": "food", "in_stock": True, "price": 14.0}),
    ]
    corpus_vectors = [
        [0.85, 0.20, 0.00, 0.49],
        [0.60, 0.72, 0.00, 0.34],
        [0.05, 0.10, 0.95, 0.29],
        [-0.20, 0.00, 0.15, 0.97],
    ]
    query_vec = [0.83, 0.25, 0.00, 0.50]

    res = query_similar_items(
        config=cfg,
        query_vector=query_vec,
        top_k=3,
        metric="cosine",
        min_similarity=0.5,
        offline_corpus=(corpus_records, corpus_vectors),
    )

    print("--- Day 129: pgvector Similarity Queries ---")
    print(f"Metric: {res['metric']} ({res['operator']}) | max_distance={res['max_distance']} | mode={res['mode']}\n")
    print("Generated Parameterized SQL:")
    print(res["sql"])
    print("\nTop Hits:")
    for hit in res["hits"]:
        print(
            f"  #{hit.rank} {hit.record_id:12s} | dist={hit.distance:.4f} | "
            f"sim={hit.similarity:.4f} | {hit.title}"
        )