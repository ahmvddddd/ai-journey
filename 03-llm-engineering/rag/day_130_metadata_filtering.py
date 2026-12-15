from dataclasses import dataclass
from typing import Any

from day_122_cosine_similarity import safe_cosine_similarity
from day_124_semantic_search import IndexedRecord
from day_127_pgvector_setup import PostgresConfig, detect_postgres_driver
from day_128_storing_embeddings import format_pgvector_literal, validate_vector
from day_129_similarity_queries import (
    DistanceMetric,
    OPERATOR_MAP,
    PgVectorHit,
    distance_to_similarity,
    similarity_threshold_to_max_distance,
)


@dataclass(frozen=True)
class MetadataFilter:
    categories: tuple[str, ...] | None = None
    in_stock_only: bool = False
    min_price: float | None = None
    max_price: float | None = None
    required_tags: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if self.min_price is not None and self.min_price < 0.0:
            raise ValueError("min_price must be >= 0.0.")
        if self.max_price is not None and self.max_price < 0.0:
            raise ValueError("max_price must be >= 0.0.")
        if (
            self.min_price is not None
            and self.max_price is not None
            and self.min_price > self.max_price
        ):
            raise ValueError("min_price cannot exceed max_price.")


def compile_where_clauses(
    meta_filter: MetadataFilter,
    op: str,
    q_literal: str,
    max_distance: float | None,
) -> tuple[str, list[Any]]:
    """
    Compiles MetadataFilter and optional distance cutoff into a parameterized WHERE clause
    and ordered parameter list.
    """
    clauses: list[str] = []
    params: list[Any] = []

    if meta_filter.categories:
        normalized_cats = [c.strip().lower() for c in meta_filter.categories if c.strip()]
        if normalized_cats:
            clauses.append("LOWER(category) = ANY(%s)")
            params.append(normalized_cats)

    if meta_filter.in_stock_only:
        clauses.append("in_stock = %s")
        params.append(True)

    if meta_filter.min_price is not None:
        clauses.append("price >= %s")
        params.append(float(meta_filter.min_price))

    if meta_filter.max_price is not None:
        clauses.append("price <= %s")
        params.append(float(meta_filter.max_price))

    if meta_filter.required_tags:
        clean_tags = [t.strip().lower() for t in meta_filter.required_tags if t.strip()]
        if clean_tags:
            # Assumes optional JSONB `attributes` column with `tags` array if used in live schema
            clauses.append("attributes->'tags' ?& %s")
            params.append(clean_tags)

    if max_distance is not None:
        clauses.append(f"(embedding {op} %s::vector) <= %s")
        params.extend([q_literal, max_distance])

    if not clauses:
        return "", []

    return "WHERE " + "\n  AND ".join(clauses) + "\n", params


def build_filtered_similarity_sql(
    meta_filter: MetadataFilter,
    q_literal: str,
    top_k: int,
    metric: DistanceMetric = "cosine",
    min_similarity: float | None = 0.0,
    table_name: str = "catalog_items",
    overfetch_factor: int | None = None,
) -> tuple[str, tuple[Any, ...]]:
    """
    Builds a parameterized SQL query combining metadata predicates and vector similarity.
    When overfetch_factor is set (e.g., 4), fetches top_k * overfetch_factor ANN candidates
    first in a CTE before applying metadata filters, avoiding sparse-result underflow.
    """
    if not table_name.replace("_", "").isalnum():
        raise ValueError(f"Unsafe table_name identifier: {table_name!r}")
    if top_k < 1:
        raise ValueError("top_k must be >= 1.")
    if overfetch_factor is not None and overfetch_factor < 1:
        raise ValueError("overfetch_factor must be >= 1.")

    op = OPERATOR_MAP[metric]
    max_dist = (
        similarity_threshold_to_max_distance(min_similarity, metric)
        if min_similarity is not None
        else None
    )
    where_sql, filter_params = compile_where_clauses(
        meta_filter=meta_filter,
        op=op,
        q_literal=q_literal,
        max_distance=max_dist,
    )

    if overfetch_factor is None:
        sql = f"""
SELECT
    record_id,
    title,
    category,
    in_stock,
    price,
    (embedding {op} %s::vector) AS distance
FROM {table_name}
{where_sql}ORDER BY embedding {op} %s::vector ASC
LIMIT %s;
""".strip()
        params = [q_literal, *filter_params, q_literal, top_k]
        return sql, tuple(params)

    candidate_limit = top_k * overfetch_factor
    sql = f"""
WITH ann_candidates AS (
    SELECT
        record_id,
        title,
        category,
        in_stock,
        price,
        embedding,
        (embedding {op} %s::vector) AS distance
    FROM {table_name}
    ORDER BY embedding {op} %s::vector ASC
    LIMIT %s
)
SELECT
    record_id,
    title,
    category,
    in_stock,
    price,
    distance
FROM ann_candidates
{where_sql}ORDER BY distance ASC
LIMIT %s;
""".strip()
    params = [q_literal, q_literal, candidate_limit, *filter_params, top_k]
    return sql, tuple(params)


def _matches_offline_filter(metadata: dict[str, Any], meta_filter: MetadataFilter) -> bool:
    if meta_filter.categories:
        allowed = {c.strip().lower() for c in meta_filter.categories if c.strip()}
        if allowed and str(metadata.get("category", "")).strip().lower() not in allowed:
            return False

    if meta_filter.in_stock_only and metadata.get("in_stock") is not True:
        return False

    price = float(metadata.get("price", 0.0))
    if meta_filter.min_price is not None and price < meta_filter.min_price:
        return False
    if meta_filter.max_price is not None and price > meta_filter.max_price:
        return False

    if meta_filter.required_tags:
        item_tags = {str(t).strip().lower() for t in metadata.get("tags", [])}
        req_tags = {t.strip().lower() for t in meta_filter.required_tags if t.strip()}
        if not req_tags.issubset(item_tags):
            return False

    return True


def search_with_metadata_filter(
    config: PostgresConfig,
    query_vector: list[float],
    meta_filter: MetadataFilter,
    top_k: int = 3,
    metric: DistanceMetric = "cosine",
    min_similarity: float | None = 0.0,
    table_name: str = "catalog_items",
    overfetch_factor: int | None = None,
    offline_corpus: tuple[list[IndexedRecord], list[list[float]]] | None = None,
) -> dict[str, Any]:
    clean_q = validate_vector(query_vector, expected_dim=config.vector_dim, record_id="<query>")
    q_literal = format_pgvector_literal(clean_q)
    sql, params = build_filtered_similarity_sql(
        meta_filter=meta_filter,
        q_literal=q_literal,
        top_k=top_k,
        metric=metric,
        min_similarity=min_similarity,
        table_name=table_name,
        overfetch_factor=overfetch_factor,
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
        max_dist = (
            similarity_threshold_to_max_distance(min_similarity, metric)
            if min_similarity is not None
            else None
        )
        scored: list[tuple[Any, ...]] = []
        for rec, vec in zip(recs, vecs):
            if metric == "cosine":
                dist = 1.0 - safe_cosine_similarity(clean_q, vec)
            elif metric == "l2":
                dist = sum((a - b) ** 2 for a, b in zip(clean_q, vec)) ** 0.5
            else:
                dist = -sum(a * b for a, b in zip(clean_q, vec))
            scored.append((
                rec.record_id,
                rec.title,
                str(rec.metadata.get("category", "general")),
                bool(rec.metadata.get("in_stock", True)),
                float(rec.metadata.get("price", 0.0)),
                float(dist),
                rec.metadata,
            ))

        scored.sort(key=lambda r: (r[5], r[0]))
        if overfetch_factor is not None:
            scored = scored[: top_k * overfetch_factor]

        filtered = [
            r[:6]
            for r in scored
            if _matches_offline_filter(r[6], meta_filter)
            and (max_dist is None or r[5] <= max_dist)
        ]
        raw_rows = filtered[:top_k]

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
        "sql": sql,
        "param_count": len(params),
        "hits": hits,
    }


if __name__ == "__main__":
    cfg = PostgresConfig(vector_dim=4)
    corpus_records = [
        IndexedRecord(
            "SKU-ELEC-101",
            "65W GaN USB-C Charger",
            "Fast laptop charger",
            {"category": "electronics", "in_stock": True, "price": 28.5, "tags": ["usb-c", "fast-charge"]},
        ),
        IndexedRecord(
            "SKU-ELEC-105",
            "Wireless Bluetooth Earbuds",
            "Noise-isolating audio earphones",
            {"category": "electronics", "in_stock": False, "price": 45.0, "tags": ["audio", "wireless"]},
        ),
        IndexedRecord(
            "SKU-ELEC-109",
            "100W Desktop Charging Dock",
            "Multi-port USB-C power station",
            {"category": "electronics", "in_stock": True, "price": 79.0, "tags": ["usb-c", "dock"]},
        ),
        IndexedRecord(
            "SKU-HOME-202",
            "Electric Stainless Kettle",
            "Kitchen appliance",
            {"category": "household", "in_stock": True, "price": 32.0, "tags": ["kitchen"]},
        ),
    ]
    corpus_vectors = [
        [0.85, 0.20, 0.00, 0.49],
        [0.60, 0.72, 0.00, 0.34],
        [0.82, 0.28, 0.05, 0.50],
        [0.05, 0.10, 0.95, 0.29],
    ]
    query_vec = [0.83, 0.25, 0.00, 0.50]

    active_filter = MetadataFilter(
        categories=("electronics",),
        in_stock_only=True,
        max_price=50.0,
        required_tags=("usb-c",),
    )

    result = search_with_metadata_filter(
        config=cfg,
        query_vector=query_vec,
        meta_filter=active_filter,
        top_k=3,
        metric="cosine",
        min_similarity=0.5,
        overfetch_factor=None,
        offline_corpus=(corpus_records, corpus_vectors),
    )

    print("--- Day 130: Metadata Filtering in pgvector ---")
    print(f"Mode: {result['mode']} | Bound params: {result['param_count']}\n")
    print("Compiled SQL:")
    print(result["sql"])
    print("\nFiltered Hits:")
    for hit in result["hits"]:
        print(
            f"  #{hit.rank} {hit.record_id:12s} | price=${hit.price:5.2f} | "
            f"sim={hit.similarity:.4f} | {hit.title}"
        )