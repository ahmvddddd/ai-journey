from dataclasses import dataclass
import math
from typing import Any, Literal

from day_127_pgvector_setup import PostgresConfig, detect_postgres_driver
from day_129_similarity_queries import DistanceMetric, OPERATOR_MAP


IndexMethod = Literal["hnsw", "ivfflat"]

OPS_CLASS_MAP: dict[DistanceMetric, str] = {
    "cosine": "vector_cosine_ops",
    "l2": "vector_l2_ops",
    "inner_product": "vector_ip_ops",
}


@dataclass(frozen=True)
class HNSWConfig:
    m: int = 16
    ef_construction: int = 64
    ef_search: int = 40

    def __post_init__(self) -> None:
        if not (2 <= self.m <= 100):
            raise ValueError("HNSW m must be between 2 and 100.")
        if self.ef_construction < self.m:
            raise ValueError("HNSW ef_construction must be >= m.")
        if self.ef_search < 1:
            raise ValueError("HNSW ef_search must be >= 1.")


@dataclass(frozen=True)
class IVFFlatConfig:
    lists: int = 100
    probes: int = 10

    def __post_init__(self) -> None:
        if self.lists < 1:
            raise ValueError("IVFFlat lists must be >= 1.")
        if not (1 <= self.probes <= self.lists):
            raise ValueError("IVFFlat probes must be between 1 and lists.")


def recommend_ivfflat_params(estimated_rows: int) -> IVFFlatConfig:
    """Computes standard IVFFlat lists and probes heuristics from estimated row count."""
    if estimated_rows < 1:
        raise ValueError("estimated_rows must be >= 1.")
    if estimated_rows <= 1_000_000:
        lists = max(1, int(round(math.sqrt(estimated_rows))))
    else:
        lists = max(1, int(round(estimated_rows / 1000.0)))
    probes = max(1, min(lists, int(round(math.sqrt(lists)))))
    return IVFFlatConfig(lists=lists, probes=probes)


def _validate_identifier(name: str, label: str) -> str:
    if not name or not name.replace("_", "").isalnum():
        raise ValueError(f"Unsafe SQL identifier for {label}: {name!r}")
    return name


def build_vector_index_sql(
    table_name: str = "catalog_items",
    column_name: str = "embedding",
    metric: DistanceMetric = "cosine",
    method: IndexMethod = "hnsw",
    hnsw: HNSWConfig = HNSWConfig(),
    ivfflat: IVFFlatConfig = IVFFlatConfig(),
    concurrently: bool = True,
) -> str:
    """Builds an idempotent CREATE INDEX statement for HNSW or IVFFlat with matching ops class."""
    tbl = _validate_identifier(table_name, "table_name")
    col = _validate_identifier(column_name, "column_name")
    if metric not in OPS_CLASS_MAP:
        raise ValueError(f"Unsupported metric: {metric!r}")

    ops_class = OPS_CLASS_MAP[metric]
    idx_name = f"idx_{tbl}_{col}_{method}_{metric}"
    conc_token = "CONCURRENTLY " if concurrently else ""

    if method == "hnsw":
        with_clause = f"WITH (m = {hnsw.m}, ef_construction = {hnsw.ef_construction})"
    elif method == "ivfflat":
        with_clause = f"WITH (lists = {ivfflat.lists})"
    else:
        raise ValueError(f"Unsupported index method: {method!r}")

    return (
        f"CREATE INDEX {conc_token}IF NOT EXISTS {idx_name}\n"
        f"ON {tbl} USING {method} ({col} {ops_class})\n"
        f"{with_clause};"
    )


def build_supporting_metadata_indexes(table_name: str = "catalog_items") -> list[str]:
    """Generates B-tree indexes for common equality/range filter columns."""
    tbl = _validate_identifier(table_name, "table_name")
    return [
        f"CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_{tbl}_category_in_stock ON {tbl} (LOWER(category), in_stock);",
        f"CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_{tbl}_price ON {tbl} (price);",
    ]


def build_session_tuning_sql(
    method: IndexMethod,
    hnsw: HNSWConfig = HNSWConfig(),
    ivfflat: IVFFlatConfig = IVFFlatConfig(),
    iterative_scan: bool = True,
) -> list[str]:
    """Returns transaction-scoped SET LOCAL statements for query-time recall/latency tuning."""
    statements: list[str] = []
    if method == "hnsw":
        statements.append(f"SET LOCAL hnsw.ef_search = {hnsw.ef_search};")
        if iterative_scan:
            statements.append("SET LOCAL hnsw.iterative_scan = relaxed_order;")
    elif method == "ivfflat":
        statements.append(f"SET LOCAL ivfflat.probes = {ivfflat.probes};")
        if iterative_scan:
            statements.append("SET LOCAL ivfflat.iterative_scan = relaxed_order;")
    else:
        raise ValueError(f"Unsupported index method: {method!r}")
    return statements


def inspect_query_plan(
    config: PostgresConfig,
    q_literal: str,
    metric: DistanceMetric = "cosine",
    top_k: int = 5,
    table_name: str = "catalog_items",
) -> dict[str, Any]:
    """Runs EXPLAIN on a vector similarity query when connected, or returns offline plan guidance."""
    tbl = _validate_identifier(table_name, "table_name")
    op = OPERATOR_MAP[metric]
    explain_sql = (
        f"EXPLAIN (FORMAT TEXT)\n"
        f"SELECT record_id, (embedding {op} %s::vector) AS distance\n"
        f"FROM {tbl}\n"
        f"ORDER BY embedding {op} %s::vector ASC\n"
        f"LIMIT %s;"
    )
    driver = detect_postgres_driver()
    if driver is None:
        return {
            "mode": "offline_preview",
            "driver": None,
            "explain_sql": explain_sql,
            "expected_node": f"Index Scan using idx_{tbl}_embedding_hnsw_{metric} on {tbl}",
        }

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
                    cur.execute(explain_sql, (q_literal, q_literal, top_k))
                    plan_lines = [row[0] for row in cur.fetchall()]
                    return {"mode": "live", "driver": driver, "plan": plan_lines}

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
                cur.execute(explain_sql, (q_literal, q_literal, top_k))
                plan_lines = [row[0] for row in cur.fetchall()]
                return {"mode": "live", "driver": driver, "plan": plan_lines}
        finally:
            conn.close()
    except Exception as exc:
        return {
            "mode": "offline_preview",
            "driver": driver,
            "reason": f"{type(exc).__name__}: {exc}",
            "explain_sql": explain_sql,
        }


if __name__ == "__main__":
    cfg = PostgresConfig.from_env()
    hnsw_cfg = HNSWConfig(m=16, ef_construction=64, ef_search=48)
    ivf_cfg = recommend_ivfflat_params(estimated_rows=250_000)

    hnsw_ddl = build_vector_index_sql(
        table_name="catalog_items",
        metric="cosine",
        method="hnsw",
        hnsw=hnsw_cfg,
        concurrently=True,
    )
    ivf_ddl = build_vector_index_sql(
        table_name="catalog_items",
        metric="cosine",
        method="ivfflat",
        ivfflat=ivf_cfg,
        concurrently=True,
    )
    meta_ddls = build_supporting_metadata_indexes("catalog_items")
    session_cmds = build_session_tuning_sql(method="hnsw", hnsw=hnsw_cfg, iterative_scan=True)
    plan_info = inspect_query_plan(cfg, q_literal="[0.1,0.2,0.3,0.4]", metric="cosine", top_k=5)

    print("--- Day 131: pgvector Indexing (HNSW & IVFFlat) ---")
    print("1) HNSW DDL:")
    print(hnsw_ddl)
    print(f"\n2) IVFFlat DDL (recommended for 250k rows -> {ivf_cfg}):")
    print(ivf_ddl)
    print("\n3) Supporting Metadata Indexes:")
    for stmt in meta_ddls:
        print(f"  {stmt}")
    print("\n4) Session Query-Time Tuning:")
    for cmd in session_cmds:
        print(f"  {cmd}")
    print(f"\n5) EXPLAIN Preview: {plan_info}")