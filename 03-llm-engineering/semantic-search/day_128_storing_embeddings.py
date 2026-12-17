from dataclasses import dataclass
import math
from typing import Any

from day_124_semantic_search import IndexedRecord
from day_127_pgvector_setup import PostgresConfig, detect_postgres_driver


@dataclass(frozen=True)
class VectorRowPayload:
    record_id: str
    title: str
    body: str
    category: str
    in_stock: bool
    price: float
    embedding_model: str
    vector_literal: str
    dimensions: int


def validate_vector(vec: list[float], expected_dim: int, record_id: str = "<unknown>") -> list[float]:
    """Validates non-empty length, exact dimension match, and finite float values."""
    if not isinstance(vec, list) or not vec:
        raise ValueError(f"Record {record_id!r} has an empty or invalid vector.")
    if len(vec) != expected_dim:
        raise ValueError(
            f"Record {record_id!r} vector dimension {len(vec)} != expected {expected_dim}."
        )

    cleaned: list[float] = []
    for idx, val in enumerate(vec):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"Record {record_id!r} non-numeric coordinate at index {idx}.")
        fval = float(val)
        if not math.isfinite(fval):
            raise ValueError(f"Record {record_id!r} non-finite value ({fval}) at index {idx}.")
        cleaned.append(fval)

    return cleaned


def format_pgvector_literal(vec: list[float], precision: int = 8) -> str:
    """Formats a float list into pgvector bracket syntax, e.g. '[0.12345678,-0.5]'."""
    if precision < 1 or precision > 15:
        raise ValueError("precision must be between 1 and 15.")
    formatted = ",".join(f"{x:.{precision}f}".rstrip("0").rstrip(".") if "." in f"{x:.{precision}f}" else f"{x:.{precision}f}" for x in vec)
    return f"[{formatted}]"


def build_row_payload(
    record: IndexedRecord,
    vector: list[float],
    expected_dim: int,
    embedding_model: str,
) -> VectorRowPayload:
    """Builds a validated VectorRowPayload ready for SQL upsert."""
    clean_vec = validate_vector(vector=vector, expected_dim=expected_dim, record_id=record.record_id)
    category = str(record.metadata.get("category", "general")).strip() or "general"
    in_stock = bool(record.metadata.get("in_stock", True))

    raw_price = record.metadata.get("price", 0.0)
    if isinstance(raw_price, bool) or not isinstance(raw_price, (int, float)) or not math.isfinite(float(raw_price)):
        raise ValueError(f"Record {record.record_id!r} has invalid price metadata: {raw_price!r}.")

    return VectorRowPayload(
        record_id=record.record_id,
        title=record.title,
        body=record.body,
        category=category,
        in_stock=in_stock,
        price=round(float(raw_price), 2),
        embedding_model=embedding_model,
        vector_literal=format_pgvector_literal(clean_vec),
        dimensions=len(clean_vec),
    )


def build_upsert_sql(table_name: str = "catalog_items") -> str:
    """Returns a parameterized PostgreSQL UPSERT statement using %s placeholders."""
    if not table_name.replace("_", "").isalnum():
        raise ValueError(f"Unsafe table_name identifier: {table_name!r}")

    return f"""
INSERT INTO {table_name} (
    record_id,
    title,
    body,
    category,
    in_stock,
    price,
    embedding_model,
    embedding,
    updated_at
)
VALUES (
    %s, %s, %s, %s, %s, %s, %s, %s::vector, NOW()
)
ON CONFLICT (record_id) DO UPDATE SET
    title = EXCLUDED.title,
    body = EXCLUDED.body,
    category = EXCLUDED.category,
    in_stock = EXCLUDED.in_stock,
    price = EXCLUDED.price,
    embedding_model = EXCLUDED.embedding_model,
    embedding = EXCLUDED.embedding,
    updated_at = NOW();
""".strip()


def payload_to_params(row: VectorRowPayload) -> tuple[Any, ...]:
    return (
        row.record_id,
        row.title,
        row.body,
        row.category,
        row.in_stock,
        row.price,
        row.embedding_model,
        row.vector_literal,
    )


def upsert_embeddings(
    config: PostgresConfig,
    records: list[IndexedRecord],
    vectors: list[list[float]],
    embedding_model: str,
    table_name: str = "catalog_items",
    dry_run: bool = False,
) -> dict[str, Any]:
    """
    Validates and prepares upsert payloads for all records.
    Executes against PostgreSQL if a driver is available and dry_run is False;
    otherwise returns a dry-run summary with bound parameter tuples.
    """
    if len(records) != len(vectors):
        raise ValueError(f"Mismatch between records ({len(records)}) and vectors ({len(vectors)}).")
    if not records:
        raise ValueError("Cannot upsert empty records list.")

    payloads = [
        build_row_payload(
            record=rec,
            vector=vec,
            expected_dim=config.vector_dim,
            embedding_model=embedding_model,
        )
        for rec, vec in zip(records, vectors)
    ]
    sql = build_upsert_sql(table_name=table_name)
    param_rows = [payload_to_params(p) for p in payloads]

    driver = detect_postgres_driver()
    if dry_run or driver is None:
        return {
            "mode": "dry_run",
            "driver": driver,
            "table_name": table_name,
            "rows_prepared": len(param_rows),
            "dimensions": config.vector_dim,
            "sql": sql,
            "sample_params": param_rows[0],
        }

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
                cur.executemany(sql, param_rows)
            conn.commit()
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
                cur.executemany(sql, param_rows)
            conn.commit()
        finally:
            conn.close()

    return {
        "mode": "live",
        "driver": driver,
        "table_name": table_name,
        "rows_upserted": len(param_rows),
        "dimensions": config.vector_dim,
    }


if __name__ == "__main__":
    dim = 4
    cfg = PostgresConfig(vector_dim=dim)

    sample_records = [
        IndexedRecord(
            record_id="SKU-ELEC-101",
            title="65W GaN USB-C Charger",
            body="Compact fast power adapter for laptop charging",
            metadata={"category": "electronics", "in_stock": True, "price": 28.5},
        ),
        IndexedRecord(
            record_id="SKU-FOOD-301",
            title="Jasmine Rice 5kg",
            body="Aromatic long-grain rice staple",
            metadata={"category": "food", "in_stock": True, "price": 14.0},
        ),
    ]
    sample_vectors = [
        [0.82, 0.15, -0.05, 0.54],
        [-0.12, 0.04, 0.91, -0.39],
    ]

    summary = upsert_embeddings(
        config=cfg,
        records=sample_records,
        vectors=sample_vectors,
        embedding_model="text-embedding-3-small",
        table_name="catalog_items",
        dry_run=False,
    )

    print("--- Day 128: Storing Embeddings in pgvector ---")
    print(f"Mode:          {summary['mode']} | Driver: {summary['driver']}")
    print(f"Rows prepared: {summary['rows_prepared']} | Dim: {summary['dimensions']}")
    print(f"Sample vector: {summary['sample_params'][7]}")

    # Verify dimension check catches bad vector length before hitting DB
    try:
        validate_vector([0.1, 0.2], expected_dim=dim, record_id="SKU-BAD")
    except ValueError as exc:
        print(f"Caught expected dimension error: {exc}")