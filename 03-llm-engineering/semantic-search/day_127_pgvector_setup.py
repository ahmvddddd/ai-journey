from dataclasses import dataclass
import importlib.util
import os
from urllib.parse import urlparse


@dataclass(frozen=True)
class PostgresConfig:
    host: str = "localhost"
    port: int = 5432
    dbname: str = "postgres"
    user: str = "postgres"
    password: str = ""
    connect_timeout_sec: int = 5
    vector_dim: int = 1536

    @classmethod
    def from_env(cls) -> "PostgresConfig":
        vector_dim = int(os.getenv("PGVECTOR_DIM", "1536"))
        timeout_sec = int(os.getenv("PGCONNECT_TIMEOUT", "5"))
        database_url = os.getenv("DATABASE_URL", "").strip()

        if database_url:
            parsed = urlparse(database_url)
            return cls(
                host=parsed.hostname or "localhost",
                port=parsed.port or 5432,
                dbname=(parsed.path or "/postgres").lstrip("/") or "postgres",
                user=parsed.username or "postgres",
                password=parsed.password or "",
                connect_timeout_sec=timeout_sec,
                vector_dim=vector_dim,
            )

        return cls(
            host=os.getenv("PGHOST", "localhost"),
            port=int(os.getenv("PGPORT", "5432")),
            dbname=os.getenv("PGDATABASE", "postgres"),
            user=os.getenv("PGUSER", "postgres"),
            password=os.getenv("PGPASSWORD", ""),
            connect_timeout_sec=timeout_sec,
            vector_dim=vector_dim,
        )

    def redacted_summary(self) -> dict[str, str | int]:
        return {
            "host": self.host,
            "port": self.port,
            "dbname": self.dbname,
            "user": self.user,
            "has_password": "yes" if bool(self.password) else "no",
            "connect_timeout_sec": self.connect_timeout_sec,
            "vector_dim": self.vector_dim,
        }


def build_bootstrap_sql(table_name: str = "catalog_items", vector_dim: int = 1536) -> list[str]:
    """Generates idempotent SQL statements to enable pgvector and create a typed vector table."""
    if vector_dim < 1:
        raise ValueError("vector_dim must be >= 1.")
    if not table_name.replace("_", "").isalnum():
        raise ValueError(f"Unsafe table_name identifier: {table_name!r}")

    return [
        "CREATE EXTENSION IF NOT EXISTS vector;",
        f"""
        CREATE TABLE IF NOT EXISTS {table_name} (
            id BIGSERIAL PRIMARY KEY,
            record_id TEXT NOT NULL UNIQUE,
            title TEXT NOT NULL,
            body TEXT NOT NULL,
            category TEXT NOT NULL,
            in_stock BOOLEAN NOT NULL DEFAULT TRUE,
            price NUMERIC(12, 2) NOT NULL DEFAULT 0.00,
            embedding_model TEXT NOT NULL,
            embedding vector({vector_dim}) NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        """.strip(),
    ]


def detect_postgres_driver() -> str | None:
    """Checks whether psycopg (v3) or psycopg2 is installed in the current environment."""
    for mod_name in ("psycopg", "psycopg2"):
        if importlib.util.find_spec(mod_name) is not None:
            return mod_name
    return None


def check_pgvector_readiness(config: PostgresConfig) -> dict[str, object]:
    """
    Checks driver availability and, if a driver is present, attempts a lightweight connection
    and extension inspection without mutating state.
    """
    driver = detect_postgres_driver()
    if driver is None:
        return {
            "status": "offline_check_only",
            "driver": None,
            "pgvector_installed": None,
            "reason": "Neither psycopg nor psycopg2 is installed; SQL DDL validated locally.",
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
                    cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector';")
                    row = cur.fetchone()
                    return {
                        "status": "connected",
                        "driver": driver,
                        "pgvector_installed": row is not None,
                        "pgvector_version": row[0] if row else None,
                    }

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
                cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector';")
                row = cur.fetchone()
                return {
                    "status": "connected",
                    "driver": driver,
                    "pgvector_installed": row is not None,
                    "pgvector_version": row[0] if row else None,
                }
        finally:
            conn.close()
    except Exception as exc:
        return {
            "status": "unreachable",
            "driver": driver,
            "pgvector_installed": None,
            "reason": f"{type(exc).__name__}: {exc}",
        }


if __name__ == "__main__":
    cfg = PostgresConfig.from_env()
    statements = build_bootstrap_sql(table_name="catalog_items", vector_dim=cfg.vector_dim)
    readiness = check_pgvector_readiness(cfg)

    print("--- Day 127: pgvector Setup ---")
    print(f"Config:    {cfg.redacted_summary()}")
    print(f"Readiness: {readiness}\n")
    print("Bootstrap SQL Statements:")
    for idx, stmt in enumerate(statements, start=1):
        print(f"  [{idx}] {stmt}\n")