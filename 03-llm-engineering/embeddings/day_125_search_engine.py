from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import time
from typing import Any

from day_113_api_calls import LLMConfig
from day_122_cosine_similarity import safe_cosine_similarity
from day_123_embedding_generation import DEFAULT_EMBEDDING_MODEL, EmbeddingGenerator
from day_124_semantic_search import IndexedRecord


@dataclass(frozen=True)
class SearchQuery:
    text: str
    top_k: int = 3
    min_score: float = 0.0
    alpha: float = 0.7  # Weight for dense cosine similarity; (1 - alpha) for lexical overlap
    category: str | None = None
    in_stock_only: bool = False
    max_price: float | None = None


@dataclass(frozen=True)
class EngineHit:
    rank: int
    record_id: str
    title: str
    score: float
    cosine_score: float
    lexical_score: float
    metadata: dict[str, Any]


@dataclass
class EngineSearchResponse:
    query: str
    hits: list[EngineHit]
    candidates_matched: int
    latency_ms: float
    model: str
    mode: str


def tokenize_for_lexical(text: str) -> set[str]:
    """Extracts normalized lowercase alphanumeric/hyphen tokens for lexical matching."""
    return {tok for tok in re.findall(r"[a-z0-9_-]+", text.lower()) if len(tok) > 1}


def compute_lexical_overlap(query: str, record: IndexedRecord) -> float:
    """Computes bounded [0.0, 1.0] lexical overlap across record_id, title, body, and category."""
    q_tokens = tokenize_for_lexical(query)
    if not q_tokens:
        return 0.0

    doc_blob = " ".join([
        record.record_id,
        record.title,
        record.body,
        str(record.metadata.get("category", "")),
    ])
    d_tokens = tokenize_for_lexical(doc_blob)
    if not d_tokens:
        return 0.0

    overlap = len(q_tokens & d_tokens)
    base_score = overlap / len(q_tokens)

    # Boost exact record_id / SKU hit when present in query
    if record.record_id.lower() in query.lower():
        base_score = min(1.0, base_score + 0.35)

    return max(0.0, min(1.0, base_score))


class HybridSearchEngine:
    """Combines metadata pre-filtering, dense cosine similarity, lexical scoring, and JSON persistence."""

    def __init__(self, generator: EmbeddingGenerator):
        self.generator = generator
        self._records: list[IndexedRecord] = []
        self._vectors: list[list[float]] = []
        self._model: str = generator.embedding_model
        self._dimensions: int = 0
        self._mode: str = "dry_run"

    @property
    def size(self) -> int:
        return len(self._records)

    def index_records(self, records: list[IndexedRecord]) -> int:
        if not records:
            raise ValueError("records must not be empty.")

        texts = [rec.canonical_text() for rec in records]
        batch = self.generator.embed_texts(texts)

        if self._vectors and batch.dimensions != self._dimensions:
            raise ValueError(
                f"Dimension mismatch: existing index has {self._dimensions}, got {batch.dimensions}."
            )
        if self._vectors and batch.model != self._model:
            raise ValueError(
                f"Model mismatch: existing index uses {self._model!r}, got {batch.model!r}."
            )

        self._model = batch.model
        self._dimensions = batch.dimensions
        self._mode = batch.mode
        self._records.extend(records)
        self._vectors.extend(batch.vectors)
        return len(records)

    @staticmethod
    def _passes_filters(metadata: dict[str, Any], search_query: SearchQuery) -> bool:
        if search_query.category is not None:
            if str(metadata.get("category", "")).lower() != search_query.category.lower():
                return False

        if search_query.in_stock_only:
            if metadata.get("in_stock") is not True:
                return False

        if search_query.max_price is not None:
            price = metadata.get("price")
            if isinstance(price, bool) or not isinstance(price, (int, float)):
                return False
            if float(price) > search_query.max_price:
                return False

        return True

    def search(self, search_query: SearchQuery) -> EngineSearchResponse:
        if not search_query.text or not search_query.text.strip():
            raise ValueError("search_query.text must not be empty.")
        if search_query.top_k < 1:
            raise ValueError("search_query.top_k must be >= 1.")
        if not (0.0 <= search_query.alpha <= 1.0):
            raise ValueError("search_query.alpha must be in [0.0, 1.0].")
        if not self._records:
            raise RuntimeError("Search engine has no indexed records.")

        t0 = time.perf_counter()
        q_vec = self.generator.embed_query(search_query.text)
        if self._dimensions and len(q_vec) != self._dimensions:
            raise ValueError(
                f"Query embedding dimension {len(q_vec)} != index dimension {self._dimensions}."
            )

        candidates: list[tuple[IndexedRecord, list[float], float]] = []
        for rec, vec in zip(self._records, self._vectors):
            if self._passes_filters(rec.metadata, search_query):
                lex = compute_lexical_overlap(search_query.text, rec)
                candidates.append((rec, vec, lex))

        scored_rows: list[tuple[float, float, float, IndexedRecord]] = []
        for rec, vec, lex in candidates:
            # Map cosine from [-1, 1] to [0, 1] so blended score stays in [0, 1]
            raw_cos = safe_cosine_similarity(q_vec, vec)
            norm_cos = max(0.0, min(1.0, (raw_cos + 1.0) / 2.0))
            blended = (search_query.alpha * norm_cos) + ((1.0 - search_query.alpha) * lex)
            if blended >= search_query.min_score:
                scored_rows.append((blended, raw_cos, lex, rec))

        scored_rows.sort(key=lambda row: (-row[0], row[3].record_id))
        top_rows = scored_rows[: search_query.top_k]

        hits = [
            EngineHit(
                rank=idx + 1,
                record_id=rec.record_id,
                title=rec.title,
                score=round(blended, 4),
                cosine_score=round(raw_cos, 4),
                lexical_score=round(lex, 4),
                metadata=dict(rec.metadata),
            )
            for idx, (blended, raw_cos, lex, rec) in enumerate(top_rows)
        ]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return EngineSearchResponse(
            query=search_query.text,
            hits=hits,
            candidates_matched=len(candidates),
            latency_ms=elapsed_ms,
            model=self._model,
            mode=self._mode,
        )

    def save_index(self, file_path: str | Path) -> Path:
        target = Path(file_path)
        payload = {
            "version": 1,
            "model": self._model,
            "dimensions": self._dimensions,
            "mode": self._mode,
            "items": [
                {
                    "record_id": rec.record_id,
                    "title": rec.title,
                    "body": rec.body,
                    "metadata": rec.metadata,
                    "vector": vec,
                }
                for rec, vec in zip(self._records, self._vectors)
            ],
        }
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return target

    @classmethod
    def load_index(cls, file_path: str | Path, generator: EmbeddingGenerator) -> "HybridSearchEngine":
        source = Path(file_path)
        if not source.exists():
            raise FileNotFoundError(f"Index file not found: {source}")

        payload = json.loads(source.read_text(encoding="utf-8"))
        engine = cls(generator=generator)
        engine._model = str(payload.get("model", generator.embedding_model))
        engine._dimensions = int(payload.get("dimensions", 0))
        engine._mode = str(payload.get("mode", "dry_run"))

        for row in payload.get("items", []):
            rec = IndexedRecord(
                record_id=str(row["record_id"]),
                title=str(row["title"]),
                body=str(row["body"]),
                metadata=dict(row.get("metadata") or {}),
            )
            vec = [float(x) for x in row["vector"]]
            engine._records.append(rec)
            engine._vectors.append(vec)

        return engine


def build_sample_catalog() -> list[IndexedRecord]:
    return [
        IndexedRecord(
            record_id="SKU-ELEC-101",
            title="65W GaN USB-C Charger",
            body="Compact fast power adapter for laptop and smartphone charging",
            metadata={"category": "electronics", "in_stock": True, "price": 28.5},
        ),
        IndexedRecord(
            record_id="SKU-ELEC-105",
            title="Wireless Bluetooth Earbuds",
            body="Noise-isolating audio earphones with USB-C charging case",
            metadata={"category": "electronics", "in_stock": False, "price": 45.0},
        ),
        IndexedRecord(
            record_id="SKU-HOME-202",
            title="Electric Stainless Kettle",
            body="Rapid-boil kitchen appliance with auto shutoff",
            metadata={"category": "household", "in_stock": True, "price": 32.0},
        ),
        IndexedRecord(
            record_id="SKU-FOOD-301",
            title="Jasmine Rice 5kg",
            body="Aromatic long-grain rice and pantry grocery staple",
            metadata={"category": "food", "in_stock": True, "price": 14.0},
        ),
    ]


if __name__ == "__main__":
    cfg = LLMConfig.from_env()
    gen = EmbeddingGenerator(
        config=cfg,
        embedding_model=DEFAULT_EMBEDDING_MODEL,
        batch_size=4,
        normalize=True,
        allow_dry_run=True,
        fallback_dim=24,
    )

    engine = HybridSearchEngine(generator=gen)
    engine.index_records(build_sample_catalog())

    index_path = Path("day_125_index_snapshot.json")
    engine.save_index(index_path)
    reloaded = HybridSearchEngine.load_index(index_path, generator=gen)

    q1 = SearchQuery(
        text="fast power adapter for laptop",
        top_k=3,
        alpha=0.75,
        in_stock_only=True,
        max_price=40.0,
    )
    q2 = SearchQuery(
        text="SKU-ELEC-101 charger",
        top_k=2,
        alpha=0.4,
    )

    res1 = reloaded.search(q1)
    res2 = reloaded.search(q2)

    print("--- Day 125: Hybrid Search Engine ---")
    print(f"Indexed records: {reloaded.size} | Snapshot: {index_path.name}\n")

    print(f"Query 1: {q1.text!r} (in_stock_only=True, max_price=40.0)")
    for h in res1.hits:
        print(
            f"  #{h.rank} {h.record_id:12s} | blended={h.score:.4f} "
            f"(cos={h.cosine_score:.4f}, lex={h.lexical_score:.4f}) | {h.title}"
        )

    print(f"\nQuery 2: {q2.text!r} (alpha=0.4 lexical-weighted)")
    for h in res2.hits:
        print(
            f"  #{h.rank} {h.record_id:12s} | blended={h.score:.4f} "
            f"(cos={h.cosine_score:.4f}, lex={h.lexical_score:.4f}) | {h.title}"
        )