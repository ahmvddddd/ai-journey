from dataclasses import dataclass, field
import time
from typing import Any

from day_113_api_calls import LLMConfig
from day_122_cosine_similarity import safe_cosine_similarity
from day_123_embedding_generation import DEFAULT_EMBEDDING_MODEL, EmbeddingGenerator


@dataclass(frozen=True)
class IndexedRecord:
    record_id: str
    title: str
    body: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def canonical_text(self) -> str:
        category = str(self.metadata.get("category", "")).strip()
        prefix = f"[{category}] " if category else ""
        return f"{prefix}{self.title.strip()} — {self.body.strip()}"


@dataclass(frozen=True)
class SemanticHit:
    rank: int
    record_id: str
    title: str
    score: float
    metadata: dict[str, Any]


@dataclass
class SemanticSearchResponse:
    query: str
    hits: list[SemanticHit]
    candidates_scanned: int
    latency_ms: float
    model: str
    mode: str


class SemanticIndex:
    """In-memory semantic index storing normalized embeddings alongside structured metadata."""

    def __init__(self, generator: EmbeddingGenerator):
        self.generator = generator
        self._records: list[IndexedRecord] = []
        self._vectors: list[list[float]] = []
        self._model: str | None = None
        self._dimensions: int | None = None
        self._mode: str = "dry_run"

    @property
    def size(self) -> int:
        return len(self._records)

    def add_records(self, records: list[IndexedRecord]) -> None:
        if not records:
            raise ValueError("records must not be empty.")

        texts = [rec.canonical_text() for rec in records]
        batch = self.generator.embed_texts(texts)

        if self._model is not None and batch.model != self._model:
            raise ValueError(
                f"Index model mismatch: index uses {self._model!r}, got {batch.model!r}."
            )
        if self._dimensions is not None and batch.dimensions != self._dimensions:
            raise ValueError(
                f"Index dimension mismatch: index uses {self._dimensions}, got {batch.dimensions}."
            )

        self._model = batch.model
        self._dimensions = batch.dimensions
        self._mode = batch.mode
        self._records.extend(records)
        self._vectors.extend(batch.vectors)

    @staticmethod
    def _matches_filters(metadata: dict[str, Any], filters: dict[str, Any] | None) -> bool:
        if not filters:
            return True
        for key, expected in filters.items():
            if key not in metadata or metadata[key] != expected:
                return False
        return True

    def search(
        self,
        query: str,
        top_k: int = 3,
        min_score: float = 0.0,
        filters: dict[str, Any] | None = None,
    ) -> SemanticSearchResponse:
        if top_k < 1:
            raise ValueError("top_k must be >= 1.")
        if not self._records:
            raise RuntimeError("SemanticIndex is empty; call add_records() before searching.")

        t0 = time.perf_counter()
        q_vec = self.generator.embed_query(query)
        if self._dimensions is not None and len(q_vec) != self._dimensions:
            raise ValueError(
                f"Query vector dimension {len(q_vec)} does not match index dimension {self._dimensions}."
            )

        scored: list[tuple[float, IndexedRecord]] = []
        scanned = 0
        for rec, doc_vec in zip(self._records, self._vectors):
            if not self._matches_filters(rec.metadata, filters):
                continue
            scanned += 1
            sim = safe_cosine_similarity(q_vec, doc_vec)
            if sim >= min_score:
                scored.append((sim, rec))

        scored.sort(key=lambda pair: (-pair[0], pair[1].record_id))
        top_slice = scored[:top_k]

        hits = [
            SemanticHit(
                rank=idx + 1,
                record_id=rec.record_id,
                title=rec.title,
                score=round(sim, 4),
                metadata=dict(rec.metadata),
            )
            for idx, (sim, rec) in enumerate(top_slice)
        ]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return SemanticSearchResponse(
            query=query,
            hits=hits,
            candidates_scanned=scanned,
            latency_ms=elapsed_ms,
            model=self._model or self.generator.embedding_model,
            mode=self._mode,
        )


def exact_substring_baseline(records: list[IndexedRecord], query: str) -> list[str]:
    """Simple baseline checking whether the full normalized query appears verbatim."""
    q_norm = " ".join(query.strip().lower().split())
    return [r.record_id for r in records if q_norm in r.canonical_text().lower()]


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

    catalog = [
        IndexedRecord(
            record_id="SKU-ELEC-101",
            title="65W GaN USB-C Charger",
            body="Compact fast power adapter for laptop and phone charging",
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

    index = SemanticIndex(generator=gen)
    index.add_records(catalog)

    paraphrased_query = "fast power adapter for laptop"
    exact_hits = exact_substring_baseline(catalog, paraphrased_query)
    unfiltered_res = index.search(paraphrased_query, top_k=3, min_score=0.05)
    filtered_res = index.search(
        paraphrased_query,
        top_k=3,
        min_score=0.05,
        filters={"category": "electronics", "in_stock": True},
    )

    print("--- Day 124: Semantic Search ---")
    print(f"Query:               {paraphrased_query!r}")
    print(f"Exact substring hit: {exact_hits}")
    print(
        f"Semantic (all):      {[(h.record_id, h.score) for h in unfiltered_res.hits]} "
        f"(scanned={unfiltered_res.candidates_scanned}, {unfiltered_res.latency_ms:.2f} ms)"
    )
    print(
        f"Semantic (filtered): {[(h.record_id, h.score) for h in filtered_res.hits]} "
        f"(scanned={filtered_res.candidates_scanned}, {filtered_res.latency_ms:.2f} ms)"
    )