from dataclasses import dataclass, field
import math
from typing import Any

from day_113_api_calls import LLMConfig
from day_120_what_embeddings_represent import l2_norm
from day_123_embedding_generation import DEFAULT_EMBEDDING_MODEL, EmbeddingGenerator
from day_128_storing_embeddings import format_pgvector_literal, validate_vector
from day_134_document_ingestion import DocumentIngestor, RawDocumentSource
from day_135_chunking import ChunkConfig, DocumentChunker, TextChunk


@dataclass(frozen=True)
class EmbeddedChunk:
    chunk_id: str
    doc_id: str
    chunk_index: int
    text: str
    embedding_input: str
    vector: list[float]
    embedding_model: str
    dimensions: int
    normalized: bool
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_pgvector_literal(self, precision: int = 8) -> str:
        return format_pgvector_literal(self.vector, precision=precision)


@dataclass
class ChunkEmbeddingStats:
    chunks_received: int = 0
    chunks_embedded: int = 0
    batches_processed: int = 0
    dimensions: int = 0
    embedding_model: str = ""
    mode: str = "dry_run"
    latency_ms: float = 0.0


def build_chunk_embedding_text(chunk: TextChunk, include_metadata_keys: tuple[str, ...] = ("category", "access_scope")) -> str:
    """
    Constructs a context-enriched string for embedding while leaving chunk.text unchanged
    for downstream context assembly and citations.
    """
    title = str(chunk.metadata.get("title", "")).strip()
    meta_parts: list[str] = []
    for key in include_metadata_keys:
        val = chunk.metadata.get(key)
        if val is not None and str(val).strip():
            meta_parts.append(f"{key}={str(val).strip()}")

    header_bits: list[str] = []
    if meta_parts:
        header_bits.append(f"[{', '.join(meta_parts)}]")
    if title:
        header_bits.append(title)

    body = " ".join(chunk.text.split())
    if header_bits:
        return f"{' — '.join(header_bits)}: {body}"
    return body


class ChunkEmbedder:
    """Embeds TextChunk items in batches and enforces dimension + finite-float invariants."""

    def __init__(
        self,
        generator: EmbeddingGenerator,
        expected_dimensions: int | None = None,
        context_metadata_keys: tuple[str, ...] = ("category", "access_scope"),
    ):
        if expected_dimensions is not None and expected_dimensions < 1:
            raise ValueError("expected_dimensions must be >= 1 when provided.")
        self.generator = generator
        self.expected_dimensions = expected_dimensions
        self.context_metadata_keys = context_metadata_keys

    def embed_chunks(self, chunks: list[TextChunk]) -> tuple[list[EmbeddedChunk], ChunkEmbeddingStats]:
        if not chunks:
            raise ValueError("chunks must contain at least one TextChunk.")

        embedding_inputs = [
            build_chunk_embedding_text(ch, include_metadata_keys=self.context_metadata_keys)
            for ch in chunks
        ]
        batch_res = self.generator.embed_texts(embedding_inputs)

        if len(batch_res.vectors) != len(chunks):
            raise RuntimeError(
                f"Vector count mismatch: got {len(batch_res.vectors)} vectors for {len(chunks)} chunks."
            )

        target_dim = self.expected_dimensions if self.expected_dimensions is not None else batch_res.dimensions
        embedded_items: list[EmbeddedChunk] = []

        for ch, emb_text, raw_vec in zip(chunks, embedding_inputs, batch_res.vectors):
            clean_vec = validate_vector(raw_vec, expected_dim=target_dim, record_id=ch.chunk_id)
            if not all(math.isfinite(x) for x in clean_vec):
                raise ValueError(f"Non-finite coordinate in embedded vector for chunk {ch.chunk_id!r}.")

            merged_meta: dict[str, Any] = {
                **ch.metadata,
                "doc_id": ch.doc_id,
                "chunk_index": ch.chunk_index,
                "char_start": ch.char_start,
                "char_end": ch.char_end,
                "word_count": ch.word_count,
                "embedding_model": batch_res.model,
            }
            embedded_items.append(
                EmbeddedChunk(
                    chunk_id=ch.chunk_id,
                    doc_id=ch.doc_id,
                    chunk_index=ch.chunk_index,
                    text=ch.text,
                    embedding_input=emb_text,
                    vector=clean_vec,
                    embedding_model=batch_res.model,
                    dimensions=target_dim,
                    normalized=batch_res.normalized,
                    metadata=merged_meta,
                )
            )

        stats = ChunkEmbeddingStats(
            chunks_received=len(chunks),
            chunks_embedded=len(embedded_items),
            batches_processed=batch_res.batch_count,
            dimensions=target_dim,
            embedding_model=batch_res.model,
            mode=batch_res.mode,
            latency_ms=round(batch_res.latency_ms, 2),
        )
        return embedded_items, stats


@dataclass
class ChunkVectorStore:
    """Lightweight in-memory chunk vector store supporting incremental upsert by chunk_id."""

    _by_id: dict[str, EmbeddedChunk] = field(default_factory=dict)

    @property
    def count(self) -> int:
        return len(self._by_id)

    def upsert_chunks(self, items: list[EmbeddedChunk]) -> int:
        for item in items:
            if self._by_id:
                existing = next(iter(self._by_id.values()))
                if item.dimensions != existing.dimensions:
                    raise ValueError(
                        f"Store dimension mismatch: expected {existing.dimensions}, got {item.dimensions} for {item.chunk_id!r}."
                    )
            self._by_id[item.chunk_id] = item
        return len(items)

    def all_items(self) -> list[EmbeddedChunk]:
        return list(self._by_id.values())


if __name__ == "__main__":
    ingestor = DocumentIngestor(min_chars=15, max_chars=50_000)
    raw_doc = RawDocumentSource(
        doc_id="policy_returns_v1",
        title="Returns & Warranty Policy",
        source_uri="docs://policies/returns.md",
        mime_type="text/markdown",
        content=(
            "Unused electronics may be returned within 30 days of delivery for a full refund.\n\n"
            "Items must include original packaging and proof of purchase to qualify for warranty service."
        ),
        metadata={"category": "policy", "access_scope": "public"},
    )
    docs, _ = ingestor.ingest_batch([raw_doc])

    chunker = DocumentChunker(ChunkConfig(max_chars=180, overlap_chars=30, min_chunk_chars=20))
    chunks = chunker.chunk_documents(docs)

    cfg = LLMConfig.from_env()
    gen = EmbeddingGenerator(
        config=cfg,
        embedding_model=DEFAULT_EMBEDDING_MODEL,
        batch_size=2,
        normalize=True,
        allow_dry_run=True,
        fallback_dim=24,
    )
    embedder = ChunkEmbedder(generator=gen, expected_dimensions=24)
    embedded_chunks, stats = embedder.embed_chunks(chunks)

    store = ChunkVectorStore()
    store.upsert_chunks(embedded_chunks)

    print("--- Day 136: RAG Chunk Embedding ---")
    print(f"Stats: {stats} | Stored chunks: {store.count}\n")
    for ec in embedded_chunks:
        print(
            f"  [{ec.chunk_id}] dims={ec.dimensions} norm={l2_norm(ec.vector):.4f} "
            f"doc={ec.doc_id} idx={ec.chunk_index}"
        )
        print(f"    embedding_input: {ec.embedding_input!r}")
        print(f"    pgvector sample: {ec.to_pgvector_literal(precision=4)[:48]}...\n")