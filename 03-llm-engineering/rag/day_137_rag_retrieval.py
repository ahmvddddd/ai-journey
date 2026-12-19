from dataclasses import dataclass, field
import re
import time
from typing import Any

from day_113_api_calls import LLMConfig
from day_122_cosine_similarity import safe_cosine_similarity
from day_123_embedding_generation import DEFAULT_EMBEDDING_MODEL, EmbeddingGenerator
from day_134_document_ingestion import DocumentIngestor, RawDocumentSource
from day_135_chunking import ChunkConfig, DocumentChunker
from day_136_rag_embedding import ChunkEmbedder, ChunkVectorStore, EmbeddedChunk


@dataclass(frozen=True)
class RetrievalQuery:
    question: str
    top_k: int = 4
    min_score: float = 0.0
    alpha: float = 0.75  # Weight for cosine similarity; (1 - alpha) for lexical overlap
    max_chunks_per_doc: int = 2
    filters: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.question or not self.question.strip():
            raise ValueError("question must be a non-empty string.")
        if self.top_k < 1:
            raise ValueError("top_k must be >= 1.")
        if not (0.0 <= self.alpha <= 1.0):
            raise ValueError("alpha must be in [0.0, 1.0].")
        if self.max_chunks_per_doc < 1:
            raise ValueError("max_chunks_per_doc must be >= 1.")


@dataclass(frozen=True)
class RetrievedChunk:
    rank: int
    chunk_id: str
    doc_id: str
    chunk_index: int
    text: str
    score: float
    cosine_score: float
    lexical_score: float
    source_uri: str
    title: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievalResult:
    question: str
    hits: list[RetrievedChunk]
    candidates_evaluated: int
    filtered_out_count: int
    latency_ms: float
    embedding_model: str
    mode: str


def _tokenize_terms(text: str) -> set[str]:
    return {tok for tok in re.findall(r"[a-z0-9_-]+", text.lower()) if len(tok) > 1}


def _chunk_lexical_score(question: str, chunk: EmbeddedChunk) -> float:
    q_terms = _tokenize_terms(question)
    if not q_terms:
        return 0.0
    doc_blob = f"{chunk.metadata.get('title', '')} {chunk.doc_id} {chunk.text}"
    c_terms = _tokenize_terms(doc_blob)
    if not c_terms:
        return 0.0
    return len(q_terms & c_terms) / len(q_terms)


def _matches_chunk_filters(chunk: EmbeddedChunk, filters: dict[str, Any]) -> bool:
    if not filters:
        return True
    for key, expected in filters.items():
        if key == "doc_ids":
            allowed = set(expected) if isinstance(expected, (list, tuple, set, frozenset)) else {expected}
            if chunk.doc_id not in allowed:
                return False
            continue

        actual = chunk.metadata.get(key)
        if isinstance(expected, (list, tuple, set, frozenset)):
            if actual not in expected:
                return False
        elif actual != expected:
            return False
    return True


class RAGRetriever:
    """Retrieves filtered, hybrid-scored, per-document-capped chunks from a ChunkVectorStore."""

    def __init__(self, store: ChunkVectorStore, generator: EmbeddingGenerator):
        self.store = store
        self.generator = generator

    def retrieve(self, query: RetrievalQuery) -> RetrievalResult:
        items = self.store.all_items()
        if not items:
            raise RuntimeError("ChunkVectorStore is empty; embed and upsert chunks first.")

        t0 = time.perf_counter()
        q_vec = self.generator.embed_query(query.question)

        expected_dim = items[0].dimensions
        if len(q_vec) != expected_dim:
            raise ValueError(
                f"Query embedding dimension {len(q_vec)} != store dimension {expected_dim}."
            )

        scored: list[tuple[float, float, float, EmbeddedChunk]] = []
        filtered_out = 0

        for chunk in items:
            if not _matches_chunk_filters(chunk, query.filters):
                filtered_out += 1
                continue

            raw_cos = safe_cosine_similarity(q_vec, chunk.vector)
            norm_cos = max(0.0, min(1.0, (raw_cos + 1.0) / 2.0))
            lex = _chunk_lexical_score(query.question, chunk)
            blended = (query.alpha * norm_cos) + ((1.0 - query.alpha) * lex)

            if blended >= query.min_score:
                scored.append((blended, raw_cos, lex, chunk))

        scored.sort(key=lambda row: (-row[0], row[3].doc_id, row[3].chunk_index))

        per_doc_counts: dict[str, int] = {}
        selected: list[tuple[float, float, float, EmbeddedChunk]] = []
        for row in scored:
            chunk = row[3]
            seen_for_doc = per_doc_counts.get(chunk.doc_id, 0)
            if seen_for_doc >= query.max_chunks_per_doc:
                continue
            per_doc_counts[chunk.doc_id] = seen_for_doc + 1
            selected.append(row)
            if len(selected) >= query.top_k:
                break

        hits = [
            RetrievedChunk(
                rank=idx + 1,
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                chunk_index=chunk.chunk_index,
                text=chunk.text,
                score=round(blended, 4),
                cosine_score=round(raw_cos, 4),
                lexical_score=round(lex, 4),
                source_uri=str(chunk.metadata.get("source_uri", "")),
                title=str(chunk.metadata.get("title", chunk.doc_id)),
                metadata=dict(chunk.metadata),
            )
            for idx, (blended, raw_cos, lex, chunk) in enumerate(selected)
        ]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return RetrievalResult(
            question=query.question,
            hits=hits,
            candidates_evaluated=len(items) - filtered_out,
            filtered_out_count=filtered_out,
            latency_ms=round(elapsed_ms, 2),
            embedding_model=items[0].embedding_model,
            mode=self.generator.config.api_key and "live" or "dry_run",
        )


if __name__ == "__main__":
    ingestor = DocumentIngestor(min_chars=15, max_chars=50_000)
    sources = [
        RawDocumentSource(
            doc_id="policy_returns",
            title="Returns & Warranty Policy",
            source_uri="docs://policies/returns.md",
            mime_type="text/markdown",
            content=(
                "Unused electronics may be returned within 30 days of delivery for a full refund.\n\n"
                "Warranty claims require the original receipt and serial number."
            ),
            metadata={"category": "policy", "access_scope": "public"},
        ),
        RawDocumentSource(
            doc_id="internal_runbook",
            title="Refund Exception Runbook",
            source_uri="docs://internal/refund-exceptions.md",
            mime_type="text/markdown",
            content="Supervisor override codes are valid for 48 hours on damaged hardware returns.",
            metadata={"category": "runbook", "access_scope": "internal"},
        ),
    ]
    docs, _ = ingestor.ingest_batch(sources)
    chunker = DocumentChunker(ChunkConfig(max_chars=160, overlap_chars=25, min_chunk_chars=20))
    chunks = chunker.chunk_documents(docs)

    cfg = LLMConfig.from_env()
    gen = EmbeddingGenerator(
        config=cfg,
        embedding_model=DEFAULT_EMBEDDING_MODEL,
        batch_size=4,
        normalize=True,
        allow_dry_run=True,
        fallback_dim=24,
    )
    embedder = ChunkEmbedder(generator=gen, expected_dimensions=24)
    embedded, _ = embedder.embed_chunks(chunks)

    store = ChunkVectorStore()
    store.upsert_chunks(embedded)

    retriever = RAGRetriever(store=store, generator=gen)
    result = retriever.retrieve(
        RetrievalQuery(
            question="How many days do I have to return electronics and what is needed for warranty?",
            top_k=3,
            max_chunks_per_doc=2,
            filters={"access_scope": "public"},
        )
    )

    print("--- Day 137: RAG Retrieval ---")
    print(
        f"Question: {result.question!r} | evaluated={result.candidates_evaluated} "
        f"| filtered_out={result.filtered_out_count} | latency={result.latency_ms}ms\n"
    )
    for hit in result.hits:
        print(
            f"  #{hit.rank} [{hit.chunk_id}] score={hit.score:.4f} "
            f"(cos={hit.cosine_score:.4f}, lex={hit.lexical_score:.4f}) | {hit.title}"
        )
        print(f"    text: {hit.text}\n")