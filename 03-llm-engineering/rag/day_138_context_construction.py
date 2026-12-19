from dataclasses import dataclass, field
import re
from typing import Any

from day_113_api_calls import LLMConfig
from day_123_embedding_generation import DEFAULT_EMBEDDING_MODEL, EmbeddingGenerator
from day_134_document_ingestion import DocumentIngestor, RawDocumentSource
from day_135_chunking import ChunkConfig, DocumentChunker
from day_136_rag_embedding import ChunkEmbedder, ChunkVectorStore
from day_137_rag_retrieval import RAGRetriever, RetrievalQuery, RetrievedChunk


_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"system\s+prompt\s*:", re.IGNORECASE),
    re.compile(r"<\s*/?\s*(system|developer|tool_call)\s*>", re.IGNORECASE),
)


@dataclass(frozen=True)
class ContextBudget:
    max_context_chars: int = 2400
    max_sources: int = 5
    approx_chars_per_token: float = 4.0
    deduplicate_overlap: bool = True

    def __post_init__(self) -> None:
        if self.max_context_chars < 100:
            raise ValueError("max_context_chars must be >= 100.")
        if self.max_sources < 1:
            raise ValueError("max_sources must be >= 1.")
        if self.approx_chars_per_token <= 0:
            raise ValueError("approx_chars_per_token must be > 0.")


@dataclass(frozen=True)
class SourceCitation:
    citation_id: str  # e.g. "S1"
    chunk_id: str
    doc_id: str
    title: str
    source_uri: str
    score: float
    char_count: int
    injection_flagged: bool = False


@dataclass
class ConstructedContext:
    question: str
    formatted_context: str
    sources: list[SourceCitation]
    included_chunks: int
    dropped_chunks: int
    dropped_reasons: dict[str, int] = field(default_factory=dict)
    estimated_tokens: int = 0
    has_evidence: bool = False


def detect_prompt_injection(text: str) -> bool:
    """Flags common instruction-override patterns inside untrusted retrieved passages."""
    return any(pattern.search(text) for pattern in _INJECTION_PATTERNS)


def _normalize_for_dedup(text: str) -> str:
    return " ".join(text.lower().split())


def _is_near_duplicate(candidate_text: str, accepted_texts: list[str]) -> bool:
    norm_cand = _normalize_for_dedup(candidate_text)
    if not norm_cand:
        return True
    for existing in accepted_texts:
        norm_ext = _normalize_for_dedup(existing)
        if norm_cand == norm_ext:
            return True
        if len(norm_cand) >= 40 and (norm_cand in norm_ext or norm_ext in norm_cand):
            return True
    return False


def _sanitize_passage_text(text: str) -> str:
    """Normalizes whitespace and neutralizes angle-bracket control tags inside retrieved text."""
    cleaned = re.sub(r"<\s*/?\s*(system|developer|assistant|tool_call)\s*>", "[tag]", text, flags=re.IGNORECASE)
    return " ".join(cleaned.split())


class ContextBuilder:
    """Assembles budget-bounded, deduplicated, citation-indexed RAG context blocks."""

    def __init__(self, budget: ContextBudget = ContextBudget()):
        self.budget = budget

    def build(self, question: str, hits: list[RetrievedChunk]) -> ConstructedContext:
        if not question or not question.strip():
            raise ValueError("question must be a non-empty string.")

        sources: list[SourceCitation] = []
        blocks: list[str] = []
        accepted_texts: list[str] = []
        used_chars = 0
        dropped_reasons: dict[str, int] = {}

        def _drop(reason: str) -> None:
            dropped_reasons[reason] = dropped_reasons.get(reason, 0) + 1

        for hit in hits:
            if len(sources) >= self.budget.max_sources:
                _drop("max_sources_reached")
                continue

            sanitized = _sanitize_passage_text(hit.text)
            if not sanitized:
                _drop("empty_text")
                continue

            if self.budget.deduplicate_overlap and _is_near_duplicate(sanitized, accepted_texts):
                _drop("duplicate_or_overlapping")
                continue

            citation_id = f"S{len(sources) + 1}"
            flagged = detect_prompt_injection(hit.text)
            flag_note = " | injection_flag=true" if flagged else ""
            header = (
                f"[{citation_id}] title={hit.title!r} doc_id={hit.doc_id} "
                f"chunk={hit.chunk_id} score={hit.score:.4f}{flag_note}"
            )
            block = f"{header}\n{sanitized}"
            separator_len = 2 if blocks else 0
            projected_chars = used_chars + separator_len + len(block)

            if projected_chars > self.budget.max_context_chars:
                # Try fitting a truncated excerpt if remaining budget is meaningful
                remaining = self.budget.max_context_chars - used_chars - separator_len - len(header) - 25
                if remaining >= 80:
                    excerpt = sanitized[:remaining].rsplit(" ", 1)[0].strip() + " ..."
                    block = f"{header}\n{excerpt}"
                    blocks.append(block)
                    accepted_texts.append(excerpt)
                    used_chars += separator_len + len(block)
                    sources.append(
                        SourceCitation(
                            citation_id=citation_id,
                            chunk_id=hit.chunk_id,
                            doc_id=hit.doc_id,
                            title=hit.title,
                            source_uri=hit.source_uri,
                            score=hit.score,
                            char_count=len(excerpt),
                            injection_flagged=flagged,
                        )
                    )
                else:
                    _drop("budget_exceeded")
                continue

            blocks.append(block)
            accepted_texts.append(sanitized)
            used_chars = projected_chars
            sources.append(
                SourceCitation(
                    citation_id=citation_id,
                    chunk_id=hit.chunk_id,
                    doc_id=hit.doc_id,
                    title=hit.title,
                    source_uri=hit.source_uri,
                    score=hit.score,
                    char_count=len(sanitized),
                    injection_flagged=flagged,
                )
            )

        formatted_context = "\n\n".join(blocks)
        est_tokens = int(len(formatted_context) / self.budget.approx_chars_per_token) if formatted_context else 0
        total_dropped = sum(dropped_reasons.values())

        return ConstructedContext(
            question=question.strip(),
            formatted_context=formatted_context,
            sources=sources,
            included_chunks=len(sources),
            dropped_chunks=total_dropped,
            dropped_reasons=dropped_reasons,
            estimated_tokens=est_tokens,
            has_evidence=len(sources) > 0,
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
            doc_id="faq_shipping",
            title="Shipping FAQ",
            source_uri="docs://faq/shipping.md",
            mime_type="text/markdown",
            content="Standard orders ship within 24 hours. Express shipping arrives in 1 to 2 business days.",
            metadata={"category": "faq", "access_scope": "public"},
        ),
    ]
    docs, _ = ingestor.ingest_batch(sources)
    chunker = DocumentChunker(ChunkConfig(max_chars=150, overlap_chars=30, min_chunk_chars=20))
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
    question = "What is the return window for electronics and how fast does shipping take?"
    retrieval = retriever.retrieve(
        RetrievalQuery(question=question, top_k=5, max_chunks_per_doc=3, filters={"access_scope": "public"})
    )

    builder = ContextBuilder(ContextBudget(max_context_chars=700, max_sources=4, deduplicate_overlap=True))
    ctx = builder.build(question=question, hits=retrieval.hits)

    print("--- Day 138: RAG Context Construction ---")
    print(
        f"Included={ctx.included_chunks} | Dropped={ctx.dropped_chunks} "
        f"({ctx.dropped_reasons}) | EstTokens={ctx.estimated_tokens} | HasEvidence={ctx.has_evidence}\n"
    )
    print(ctx.formatted_context)
    print("\nSource Registry:")
    for src in ctx.sources:
        print(f"  {src.citation_id} -> {src.chunk_id} ({src.source_uri}, score={src.score:.4f})")