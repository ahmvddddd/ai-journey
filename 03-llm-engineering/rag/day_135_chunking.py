from dataclasses import dataclass, field
import hashlib
import re
from typing import Any

from day_134_document_ingestion import IngestedDocument, RawDocumentSource, DocumentIngestor


@dataclass(frozen=True)
class ChunkConfig:
    max_chars: int = 500
    overlap_chars: int = 80
    min_chunk_chars: int = 20

    def __post_init__(self) -> None:
        if self.max_chars < 50:
            raise ValueError("max_chars must be >= 50.")
        if self.overlap_chars < 0 or self.overlap_chars >= self.max_chars:
            raise ValueError("overlap_chars must be >= 0 and strictly less than max_chars.")
        if self.min_chunk_chars < 1 or self.min_chunk_chars > self.max_chars:
            raise ValueError("min_chunk_chars must be in [1, max_chars].")


@dataclass(frozen=True)
class TextChunk:
    chunk_id: str
    doc_id: str
    chunk_index: int
    text: str
    char_start: int
    char_end: int
    word_count: int
    metadata: dict[str, Any] = field(default_factory=dict)


def build_chunk_id(doc_id: str, chunk_index: int, doc_content_hash: str) -> str:
    """Produces a deterministic chunk identifier tied to document version hash and index."""
    digest = hashlib.sha256(f"{doc_id}:{chunk_index}:{doc_content_hash}".encode("utf-8")).hexdigest()[:12]
    return f"{doc_id}::c{chunk_index:03d}::{digest}"


def _split_oversized_unit(unit: str, max_chars: int) -> list[str]:
    """Splits a single unit longer than max_chars along word boundaries without breaking words."""
    if len(unit) <= max_chars:
        return [unit]

    words = unit.split()
    pieces: list[str] = []
    current_words: list[str] = []
    current_len = 0

    for word in words:
        word_len = len(word)
        sep_len = 1 if current_words else 0
        if current_words and (current_len + sep_len + word_len > max_chars):
            pieces.append(" ".join(current_words))
            current_words = [word]
            current_len = word_len
        else:
            current_words.append(word)
            current_len += sep_len + word_len

    if current_words:
        pieces.append(" ".join(current_words))

    # Hard fallback only if a single unbroken token exceeds max_chars
    final_pieces: list[str] = []
    for piece in pieces:
        if len(piece) <= max_chars:
            final_pieces.append(piece)
        else:
            for start in range(0, len(piece), max_chars):
                final_pieces.append(piece[start : start + max_chars])
    return final_pieces


def _split_into_atomic_units(text: str, max_chars: int) -> list[str]:
    """Breaks normalized document text into paragraph/sentence-level units bounded by max_chars."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    units: list[str] = []

    for para in paragraphs:
        if len(para) <= max_chars:
            units.append(para)
            continue

        # Split long paragraphs into sentence-like segments first
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", para) if s.strip()]
        if len(sentences) <= 1:
            units.extend(_split_oversized_unit(para, max_chars))
            continue

        for sent in sentences:
            units.extend(_split_oversized_unit(sent, max_chars))

    return units


class DocumentChunker:
    """Packs atomic text units into bounded overlapping TextChunk items with provenance."""

    def __init__(self, config: ChunkConfig = ChunkConfig()):
        self.config = config

    def chunk_document(self, doc: IngestedDocument) -> list[TextChunk]:
        units = _split_into_atomic_units(doc.text, max_chars=self.config.max_chars)
        if not units:
            return []

        windows: list[str] = []
        current_parts: list[str] = []
        current_len = 0

        for unit in units:
            unit_len = len(unit)
            sep_len = 2 if current_parts else 0

            if current_parts and (current_len + sep_len + unit_len > self.config.max_chars):
                windows.append("\n\n".join(current_parts))

                # Carry forward trailing characters up to overlap_chars
                tail_budget = self.config.overlap_chars
                if tail_budget > 0:
                    merged_prev = "\n\n".join(current_parts)
                    overlap_slice = merged_prev[-tail_budget:].lstrip()
                    # Start overlap on a word boundary when possible
                    space_idx = overlap_slice.find(" ")
                    if 0 < space_idx < len(overlap_slice) // 2:
                        overlap_slice = overlap_slice[space_idx + 1 :]
                    if overlap_slice and (len(overlap_slice) + 2 + unit_len <= self.config.max_chars):
                        current_parts = [overlap_slice, unit]
                        current_len = len("\n\n".join(current_parts))
                    else:
                        current_parts = [unit]
                        current_len = unit_len
                else:
                    current_parts = [unit]
                    current_len = unit_len
            else:
                current_parts.append(unit)
                current_len += sep_len + unit_len

        if current_parts:
            windows.append("\n\n".join(current_parts))

        # Merge tiny trailing window if below min_chunk_chars and previous chunk exists
        if len(windows) > 1 and len(windows[-1]) < self.config.min_chunk_chars:
            candidate = f"{windows[-2]}\n\n{windows[-1]}"
            if len(candidate) <= int(self.config.max_chars * 1.25):
                windows[-2] = candidate
                windows.pop()

        chunks: list[TextChunk] = []
        search_cursor = 0

        for idx, win_text in enumerate(windows):
            found_pos = doc.text.find(win_text, search_cursor)
            if found_pos != -1:
                char_start = found_pos
                char_end = found_pos + len(win_text)
                search_cursor = max(search_cursor, char_start + 1)
            else:
                # Fallback span when overlap text was trimmed at boundary
                char_start = search_cursor
                char_end = char_start + len(win_text)

            chunk_meta: dict[str, Any] = {
                **doc.metadata,
                "title": doc.title,
                "source_uri": doc.source_uri,
                "content_hash": doc.content_hash,
                "chunk_index": idx,
            }
            chunks.append(
                TextChunk(
                    chunk_id=build_chunk_id(doc.doc_id, idx, doc.content_hash),
                    doc_id=doc.doc_id,
                    chunk_index=idx,
                    text=win_text,
                    char_start=char_start,
                    char_end=char_end,
                    word_count=len(win_text.split()),
                    metadata=chunk_meta,
                )
            )

        return chunks

    def chunk_documents(self, docs: list[IngestedDocument]) -> list[TextChunk]:
        all_chunks: list[TextChunk] = []
        for doc in docs:
            all_chunks.extend(self.chunk_document(doc))
        return all_chunks


if __name__ == "__main__":
    ingestor = DocumentIngestor(min_chars=15, max_chars=50_000)
    raw_doc = RawDocumentSource(
        doc_id="guide_pgvector_rag",
        title="pgvector RAG Architecture Guide",
        source_uri="docs://architecture/pgvector-rag.md",
        mime_type="text/markdown",
        content=(
            "Vector databases store dense embeddings alongside relational columns in PostgreSQL. "
            "Fixed-dimension vector columns enforce schema consistency across ingestion and query paths.\n\n"
            "Cosine distance (<=>) measures angular separation between vectors, making it a strong default "
            "for normalized text embeddings. Always order by raw distance ascending with an explicit LIMIT.\n\n"
            "Metadata filters narrow candidates by category, stock status, or access permissions before or "
            "alongside similarity scoring so answers stay grounded in authorized, relevant records."
        ),
        metadata={"category": "architecture", "access_scope": "engineering"},
    )

    docs, _ = ingestor.ingest_batch([raw_doc])
    chunker = DocumentChunker(ChunkConfig(max_chars=240, overlap_chars=45, min_chunk_chars=30))
    chunks = chunker.chunk_documents(docs)

    print("--- Day 135: RAG Document Chunking ---")
    print(f"Document: {docs[0].doc_id} ({docs[0].char_count} chars) -> {len(chunks)} chunks\n")
    for ch in chunks:
        print(
            f"  [{ch.chunk_id}] chars={len(ch.text)} words={ch.word_count} "
            f"span=({ch.char_start}, {ch.char_end}) scope={ch.metadata.get('access_scope')}"
        )
        print(f"    text: {ch.text!r}\n")