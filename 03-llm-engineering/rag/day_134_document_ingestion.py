from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import re
from typing import Any
import unicodedata


@dataclass(frozen=True)
class RawDocumentSource:
    doc_id: str
    title: str
    content: str
    source_uri: str
    mime_type: str = "text/plain"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class IngestedDocument:
    doc_id: str
    title: str
    text: str
    source_uri: str
    mime_type: str
    content_hash: str
    char_count: int
    word_count: int
    ingested_at: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class IngestionStats:
    total_seen: int = 0
    ingested_new: int = 0
    updated: int = 0
    skipped_unchanged: int = 0
    rejected: int = 0
    errors: list[str] = field(default_factory=list)


class DocumentIngestionError(ValueError):
    """Raised when a document fails validation or decoding checks."""


def strip_html_boilerplate(raw_html: str) -> str:
    """Removes script/style blocks and HTML tags while preserving basic block line breaks."""
    cleaned = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw_html, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"</(p|div|li|h[1-6]|tr|br)>", "\n", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    return html.unescape(cleaned)


def normalize_document_text(raw_text: str, mime_type: str = "text/plain") -> str:
    """Normalizes Unicode, line endings, markup, and whitespace while keeping paragraph boundaries."""
    if not isinstance(raw_text, str):
        raise DocumentIngestionError(f"Expected str content, got {type(raw_text).__name__}.")

    text = raw_text
    if mime_type == "text/html":
        text = strip_html_boilerplate(text)
    elif mime_type == "application/json":
        try:
            parsed = json.loads(text)
            text = json.dumps(parsed, ensure_ascii=False, indent=2)
        except json.JSONDecodeError as exc:
            raise DocumentIngestionError(f"Invalid JSON document content: {exc}") from exc

    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")

    normalized_lines: list[str] = []
    for line in text.split("\n"):
        collapsed = re.sub(r"[ \t]+", " ", line).strip()
        normalized_lines.append(collapsed)

    # Collapse 3+ consecutive newlines down to a single blank line (paragraph separator)
    joined = "\n".join(normalized_lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined).strip()
    return joined


def compute_content_hash(normalized_text: str) -> str:
    return hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()


class DocumentIngestor:
    """Validates, normalizes, hashes, and deduplicates documents for downstream RAG chunking."""

    def __init__(self, max_chars: int = 500_000, min_chars: int = 10):
        if min_chars < 1 or max_chars < min_chars:
            raise ValueError("Invalid min_chars / max_chars bounds.")
        self.min_chars = min_chars
        self.max_chars = max_chars
        self._manifest: dict[str, IngestedDocument] = {}

    @property
    def documents(self) -> list[IngestedDocument]:
        return list(self._manifest.values())

    def ingest_one(self, source: RawDocumentSource) -> tuple[str, IngestedDocument]:
        """
        Ingests a single RawDocumentSource.
        Returns (status, IngestedDocument) where status is 'new', 'updated', or 'unchanged'.
        """
        if not source.doc_id or not source.doc_id.strip():
            raise DocumentIngestionError("doc_id must be a non-empty string.")
        if not source.title or not source.title.strip():
            raise DocumentIngestionError(f"Document {source.doc_id!r} missing title.")
        if not source.source_uri or not source.source_uri.strip():
            raise DocumentIngestionError(f"Document {source.doc_id!r} missing source_uri.")

        clean_text = normalize_document_text(source.content, mime_type=source.mime_type)
        char_count = len(clean_text)

        if char_count < self.min_chars:
            raise DocumentIngestionError(
                f"Document {source.doc_id!r} too short after normalization ({char_count} < {self.min_chars} chars)."
            )
        if char_count > self.max_chars:
            raise DocumentIngestionError(
                f"Document {source.doc_id!r} exceeds max_chars limit ({char_count} > {self.max_chars})."
            )

        content_hash = compute_content_hash(clean_text)
        existing = self._manifest.get(source.doc_id)

        if existing is not None and existing.content_hash == content_hash:
            return "unchanged", existing

        status = "updated" if existing is not None else "new"
        ingested = IngestedDocument(
            doc_id=source.doc_id.strip(),
            title=" ".join(source.title.strip().split()),
            text=clean_text,
            source_uri=source.source_uri.strip(),
            mime_type=source.mime_type,
            content_hash=content_hash,
            char_count=char_count,
            word_count=len(clean_text.split()),
            ingested_at=datetime.now(timezone.utc).isoformat(),
            metadata=dict(source.metadata),
        )
        self._manifest[ingested.doc_id] = ingested
        return status, ingested

    def ingest_batch(self, sources: list[RawDocumentSource]) -> tuple[list[IngestedDocument], IngestionStats]:
        """Processes a batch of sources, isolating per-document validation failures."""
        stats = IngestionStats(total_seen=len(sources))
        accepted: list[IngestedDocument] = []

        for src in sources:
            try:
                status, doc = self.ingest_one(src)
                if status == "new":
                    stats.ingested_new += 1
                    accepted.append(doc)
                elif status == "updated":
                    stats.updated += 1
                    accepted.append(doc)
                else:
                    stats.skipped_unchanged += 1
            except DocumentIngestionError as exc:
                stats.rejected += 1
                stats.errors.append(str(exc))

        return accepted, stats

    @staticmethod
    def load_text_file(
        file_path: str | Path,
        doc_id: str,
        title: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> RawDocumentSource:
        """Loads a local .txt, .md, .html, or .json file into a RawDocumentSource."""
        path = Path(file_path)
        if not path.exists() or not path.is_file():
            raise DocumentIngestionError(f"Source file not found: {path}")

        ext_map = {
            ".txt": "text/plain",
            ".md": "text/markdown",
            ".html": "text/html",
            ".htm": "text/html",
            ".json": "application/json",
        }
        mime_type = ext_map.get(path.suffix.lower(), "text/plain")
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise DocumentIngestionError(f"UTF-8 decode failed for {path}: {exc}") from exc

        return RawDocumentSource(
            doc_id=doc_id,
            title=title or path.stem.replace("_", " ").replace("-", " ").title(),
            content=content,
            source_uri=str(path.resolve()),
            mime_type=mime_type,
            metadata=dict(metadata or {}),
        )


if __name__ == "__main__":
    ingestor = DocumentIngestor(min_chars=15, max_chars=50_000)

    sample_sources = [
        RawDocumentSource(
            doc_id="policy_returns_v1",
            title="Returns & Warranty Policy",
            mime_type="text/markdown",
            source_uri="docs://policies/returns.md",
            content=(
                "# Returns & Warranty Policy\r\n\r\n"
                "Customers may return unused electronics within 30 days of delivery.\n\n\n"
                "A valid receipt or order ID is required for all warranty claims."
            ),
            metadata={"category": "policy", "access_scope": "public"},
        ),
        RawDocumentSource(
            doc_id="faq_shipping_html",
            title="Shipping FAQ",
            mime_type="text/html",
            source_uri="https://example.internal/faq/shipping",
            content=(
                "<html><head><style>body{color:black;}</style>"
                "<script>console.log('tracking');</script></head>"
                "<body><h2>Shipping Times</h2>"
                "<p>Standard orders ship within 24 hours on business days.</p>"
                "<p>Express delivery arrives within 1 to 2 business days.</p></body></html>"
            ),
            metadata={"category": "faq", "access_scope": "public"},
        ),
        RawDocumentSource(
            doc_id="bad_empty_doc",
            title="Empty Draft",
            source_uri="docs://drafts/empty.txt",
            content="   \n\t  ",
        ),
    ]

    docs_pass1, stats1 = ingestor.ingest_batch(sample_sources)
    # Re-run same batch to verify idempotent deduplication
    docs_pass2, stats2 = ingestor.ingest_batch(sample_sources[:2])

    print("--- Day 134: RAG Document Ingestion ---")
    print(f"Pass 1 stats: {stats1}")
    print(f"Pass 2 stats (re-ingest unchanged): {stats2}\n")
    for doc in docs_pass1:
        print(
            f"  [{doc.doc_id}] words={doc.word_count} | hash={doc.content_hash[:12]}... | "
            f"source={doc.source_uri}"
        )
        print(f"    preview: {doc.text[:90]!r}...\n")