# Week 21 Reflection Report — Enterprise RAG Architecture, Document Upload & Extraction, Transactional pgvector Indexing, Multi-Tenant Hybrid Retrieval, Streaming Chat & Phase 4 Evaluation

## 1. Weekly Overview & Objectives

* **Focus Area:** Enterprise RAG Architecture & Boundaries (`DocumentMetadata`, `StreamChatRequest`, Next.js BFF/FastAPI/PostgreSQL topology, SSE protocol), Document Upload & Async Job Registry (`web/app/api/documents/route.ts`, `api/app/routes/documents.py`, `UploadAcceptedResponse`, `IngestionJobRecord`, `_sanitize_filename`, `_LATEST_HASH_BY_DOC`), Format-Specific Extraction & Tenant-Scoped Chunking (`api/app/pipelines/extraction.py`, `ExtractionError`, `ExtractedDocument`, `ExtractedChunk`, `_extract_html_sections`, `_extract_markdown_sections`, `_extract_pdf_sections`, `extract_document`, `chunk_extracted_document`), Transactional `pgvector` Schema & Batched Embeddings (`api/sql/001_init_pgvector.sql`, `rag_chunks`, `api/app/pipelines/embeddings.py`, `format_chunk_for_embedding`, `RagEmbeddingIndexer`, `IndexBatchReport`), Multi-Tenant Hybrid Retrieval & Scope Isolation (`api/app/pipelines/retrieval.py`, `TenantRetrievalRequest`, `HybridChunkHit`, `HybridRetrievalReport`, `TenantHybridRetriever`), Streaming Chat Interface (`api/app/routes/chat.py`, `ChatStreamRequest`, `build_chat_stream_generator`, `web/app/api/chat/route.ts`, `web/components/ChatStreamPanel.tsx`), and Phase 4 RAG Evaluation Harness (`eval/run_eval.py`, `build_20_doc_corpus`, `build_eval_questions`, `run_phase4_eval`, `eval/phase4_report.json`)

* **Total Time Spent:** 14.0 hours

* **Status:** Complete

### Key Deliverables Completed

* [x] **Day 141 — Enterprise RAG Architecture, Boundaries & Eval Blueprint:** Defined the end-to-end topology connecting Next.js App Router/BFF routes (`/api/chat`, `/api/documents/upload`) to FastAPI and PostgreSQL `pgvector`, specified tenant isolation (`tenant_id`, `access_scope`) and `<context>` prompt-injection boundaries, documented the four-event SSE streaming protocol (`meta`, `token`, `done`, `error`), implemented starter Pydantic schemas (`DocumentMetadata`, `StreamChatRequest`), and outlined the 20-document Day 147 evaluation blueprint

* [x] **Day 142 — Document Upload, SHA-256 Deduplication & Async Job Registry:** Built the Next.js BFF upload handler (`web/app/api/documents/route.ts`) enforcing `tenant_id` context, `10 MB` size limits, MIME-type allowlisting, and `x-request-id` correlation forwarding, plus the FastAPI endpoint (`POST /v1/documents/upload`, `GET /v1/documents/jobs/{job_id}`) with filename sanitization (`_sanitize_filename`), SHA-256 `content_hash` deduplication (`_LATEST_HASH_BY_DOC`), `202 Accepted` async job queuing (`BackgroundTasks`, `IngestionJobRecord`), and idempotent `unchanged` handling

* [x] **Day 143 — Format-Specific Extraction, Section/Page Provenance & Tenant-Scoped Chunking:** Implemented `api/app/pipelines/extraction.py` with immutable `ExtractedDocument` and `ExtractedChunk` contracts, NFKC Unicode normalization (`_normalize_whitespace`), Markdown heading splitting (`_extract_markdown_sections`), HTML boilerplate removal (`_extract_html_sections`), validated JSON pretty-printing, optional page-indexed `pypdf` extraction (`_extract_pdf_sections`), fail-loudly `ExtractionError` handling for empty/scanned PDFs, and `chunk_extracted_document` with `tenant_id`-scoped deterministic `chunk_id` hashing

* [x] **Day 144 — Transactional `pgvector` Schema, Batched Embeddings & Stale-Chunk Pruning:** Created `api/sql/001_init_pgvector.sql` defining `rag_chunks` with `UNIQUE (tenant_id, chunk_id)`, locked `vector(1536)` dimensionality, B-tree filter indexes, and an HNSW cosine index (`m = 16, ef_construction = 64`). Built `RagEmbeddingIndexer` (`api/app/pipelines/embeddings.py`) with contextualized `format_chunk_for_embedding`, `validate_vector` and `math.isfinite` checks, offline `_fallback_unit_vector` dry-run support, and atomic `BEGIN ... COMMIT` upsert plus stale-version pruning (`DELETE ... WHERE tenant_id = %s AND doc_id = %s AND content_hash <> %s`)

* [x] **Day 145 — Multi-Tenant Hybrid Retrieval, Scope Isolation & Diversity Capping:** Implemented `TenantHybridRetriever` (`api/app/pipelines/retrieval.py`) combining `pgvector` cosine distance (`<=>`) and PostgreSQL full-text search (`to_tsvector`, `websearch_to_tsquery`, `ts_rank_cd`) with pre-ranking `WHERE tenant_id = %s AND access_scope = ANY(%s)` isolation, `SET LOCAL hnsw.ef_search` tuning, per-query `max_lex` normalization, `alpha` blending, `min_score` thresholding, `max_chunks_per_doc` diversity capping, `ContextBuilder` integration, and guided leak-test/over-fetch analysis

* [x] **Day 146 — Streaming Chat Interface, FastAPI SSE Endpoint & Next.js BFF Proxy:** Built `POST /v1/chat/stream` (`api/app/routes/chat.py`) emitting typed `meta`, `token`, `done`, and `error` SSE events with `ABSTENTION_TEXT` short-circuiting and `verify_citations` checks, implemented the Next.js BFF stream proxy (`web/app/api/chat/route.ts`) enforcing server-derived `tenant_id`, propagating `req.signal`, and disabling proxy buffering (`X-Accel-Buffering: no`), and built `ChatStreamPanel.tsx` with incremental `ReadableStream` parsing, abort/stop controls, `[S#]` source registries, and `invalid_citations` telemetry

* [x] **Day 147 — Phase 4 RAG Evaluation Harness & 20-Document Milestone Assessment:** Built `eval/run_eval.py` with a deterministic 20-document enterprise corpus (`build_20_doc_corpus`, including restricted-scope and versioned docs) and 12 evaluation queries (`Q01`–`Q12`) across factual, multi-document, unanswerable, and ambiguous categories. Implemented `run_phase4_eval` computing `retrieval_recall`, `abstention_accuracy`, `hallucination_rate`, `mean_answer_quality`, `p50`/`p95` latency, and token usage against configurable CI pass/fail gates, exporting `eval/phase4_report.json`

## 2. Technical Mastery & Code Benchmarks

### Multi-Tenant Isolation, Transactional Consistency & Failure Transparency

* Enforced tenant and scope isolation at every layer: deriving `tenant_id` in the Next.js BFF, including `tenant_id` in `chunk_id` SHA-256 digests and `UNIQUE (tenant_id, chunk_id)` database constraints, and binding `tenant_id = %s` and `access_scope = ANY(%s)` inside SQL `WHERE` clauses prior to vector ranking.
* Prevented stale-chunk leaks and empty-document read windows during re-ingestion by upserting new `content_hash` chunks before deleting prior versions within a single PostgreSQL transaction, while raising explicit `ExtractionError` failures on malformed JSON or scanned/image-only PDFs instead of silently indexing empty text.

### Streaming Observability, Grounded Synthesis & Quantitative Evaluation

* Delivered an auditable end-to-end streaming contract (`meta`, `token`, `done`, `error`) with proxy buffering disabled (`X-Accel-Buffering: no`, `Cache-Control: no-cache, no-transform`), `AbortSignal` cancellation forwarding, and client-side display of `[S#]` source metadata, abstention status, latency, token counts, and `invalid_citations`.
* Formalized regression gating via `run_phase4_eval` (`min_retrieval_recall=0.70`, `min_abstention_accuracy=1.0`, `max_hallucination_rate=0.10`, `min_answer_quality=0.65`), combining restricted-scope abstention probes (`Q09`) with per-query latency percentiles (`p50`/`p95`) and persistent JSON reporting (`eval/phase4_report.json`).

## 3. Implementation Synthesis: Full-Stack Enterprise Knowledge Assistant (Days 141–147)

* **Problem Domain:** Elevating the modular RAG pipeline from Week 20 into a multi-tenant, full-stack Enterprise Knowledge Assistant backed by FastAPI, Next.js BFF/App Router, PostgreSQL `pgvector`, SSE streaming, and an automated 20-document evaluation suite.

* **System Stack:**

  1. **Architecture, Upload & Extraction Layer (`day-141` to `day-143`):** Established BFF-to-FastAPI boundaries, sanitized multipart uploads with SHA-256 deduplication and `202 Accepted` async job tracking (`documents.py`, `documents/route.ts`), and extracted format-specific text with section/page provenance and tenant-scoped chunking (`extraction.py`).
  2. **Storage & Retrieval Layer (`day-144` & `day-145`):** Defined the `rag_chunks` HNSW schema (`001_init_pgvector.sql`), indexed validated vectors with atomic upsert and stale-version pruning (`embeddings.py`), and queried with pre-filtered hybrid dense + full-text scoring and per-document diversity caps (`retrieval.py`).
  3. **Streaming Chat & Evaluation Layer (`day-146` & `day-147`):** Exposed `POST /v1/chat/stream` through a non-buffering Next.js proxy to `ChatStreamPanel.tsx`, and locked in baseline CI quality gates across the 20-document corpus via `eval/run_eval.py` and `eval/phase4_report.json`.

## 4. Key Takeaways & Adjustments for Week 22

* **Focus Area:** Phase 03 Continuation — Transitioning into Day 148+ AI Engineering following completion of the Day 147 Phase 4 RAG Milestone Assessment
* **Objectives:** Run the `eval/run_eval.py` suite against live embedding/chat models and a live PostgreSQL `pgvector` instance (asserting `mode == "live"`), replace the in-memory `_JOBS` dict with a durable `ingestion_jobs` table, and close the dense-first lexical blind spot with a two-leg dense + FTS Reciprocal Rank Fusion (RRF) query.
* **Next Steps:** Archive `week-21.md` under `progress/weekly-reviews/`, ensure `progress.md` reflects the checked-off Day 147 RAG assessment milestone, and begin Day 148.