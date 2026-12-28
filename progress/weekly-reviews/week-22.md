# Week 22 Reflection Report — FastAPI Basics, Strict Wire Contracts, Pydantic v2, Authentication & RBAC, Async Operations & Error Handling

## 1. Weekly Overview & Objectives

* **Focus Area:** Core FastAPI Concepts & Lifespan Management (`api/app/main.py`, `create_app`, `AppSettings`, `ServiceContainer`, `lifespan`, `/healthz`, `/readyz`, `attach_request_id`, `get_request_id`), Strict Request/Response Wire Contracts (`api/app/contracts.py`, `ChatQueryRequest`, `ChatQueryResponse`, `CitationSourceResponse`, `DocumentJobResponse`, `ApiErrorResponse`, `extra="forbid"`, cursor-based `next_cursor` pagination), Pydantic v2 Validation & Redaction (`api/app/schemas_v2.py`, `IngestionSource` discriminated union, `RetrievalPolicy`, `ProviderCredentials`, `SecretStr`, `format_validation_errors`), Authentication & RBAC Scope Enforcement (`api/app/auth.py`, `AuthContext`, `ROLE_MAX_SCOPES`, `_verify_hmac_token`, `verify_bff_hmac_signature`, `get_auth_context`, `require_roles`, `resolve_effective_scopes`), Async Concurrency & Resilient Upstream Calls (`api/app/async_runtime.py`, `RetryPolicy`, `TransientUpstreamError`, `call_with_timeout_and_retry`, `BoundedAsyncPool`, `gather_with_partial_failures`), and Domain Error Hierarchy & SSE Framing (`api/app/errors.py`, `AppError`, `TenantScopeError`, `DocumentNotFoundError`, `VectorDimensionError`, `UpstreamTimeoutError`, `format_sse_error`, `register_exception_handlers`)

* **Total Time Spent:** 12.0 hours

* **Status:** Complete

### Key Deliverables Completed

* [x] **Day 148 — FastAPI Basics, Lifespan Management, Dependency Injection & Health Probes:** Built the production-ready FastAPI application factory (`create_app`) in `api/app/main.py` with `AppSettings`, `ServiceContainer` stored on `app.state`, and an `@asynccontextmanager` `lifespan` hook for startup initialization and graceful shutdown draining. Split lightweight liveness (`/healthz`) from readiness gating (`/readyz` returning `200`/`503` with `uptime_s`), added `attach_request_id` HTTP middleware echoing `x-request-id`, and documented trade-offs covering `lifespan` vs. import-time pools, `app.dependency_overrides[get_container]` testing, and static-before-dynamic Starlette route registration order

* [x] **Day 149 — FastAPI Request & Response Models, Strict Wire Contracts & Cursor Pagination:** Separated internal pipeline dataclasses and DB rows from explicit `*Request`, `*Response`, and list-envelope wire contracts in `api/app/contracts.py`. Implemented `POST /v1/chat/query` (`ChatQueryResponse`, `422` validation docs) and `GET /v1/documents/jobs/{job_id}` (`DocumentJobResponse` with `response_model_exclude_none=True`), established `snake_case` consistency and server-derived `tenant_id` rules, and documented why `ConfigDict(extra="forbid")` catches schema drift early and why opaque `next_cursor` keyset pagination prevents duplicates/skips during active re-indexing

* [x] **Day 150 — Pydantic v2 Validators, Discriminated Unions & SecretStr Guardrails:** Implemented `api/app/schemas_v2.py` with a tagged `IngestionSource` union (`Field(discriminator="kind")`) spanning `upload_file`, `crawl_url`, and `json_record`, each enforcing `extra="forbid"`. Built `RetrievalPolicy` with `@field_validator` slug normalization (`SlugPattern`) and `@model_validator(mode="after")` cross-field latency/grounding invariants (`top_k * candidate_multiplier <= 100`), wrapped credentials in `SecretStr` (`ProviderCredentials`, `safe_summary()`), and added `format_validation_errors()` for clean `{"field", "message"}` error lists

* [x] **Day 151 — Authentication, RBAC Scopes & BFF HMAC Signature Verification:** Built `api/app/auth.py` with immutable `AuthContext` contracts and `ROLE_MAX_SCOPES` (`viewer`, `member`, `admin`, `compliance`), constant-time HMAC-SHA256 verification (`hmac.compare_digest`) for both compact bearer tokens (`_verify_hmac_token`) and Next.js BFF signatures (`verify_bff_hmac_signature` with `max_skew_sec` replay bounds), `require_roles` guards, and `resolve_effective_scopes` intersection. Secured `POST /v1/chat/query` and `DELETE /v1/documents/{doc_id}`, documenting why zero-overlap scope requests raise `403 Forbidden` and why `await request.body()` is safe before Pydantic parsing

* [x] **Day 152 — Async Operations, Bounded Concurrency & Resilient Upstream Calls:** Built `api/app/async_runtime.py` with `RetryPolicy`, `TransientUpstreamError`, `call_with_timeout_and_retry()` (per-attempt `asyncio.wait_for`, exponential backoff + jitter, `asyncio.CancelledError` re-raising), `BoundedAsyncPool` (`asyncio.Semaphore`, `ThreadPoolExecutor`, `run_limited`, `run_blocking`, `embed_batches_concurrently`, `close`), and `gather_with_partial_failures()`. Documented `asyncio` blocking risks (PDF parsing, sync embedding HTTP calls), sorting `(idx, vectors)` defenses, and a dense/lexical partial-failure degradation policy matrix

* [x] **Day 153 — Error Handling, Domain Exception Hierarchy & SSE Mid-Stream Errors:** Created `api/app/errors.py` with `AppError` and concrete subclasses (`TenantScopeError`, `DocumentNotFoundError`, `VectorDimensionError`, `UpstreamTimeoutError`), unified `ApiErrorResponse` formatting with `x-request-id` across every handler in `register_exception_handlers(app)`, `Retry-After` restricted to retryable errors, `"body"` stripping from `RequestValidationError` `loc` tuples, and `format_sse_error()` for in-band `event: error` frames after `StreamingResponse` commits `200 OK`

## 2. Technical Mastery & Code Benchmarks

### Wire-Boundary Discipline, Security Hardening & Secret Hygiene

* Locked down API boundaries across three reinforcing layers: strict Pydantic v2 validation (`extra="forbid"`, discriminated unions, cross-field over-fetch caps), zero-trust authentication (`tenant_id` and `allowed_scopes` derived from verified HMAC bearer tokens or BFF signatures with constant-time checks and `max_skew_sec` replay windows), and fail-closed `403 Forbidden` scope intersection.
* Prevented accidental credential and internal-state leaks by wrapping secrets in `SecretStr` (`safe_summary()`), logging full tracebacks only server-side keyed by `request_id`, returning generic `internal_error` payloads on unhandled `500`s, and keeping `Retry-After` headers strictly off deterministic `4xx` responses (`401`, `403`, `422`).

### Concurrency Safety, Lifecycle Determinism & Streaming Error Transparency

* Separated module import from I/O initialization using `lifespan` and `app.state.container`, enabling safe prefork workers, deterministic `/readyz` gating (`503` until ready, `ready = False` on `SIGTERM` drain), and isolated `app.dependency_overrides[get_container]` tests without live PostgreSQL.
* Paired non-blocking async orchestration (`BoundedAsyncPool`, `call_with_timeout_and_retry`, `asyncio.CancelledError` propagation, partial-failure fan-out) with protocol-accurate SSE error handling (`format_sse_error` emitting in-band `event: error` frames once HTTP `200` headers are flushed).

## 3. Implementation Synthesis: Production-Grade FastAPI Service Layer (Days 148–153)

* **Problem Domain:** Hardening the FastAPI backend that powers the Enterprise Knowledge Assistant from Week 21 with production-grade lifecycle management, strict Pydantic v2 wire contracts, zero-trust auth/RBAC, bounded async execution, and unified HTTP/SSE error handling.

* **System Stack:**

  1. **App Lifecycle & Contract Layer (`day-148` to `day-150`):** Structured `create_app()`, `lifespan`, split `/healthz`/`/readyz` probes, and `x-request-id` correlation middleware (`main.py`); isolated `*Request`/`*Response`/cursor-pagination wire contracts (`contracts.py`); and enforced Pydantic v2 discriminated unions, cross-field invariants, and `SecretStr` redaction (`schemas_v2.py`).
  2. **Security, Runtime & Error Layer (`day-151` to `day-153`):** Added HMAC bearer and BFF signature authentication with role-to-scope RBAC intersection (`auth.py`); bounded concurrency, blocking I/O offload, timeouts, retries, and partial-failure fan-out (`async_runtime.py`); and centralized domain exceptions with HTTP and SSE error handlers (`errors.py`).

## 4. Key Takeaways & Adjustments for Week 23

* **Focus Area:** Phase 04 Continuation — Expanding AI Engineering backend services and integrating the hardened FastAPI foundation with testing, observability, and deployment workflows
* **Objectives:** Address the subtle follow-up gaps surfaced during Week 22 reviews: bind HTTP method, path, `x_bff_tenant_id`, and `x_bff_role` inside `verify_bff_hmac_signature` alongside TLS/nonce replay protection; move semaphore acquisition outside `asyncio.wait_for()` in `embed_batches_concurrently()` for strict concurrency under timeouts; return structured multi-field validation details in `handle_validation_error`; and pair `app.dependency_overrides` unit tests with at least one real `lifespan` integration test.
* **Next Steps:** Archive `week-22.md` under `progress/weekly-reviews/`, update `progress.md` with the Week 22 review link, and begin Day 154.