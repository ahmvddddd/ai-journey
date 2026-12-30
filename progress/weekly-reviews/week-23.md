# Week 23 Reflection Report — Async Architecture, Durable Job Queues, Redis Coordination, Multi-Tenant Caching, Rate Limiting & Failure Handling

## 1. Weekly Overview & Objectives

* **Focus Area:** Workload-Isolated Async Architecture (`api/app/async_architecture.py`, `WorkloadClass`, `WorkloadBudget`, `DEFAULT_WORKLOAD_BUDGETS`, `AsyncWorkloadRouter`, `execute`, `snapshot`), Durable Lease-Based Job Queue (`api/app/queue_runtime.py`, `JobState`, `QueueJob`, `DurableJobQueue`, `enqueue`, `claim`, `ack`, `nack`, `replay_dead_letter`, `stats`), Redis Coordination & Safe Fallback (`api/app/redis_store.py`, `RedisConfig`, `build_redis_key`, `hash_cache_key`, `InMemoryRedisFallback`, `RedisCoordinator`, `acquire_lock`, `release_lock`, `set_json`, `get_json`), Multi-Tenant RAG Caching & Single-Flight (`api/app/cache_layer.py`, `CachePolicy`, `normalize_question`, `build_embedding_cache_key`, `build_retrieval_cache_key`, `build_answer_cache_key`, `RagCacheLayer`, `get_corpus_epoch`, `bump_corpus_epoch`, `get_or_compute`, `stats`), Token-Bucket Rate Limiting (`api/app/rate_limiter.py`, `RateLimitPolicy`, `DEFAULT_RATE_POLICIES`, `RateLimitDecision`, `RateLimitExceededError`, `TenantRateLimiter`, `enforce_rate_limit`, `apply_rate_headers`), and Circuit Breakers, Request Deadlines & Graceful Degradation (`api/app/resilience.py`, `CircuitState`, `CircuitConfig`, `CircuitOpenError`, `CircuitBreaker`, `RequestDeadline`, `DegradedOutcome`, `call_with_breaker_and_fallback`)

* **Total Time Spent:** 12.0 hours

* **Status:** Complete

### Key Deliverables Completed

* [x] **Day 155 — Async Architecture, Workload Isolation & Admission Backpressure:** Defined sync vs. async vs. out-of-band boundaries separating latency-critical request/SSE paths from throughput-critical background workers. Built `AsyncWorkloadRouter` in `api/app/async_architecture.py` with isolated per-class `asyncio.Semaphore` limits (`INTERACTIVE_CHAT`: 32/25s, `INGESTION_BATCH`: 4/120s, `EVALUATION`: 2/300s), `queue_wait_timeout_sec` admission control, `asyncio.CancelledError` propagation, and `snapshot()` telemetry. Documented mapping queue-wait `TimeoutError` to `429`/`503` (not `504`) and splitting in-process memory guards from PostgreSQL/Redis durability

* [x] **Day 156 — Durable Job Queues, Leases, Backoff & Dead-Letter Handling:** Implemented the `DurableJobQueue` reference runtime in `api/app/queue_runtime.py` combining at-least-once delivery with tenant-scoped `(tenant_id, idempotency_key)` deduplication, visibility timeouts (`locked_until`), exponential backoff (`RETRYING`), and `DEAD_LETTER` transitions with `replay_dead_letter()` and `stats()`. Documented why both `enqueue()` idempotency keys and `pgvector` `ON CONFLICT (tenant_id, chunk_id)` upserts are required, when to pass `retryable=False` straight to DLQ, and the PostgreSQL `FOR UPDATE SKIP LOCKED` alternative

* [x] **Day 157 — Redis Coordination, Key Namespacing & Safe Fallback:** Built `api/app/redis_store.py` with `RedisConfig`, tenant- and version-namespaced key helpers (`build_redis_key`, `hash_cache_key`), TTL-aware `InMemoryRedisFallback`, and `RedisCoordinator` supporting JSON records, `NX` lease locks, and a short-circuit cooldown (`_trip_circuit`). Documented cross-domain `allkeys-lru` eviction coupling between caches and rate-limit counters, non-atomic `release_lock()` GC-pause races (requiring Lua compare-and-delete), and mandatory `tenant_id` scoping on cache and lock keys

* [x] **Day 158 — Multi-Tenant RAG Caching, Single-Flight Coalescing & Epoch Invalidation:** Built `RagCacheLayer` in `api/app/cache_layer.py` backed by `RedisCoordinator`, implementing three TTL-tiered layers: query embeddings (`86_400s`), retrieval hits (`300s`), and grounded answers (`120s`) with short negative TTLs (`30s`). Added O(1) `corpus_epoch` invalidation (`get_corpus_epoch`, `bump_corpus_epoch`), async single-flight coalescing (`_inflight` with `asyncio.shield()`), and `stats()` hit-rate telemetry, documenting scope-omission cache poisoning risks and why `answer_ttl_sec` is intentionally shorter than `embedding_ttl_sec`

* [x] **Day 159 — Token-Bucket Rate Limiting, Route-Group Policies & Fail-Mode Guardrails:** Implemented `TenantRateLimiter` in `api/app/rate_limiter.py` keyed by verified `AuthContext` (`tenant_id`, optional `subject`) across cost-differentiated route groups (`chat_stream`, `ingestion_upload`, `eval_run`, `read_api`). Added `RateLimitDecision.headers()` (`X-RateLimit-Limit`, `X-RateLimit-Remaining`, `X-RateLimit-Reset`, `Retry-After`), `RateLimitExceededError` (`429`), FastAPI dependency wiring (`enforce_rate_limit`, `apply_rate_headers`), and explicit fail-`open` vs. fail-`closed` Redis outage behavior

* [x] **Day 160 — Failure Handling, Circuit Breakers, Request Deadlines & Graceful Degradation:** Built `api/app/resilience.py` with the three-state `CircuitBreaker` (`closed`, `open`, `half_open`, `failure_threshold=5`, `recovery_timeout_sec=20.0`, `half_open_max_calls=2`), `CircuitOpenError` (`503`, `retryable=True`), `RequestDeadline` end-to-end budget propagation, and `call_with_breaker_and_fallback()` returning `DegradedOutcome(degraded=True, reason=..., observability=...)`. Documented `half_open_max_calls` recovery probing, lexical fallback (`alpha=0.0`) vs. abstention criteria, and why shared deadlines prevent stacked per-stage timeouts

## 2. Technical Mastery & Code Benchmarks

### Workload Isolation, Durability & Distributed Coordination

* Separated latency-critical interactive chat paths from heavy ingestion and evaluation fan-out using isolated `asyncio.Semaphore` budgets, `queue_wait_timeout_sec` admission rejection, and lease-based queue contracts (`locked_until`, `attempts`, exponential backoff, and DLQ replay).
* Scoped every distributed boundary by `tenant_id`: `(tenant_id, idempotency_key)` in `DurableJobQueue`, `rag:{env}:t:{tenant_id}:...` in `RedisCoordinator`, `allowed_scopes` + `corpus_epoch` in `RagCacheLayer`, and `(tenant_id, route_group, subject)` in `TenantRateLimiter`.

### Cost Control, Resilience & Visible Degradation

* Protected upstream embedding and LLM budgets through three compounding layers: async single-flight coalescing (`_inflight`) turning 50 concurrent cold misses into 1 upstream call, cost-weighted token-bucket rate limiting (`cost=2.0` uploads, `cost=3.0` evals), and three-state circuit breakers with shared `RequestDeadline` budgets.
* Enforced transparent failure modes over silent errors: explicit `open` vs. `closed` Redis outage policies per route group, `X-RateLimit-*` and `Retry-After` headers for BFF pacing, `event: error` frames for mid-stream SSE failures, and `DegradedOutcome(degraded=True)` observability flags whenever fallbacks execute.

## 3. Implementation Synthesis: Resilient Multi-Tenant AI Backend (Days 155–160)

* **Problem Domain:** Extending the hardened FastAPI foundation from Week 22 with production concurrency control, durable background processing, Redis-backed coordination, tenant-safe caching, cost-aware rate limiting, and graceful failure handling for multi-tenant RAG workloads.

* **System Stack:**

  1. **Isolation, Queue & Coordination Layer (`day-155` to `day-157`):** Built per-class semaphore isolation and admission control (`async_architecture.py`), lease-based at-least-once job queues with idempotency and DLQ (`queue_runtime.py`), and tenant-namespaced Redis coordination with TTL-aware local fallback (`redis_store.py`).
  2. **Caching, Quotas & Resilience Layer (`day-158` to `day-160`):** Added epoch-invalidated multi-tier caching with single-flight coalescing (`cache_layer.py`), FastAPI-enforced token-bucket rate limiting with standard headers (`rate_limiter.py`), and circuit breakers with shared request deadlines and degraded-mode wrappers (`resilience.py`).

## 4. Key Takeaways & Adjustments for Week 24

* **Focus Area:** Phase 04 Continuation — Advancing production readiness, observability, testing, and deployment workflows on top of the hardened and resilient AI backend
* **Objectives:** Address the subtle implementation follow-ups surfaced during Week 23 reviews: add a reaper/sweeper for expired `PROCESSING` leases and fencing tokens in `DurableJobQueue`; move Redis lock release (`release_lock`) and token-bucket updates (`TenantRateLimiter.check`) into atomic Lua scripts; separate `INCR`-based `corpus_epoch` bumps across workers and attach `exc.decision.headers()` inside the `AppError` handler for `429` responses; and add locking to `CircuitBreaker` while excluding `CircuitOpenError` from `record_failure()` and propagating `min(stage_cap, deadline.remaining_sec())` into I/O calls.
* **Next Steps:** Archive `week-23.md` under `progress/weekly-reviews/`, update `progress.md` with the Week 23 review link, and begin Day 161.