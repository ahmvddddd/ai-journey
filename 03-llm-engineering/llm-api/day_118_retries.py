from collections.abc import Callable
from dataclasses import dataclass, field
import random
import time
from typing import TypeVar

from day_113_api_calls import ChatMessage, LLMAPIClient, LLMAPIError, LLMConfig, LLMResponse
from day_115_structured_output import (
    ProductClassificationResult,
    StructuredOutputError,
    classify_product_structured,
)


T = TypeVar("T")

RETRYABLE_HTTP_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})


@dataclass(frozen=True)
class RetryPolicy:
    max_retries: int = 3
    base_delay_sec: float = 0.5
    max_delay_sec: float = 8.0
    jitter_ratio: float = 0.25
    max_total_elapsed_sec: float = 45.0

    def __post_init__(self) -> None:
        if self.max_retries < 0:
            raise ValueError("max_retries must be >= 0.")
        if self.base_delay_sec < 0.0 or self.max_delay_sec < 0.0:
            raise ValueError("Delays must be non-negative.")
        if not (0.0 <= self.jitter_ratio <= 1.0):
            raise ValueError("jitter_ratio must be in [0.0, 1.0].")
        if self.max_total_elapsed_sec <= 0.0:
            raise ValueError("max_total_elapsed_sec must be > 0.")


@dataclass
class AttemptRecord:
    attempt: int
    ok: bool
    retryable: bool
    delay_before_next_sec: float = 0.0
    error_type: str | None = None
    error_message: str | None = None


@dataclass
class ResilientCallResult:
    value: object
    attempts_used: int
    total_elapsed_ms: float
    history: list[AttemptRecord] = field(default_factory=list)


def is_retryable_exception(exc: BaseException) -> bool:
    """Determines whether an exception represents a transient failure worth retrying."""
    if isinstance(exc, TimeoutError):
        return True
    if isinstance(exc, LLMAPIError):
        if exc.status_code is not None:
            return exc.status_code in RETRYABLE_HTTP_CODES
        lowered = str(exc).lower()
        return any(token in lowered for token in ("timed out", "network error", "connection", "temporarily"))
    return False


def compute_backoff_delay(
    attempt_idx: int,
    policy: RetryPolicy,
    rng: random.Random | None = None,
) -> float:
    """Computes exponential backoff with bounded jitter for 0-based retry index attempt_idx."""
    generator = rng if rng is not None else random
    raw_delay = min(policy.max_delay_sec, policy.base_delay_sec * (2**attempt_idx))
    jitter = raw_delay * policy.jitter_ratio * generator.uniform(-1.0, 1.0)
    return max(0.0, raw_delay + jitter)


def call_with_retry(
    operation: Callable[[], T],
    policy: RetryPolicy = RetryPolicy(),
    retry_classifier: Callable[[BaseException], bool] = is_retryable_exception,
    sleep_fn: Callable[[float], None] = time.sleep,
    rng: random.Random | None = None,
) -> ResilientCallResult:
    """Executes operation with exponential backoff + jitter within attempt and elapsed budgets."""
    start = time.perf_counter()
    history: list[AttemptRecord] = []
    max_attempts = policy.max_retries + 1

    for attempt_num in range(1, max_attempts + 1):
        try:
            result = operation()
            history.append(AttemptRecord(attempt=attempt_num, ok=True, retryable=False))
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return ResilientCallResult(
                value=result,
                attempts_used=attempt_num,
                total_elapsed_ms=elapsed_ms,
                history=history,
            )
        except Exception as exc:
            retryable = retry_classifier(exc)
            retries_completed = attempt_num - 1
            has_retries_left = retries_completed < policy.max_retries
            elapsed_sec = time.perf_counter() - start
            remaining_budget_sec = policy.max_total_elapsed_sec - elapsed_sec

            if not retryable or not has_retries_left or remaining_budget_sec <= 0.0:
                history.append(
                    AttemptRecord(
                        attempt=attempt_num,
                        ok=False,
                        retryable=retryable,
                        delay_before_next_sec=0.0,
                        error_type=type(exc).__name__,
                        error_message=str(exc),
                    )
                )
                raise

            delay = compute_backoff_delay(retries_completed, policy=policy, rng=rng)
            if delay > remaining_budget_sec:
                delay = max(0.0, remaining_budget_sec)

            history.append(
                AttemptRecord(
                    attempt=attempt_num,
                    ok=False,
                    retryable=True,
                    delay_before_next_sec=round(delay, 4),
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                )
            )
            if delay > 0.0:
                sleep_fn(delay)

    raise RuntimeError("Unreachable retry loop termination.")


def chat_with_retry(
    client: LLMAPIClient,
    messages: list[ChatMessage],
    policy: RetryPolicy = RetryPolicy(),
    **chat_kwargs: object,
) -> tuple[LLMResponse, ResilientCallResult]:
    res = call_with_retry(
        operation=lambda: client.chat(messages=messages, **chat_kwargs),  # type: ignore[arg-type]
        policy=policy,
    )
    return res.value, res  # type: ignore[return-value]


def classify_structured_with_retry(
    client: LLMAPIClient,
    user_text: str,
    policy: RetryPolicy = RetryPolicy(max_retries=2),
    retry_schema_errors: bool = True,
) -> tuple[ProductClassificationResult, ResilientCallResult]:
    """Retries transient API errors and optionally schema validation errors."""
    def classifier(exc: BaseException) -> bool:
        if is_retryable_exception(exc):
            return True
        if retry_schema_errors and isinstance(exc, StructuredOutputError):
            return True
        return False

    res = call_with_retry(
        operation=lambda: classify_product_structured(client=client, user_text=user_text),
        policy=policy,
        retry_classifier=classifier,
    )
    parsed_obj, _ = res.value  # type: ignore[misc]
    return parsed_obj, res


if __name__ == "__main__":
    cfg = LLMConfig.from_env()
    client = LLMAPIClient(cfg, allow_dry_run=True)
    policy = RetryPolicy(max_retries=3, base_delay_sec=0.05, max_delay_sec=0.5, jitter_ratio=0.2)

    # Simulate two transient 429 rate-limit errors followed by a valid call
    simulated_failures = [
        LLMAPIError("Rate limit exceeded", status_code=429),
        LLMAPIError("Upstream gateway timeout", status_code=503),
    ]

    def flaky_operation() -> LLMResponse:
        if simulated_failures:
            raise simulated_failures.pop(0)
        return client.chat([
            ChatMessage(role="system", content="Be concise."),
            ChatMessage(role="user", content="Confirm retry recovery."),
        ])

    res = call_with_retry(flaky_operation, policy=policy, rng=random.Random(42))
    print("--- Day 118: Error Handling & Retries ---")
    print(f"Attempts used: {res.attempts_used} | Total elapsed: {res.total_elapsed_ms:.2f} ms")
    for rec in res.history:
        print(
            f"  Attempt {rec.attempt}: ok={rec.ok}, retryable={rec.retryable}, "
            f"backoff={rec.delay_before_next_sec}s, err={rec.error_type}"
        )
    print(f"Final response: {res.value.text}")  # type: ignore[attr-defined]