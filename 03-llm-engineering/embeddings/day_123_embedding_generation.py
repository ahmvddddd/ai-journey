from dataclasses import dataclass, field
import json
import time
from typing import Any
from urllib import error, request
import importlib.util
from pathlib import Path
import sys
from types import ModuleType


def load_module_from_path(module_name: str, file_path: Path) -> ModuleType:
    resolved_path = file_path.resolve()
    spec = importlib.util.spec_from_file_location(module_name, resolved_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module '{module_name}' from {resolved_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


HERE = Path(__file__).resolve().parent
EMBEDDINGS_DIR = (HERE / "../../03-llm-engineering/embeddings").resolve()

day_113_api_calls = load_module_from_path(
    "day_113_api_calls",
    EMBEDDINGS_DIR / "day_113_api_calls.py",
)
day_118_retries = load_module_from_path(
    "day_118_retries",
    EMBEDDINGS_DIR / "day_118_retries.py",
)

LLMAPIError = day_113_api_calls.LLMAPIError
LLMConfig = day_113_api_calls.LLMConfig
RetryPolicy = day_118_retries.RetryPolicy
call_with_retry = day_118_retries.call_with_retry
from day_120_what_embeddings_represent import ConceptSpaceEncoder, l2_norm, normalize_l2


DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"


@dataclass
class EmbeddingBatchResult:
    vectors: list[list[float]]
    model: str
    dimensions: int
    normalized: bool
    prompt_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    batch_count: int = 1
    mode: str = "live"  # "live" | "dry_run"
    raw_batches: list[dict[str, Any]] = field(default_factory=list)


class EmbeddingGenerator:
    """Batch-capable embedding client with optional unit normalization and dry-run fallback."""

    def __init__(
        self,
        config: LLMConfig,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        batch_size: int = 32,
        normalize: bool = True,
        allow_dry_run: bool = True,
        fallback_dim: int = 24,
    ):
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1.")
        if fallback_dim < 5:
            raise ValueError("fallback_dim must be >= 5.")

        self.config = config
        self.embedding_model = embedding_model
        self.batch_size = batch_size
        self.normalize = normalize
        self.allow_dry_run = allow_dry_run
        self._fallback_encoder = ConceptSpaceEncoder(dim=fallback_dim, residual_scale=0.15)

    @staticmethod
    def _validate_texts(texts: list[str]) -> list[str]:
        if not texts:
            raise ValueError("texts must contain at least one string.")
        cleaned: list[str] = []
        for idx, item in enumerate(texts):
            if not isinstance(item, str) or not item.strip():
                raise ValueError(f"Text at index {idx} must be a non-empty string.")
            cleaned.append(" ".join(item.strip().split()))
        return cleaned

    def _post_single_batch(self, batch_texts: list[str], timeout_sec: float) -> tuple[list[list[float]], dict[str, int], dict[str, Any]]:
        assert self.config.api_key is not None
        url = f"{self.config.base_url}/embeddings"
        payload = {
            "model": self.embedding_model,
            "input": batch_texts,
        }
        req = request.Request(
            url=url,
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.config.api_key}",
            },
        )

        try:
            with request.urlopen(req, timeout=timeout_sec) as resp:
                raw_body = resp.read().decode("utf-8")
        except error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
            raise LLMAPIError(
                f"HTTP {exc.code} from {url}: {err_body[:300]}",
                status_code=exc.code,
            ) from exc
        except error.URLError as exc:
            raise LLMAPIError(f"Network error calling {url}: {exc.reason}") from exc
        except TimeoutError as exc:
            raise LLMAPIError(f"Embedding request timed out after {timeout_sec}s calling {url}") from exc

        try:
            parsed = json.loads(raw_body)
            rows = parsed["data"]
            if not isinstance(rows, list) or len(rows) != len(batch_texts):
                raise LLMAPIError(
                    f"Expected {len(batch_texts)} embedding items, got {len(rows) if isinstance(rows, list) else 'non-list'}."
                )
            # Sort by index if provided so order strictly matches input batch_texts
            rows_sorted = sorted(
                rows,
                key=lambda r: int(r["index"]) if isinstance(r, dict) and "index" in r else 0,
            )
            vectors: list[list[float]] = []
            for row in rows_sorted:
                emb = row["embedding"]
                if not isinstance(emb, list) or not emb:
                    raise LLMAPIError("Embedding entry missing non-empty list.")
                vec = [float(x) for x in emb]
                if self.normalize:
                    vec = normalize_l2(vec)
                vectors.append(vec)

            usage = parsed.get("usage") or {}
            token_counts = {
                "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                "total_tokens": int(usage.get("total_tokens", 0)),
            }
            return vectors, token_counts, parsed
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise LLMAPIError(f"Malformed embedding response JSON from {url}: {exc}") from exc

    def _dry_run_batch(self, batch_texts: list[str]) -> tuple[list[list[float]], dict[str, int]]:
        vectors = [
            self._fallback_encoder.encode(txt, unit_norm=self.normalize)
            for txt in batch_texts
        ]
        est_tokens = sum(max(1, len(txt) // 4) for txt in batch_texts)
        return vectors, {"prompt_tokens": est_tokens, "total_tokens": est_tokens}

    def embed_texts(
        self,
        texts: list[str],
        retry_policy: RetryPolicy | None = None,
        timeout_sec: float | None = None,
    ) -> EmbeddingBatchResult:
        """Generates embeddings for texts in bounded batches, returning ordered vectors and metadata."""
        cleaned = self._validate_texts(texts)
        target_timeout = self.config.timeout_sec if timeout_sec is None else timeout_sec
        policy = retry_policy if retry_policy is not None else RetryPolicy(max_retries=2, base_delay_sec=0.25)

        t0 = time.perf_counter()
        all_vectors: list[list[float]] = []
        raw_batches: list[dict[str, Any]] = []
        total_prompt_tokens = 0
        total_tokens = 0
        batch_count = 0
        mode = "live" if self.config.api_key else "dry_run"

        if not self.config.api_key and not self.allow_dry_run:
            raise LLMAPIError("Missing LLM_API_KEY / OPENAI_API_KEY and allow_dry_run is False.")

        for start in range(0, len(cleaned), self.batch_size):
            batch = cleaned[start : start + self.batch_size]
            batch_count += 1

            if mode == "dry_run":
                vecs, counts = self._dry_run_batch(batch)
            else:
                res = call_with_retry(
                    operation=lambda b=batch: self._post_single_batch(b, timeout_sec=target_timeout),
                    policy=policy,
                )
                vecs, counts, raw_payload = res.value  # type: ignore[misc]
                raw_batches.append(raw_payload)

            all_vectors.extend(vecs)
            total_prompt_tokens += counts["prompt_tokens"]
            total_tokens += counts["total_tokens"]

        latency_ms = (time.perf_counter() - t0) * 1000.0
        dims = len(all_vectors[0]) if all_vectors else 0

        return EmbeddingBatchResult(
            vectors=all_vectors,
            model=self.embedding_model,
            dimensions=dims,
            normalized=self.normalize,
            prompt_tokens=total_prompt_tokens,
            total_tokens=total_tokens if total_tokens > 0 else total_prompt_tokens,
            latency_ms=latency_ms,
            batch_count=batch_count,
            mode=mode,
            raw_batches=raw_batches,
        )

    def embed_query(self, query: str) -> list[float]:
        """Convenience helper to embed a single query string and return its vector."""
        result = self.embed_texts([query])
        return result.vectors[0]


if __name__ == "__main__":
    cfg = LLMConfig.from_env()
    gen = EmbeddingGenerator(
        config=cfg,
        embedding_model=DEFAULT_EMBEDDING_MODEL,
        batch_size=2,
        normalize=True,
        allow_dry_run=True,
        fallback_dim=24,
    )

    sample_docs = [
        "65W GaN USB-C fast power charger",
        "Wireless Bluetooth headphones with noise isolation",
        "5kg jasmine rice and kitchen spices",
        "Lightweight running sneakers for road training",
    ]

    batch_res = gen.embed_texts(sample_docs)
    query_vec = gen.embed_query("USB-C laptop charger")

    print("--- Day 123: Embedding Generation ---")
    print(
        f"Mode: {batch_res.mode} | Model: {batch_res.model} | "
        f"Dims: {batch_res.dimensions} | Batches: {batch_res.batch_count}"
    )
    print(f"Tokens: {batch_res.total_tokens} | Latency: {batch_res.latency_ms:.2f} ms")
    print(
        f"Vectors count: {len(batch_res.vectors)} | "
        f"Sample L2 norm: {l2_norm(batch_res.vectors[0]):.4f} | "
        f"Query vec len: {len(query_vec)}"
    )