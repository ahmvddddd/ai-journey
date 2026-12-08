from collections.abc import Iterator
from dataclasses import dataclass, field
import json
import time
from typing import Any
from urllib import error, request

from day_113_api_calls import ChatMessage, LLMAPIClient, LLMAPIError, LLMConfig


@dataclass
class StreamChunk:
    delta_text: str
    index: int
    finish_reason: str | None = None
    elapsed_ms: float = 0.0


@dataclass
class StreamSummary:
    text: str
    model: str
    chunk_count: int
    ttft_ms: float | None
    total_latency_ms: float
    finish_reason: str | None = None
    mode: str = "live"
    errors: list[str] = field(default_factory=list)


def parse_sse_data_line(line: str) -> tuple[bool, dict[str, Any] | None]:
    """
    Parses a single SSE line.
    Returns (is_done, payload_dict_or_none).
    Ignores non-data lines and empty lines.
    """
    stripped = line.strip()
    if not stripped or not stripped.startswith("data:"):
        return False, None

    data_str = stripped[len("data:") :].strip()
    if data_str == "[DONE]":
        return True, None

    try:
        parsed = json.loads(data_str)
    except json.JSONDecodeError as exc:
        raise LLMAPIError(f"Malformed JSON in SSE stream chunk: {exc}") from exc

    if not isinstance(parsed, dict):
        raise LLMAPIError(f"Expected JSON object in SSE chunk, got {type(parsed).__name__}.")

    return False, parsed


class StreamingLLMClient:
    """Streams completion chunks incrementally from an OpenAI-compatible SSE endpoint or dry-run."""

    def __init__(self, client: LLMAPIClient):
        self.client = client

    def stream_chat(
        self,
        messages: list[ChatMessage],
        model: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        timeout_sec: float | None = None,
    ) -> Iterator[StreamChunk]:
        if not messages:
            raise ValueError("messages must contain at least one ChatMessage.")

        cfg = self.client.config
        target_model = model or cfg.model
        target_temp = cfg.temperature if temperature is None else temperature
        target_max_tokens = (
            cfg.max_output_tokens if max_output_tokens is None else max_output_tokens
        )
        target_timeout = cfg.timeout_sec if timeout_sec is None else timeout_sec

        t0 = time.perf_counter()

        if not cfg.api_key:
            if not self.client.allow_dry_run:
                raise LLMAPIError("Missing API key and dry-run fallback is disabled.")
            yield from self._dry_run_stream(
                messages=messages,
                max_output_tokens=target_max_tokens,
                t0=t0,
            )
            return

        payload = {
            "model": target_model,
            "messages": [m.to_dict() for m in messages],
            "temperature": target_temp,
            "max_tokens": target_max_tokens,
            "stream": True,
        }
        url = f"{cfg.base_url}/chat/completions"
        req = request.Request(
            url=url,
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {cfg.api_key}",
                "Accept": "text/event-stream",
            },
        )

        chunk_idx = 0
        try:
            with request.urlopen(req, timeout=target_timeout) as resp:
                while True:
                    raw_line = resp.readline()
                    if not raw_line:
                        break
                    line = raw_line.decode("utf-8", errors="replace")
                    is_done, data = parse_sse_data_line(line)
                    if is_done:
                        break
                    if data is None:
                        continue

                    choices = data.get("choices") or []
                    if not choices:
                        continue
                    choice0 = choices[0]
                    delta = choice0.get("delta") or {}
                    piece = delta.get("content") or ""
                    finish_reason = choice0.get("finish_reason")

                    if piece or finish_reason is not None:
                        elapsed_ms = (time.perf_counter() - t0) * 1000.0
                        yield StreamChunk(
                            delta_text=str(piece),
                            index=chunk_idx,
                            finish_reason=finish_reason,
                            elapsed_ms=elapsed_ms,
                        )
                        chunk_idx += 1

                    if finish_reason is not None:
                        break
        except error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
            raise LLMAPIError(
                f"HTTP {exc.code} during stream from {url}: {err_body[:300]}",
                status_code=exc.code,
            ) from exc
        except error.URLError as exc:
            raise LLMAPIError(f"Network error during stream from {url}: {exc.reason}") from exc
        except TimeoutError as exc:
            raise LLMAPIError(f"Stream timed out after {target_timeout}s from {url}") from exc

    @staticmethod
    def _dry_run_stream(
        messages: list[ChatMessage],
        max_output_tokens: int,
        t0: float,
    ) -> Iterator[StreamChunk]:
        last_user = next((m.content for m in reversed(messages) if m.role == "user"), "")
        sample_words = [
            "Streaming",
            "delivers",
            "tokens",
            "incrementally",
            "so",
            "clients",
            "see",
            "early",
            "progress",
            "for",
            f"query({len(last_user)} chars).",
        ]
        limit = min(len(sample_words), max(1, max_output_tokens))
        for idx, word in enumerate(sample_words[:limit]):
            is_last = idx == limit - 1
            token_piece = word if idx == 0 else f" {word}"
            yield StreamChunk(
                delta_text=token_piece,
                index=idx,
                finish_reason="stop" if is_last else None,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

    def collect_stream(
        self,
        messages: list[ChatMessage],
        model: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        timeout_sec: float | None = None,
    ) -> StreamSummary:
        """Consumes a stream into a complete StreamSummary with TTFT and total latency."""
        t0 = time.perf_counter()
        parts: list[str] = []
        ttft_ms: float | None = None
        last_finish: str | None = None
        chunk_count = 0
        errors: list[str] = []

        try:
            for chunk in self.stream_chat(
                messages=messages,
                model=model,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                timeout_sec=timeout_sec,
            ):
                if chunk.delta_text:
                    if ttft_ms is None:
                        ttft_ms = chunk.elapsed_ms
                    parts.append(chunk.delta_text)
                if chunk.finish_reason is not None:
                    last_finish = chunk.finish_reason
                chunk_count += 1
        except LLMAPIError as exc:
            errors.append(str(exc))

        total_ms = (time.perf_counter() - t0) * 1000.0
        return StreamSummary(
            text="".join(parts),
            model=model or self.client.config.model,
            chunk_count=chunk_count,
            ttft_ms=ttft_ms,
            total_latency_ms=total_ms,
            finish_reason=last_finish,
            mode="dry_run" if not self.client.config.api_key else "live",
            errors=errors,
        )


if __name__ == "__main__":
    cfg = LLMConfig.from_env()
    base_client = LLMAPIClient(cfg, allow_dry_run=True)
    streamer = StreamingLLMClient(base_client)

    msgs = [
        ChatMessage(role="system", content="You are a concise engineering assistant."),
        ChatMessage(role="user", content="Explain why TTFT matters in interactive chat endpoints."),
    ]

    print("--- Day 116: Streaming LLM Responses ---")
    print("Streamed output: ", end="")
    for ch in streamer.stream_chat(msgs, max_output_tokens=40):
        print(ch.delta_text, end="", flush=True)
    print()

    summary = streamer.collect_stream(msgs, max_output_tokens=40)
    print(
        f"Summary -> mode={summary.mode} | chunks={summary.chunk_count} | "
        f"ttft={summary.ttft_ms:.2f} ms | total={summary.total_latency_ms:.2f} ms | "
        f"finish_reason={summary.finish_reason}"
    )