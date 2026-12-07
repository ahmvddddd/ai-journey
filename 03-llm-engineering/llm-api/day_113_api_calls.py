from dataclasses import dataclass, field
import json
import os
import time
from typing import Any
from urllib import error, request


DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-4o-mini"


@dataclass
class LLMConfig:
    api_key: str | None
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    timeout_sec: float = 30.0
    max_output_tokens: int = 256
    temperature: float = 0.2

    @classmethod
    def from_env(cls) -> "LLMConfig":
        api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
        base_url = os.getenv("LLM_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
        model = os.getenv("LLM_MODEL", DEFAULT_MODEL)
        timeout_sec = float(os.getenv("LLM_TIMEOUT_SEC", "30.0"))
        max_output_tokens = int(os.getenv("LLM_MAX_OUTPUT_TOKENS", "256"))
        temperature = float(os.getenv("LLM_TEMPERATURE", "0.2"))
        return cls(
            api_key=api_key.strip() if api_key else None,
            base_url=base_url,
            model=model,
            timeout_sec=timeout_sec,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
        )


@dataclass
class ChatMessage:
    role: str  # "system" | "user" | "assistant"
    content: str

    def to_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass
class LLMResponse:
    text: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    mode: str = "live"  # "live" | "dry_run"
    raw: dict[str, Any] = field(default_factory=dict)


class LLMAPIError(RuntimeError):
    """Raised when an LLM API request fails or returns an invalid payload."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class LLMAPIClient:
    """Zero-dependency HTTP client for chat completion APIs with dry-run fallback."""

    def __init__(self, config: LLMConfig, allow_dry_run: bool = True):
        self.config = config
        self.allow_dry_run = allow_dry_run

    def chat(
        self,
        messages: list[ChatMessage],
        model: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        timeout_sec: float | None = None,
    ) -> LLMResponse:
        if not messages:
            raise ValueError("messages must contain at least one ChatMessage.")

        target_model = model or self.config.model
        target_temp = self.config.temperature if temperature is None else temperature
        target_max_tokens = (
            self.config.max_output_tokens if max_output_tokens is None else max_output_tokens
        )
        target_timeout = self.config.timeout_sec if timeout_sec is None else timeout_sec

        t0 = time.perf_counter()

        if not self.config.api_key:
            if not self.allow_dry_run:
                raise LLMAPIError("Missing LLM_API_KEY / OPENAI_API_KEY and dry-run is disabled.")
            return self._dry_run_chat(
                messages=messages,
                model=target_model,
                max_output_tokens=target_max_tokens,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        payload = {
            "model": target_model,
            "messages": [m.to_dict() for m in messages],
            "temperature": target_temp,
            "max_tokens": target_max_tokens,
        }
        body_bytes = json.dumps(payload).encode("utf-8")
        url = f"{self.config.base_url}/chat/completions"

        req = request.Request(
            url=url,
            data=body_bytes,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.config.api_key}",
            },
        )

        try:
            with request.urlopen(req, timeout=target_timeout) as resp:
                raw_text = resp.read().decode("utf-8")
        except error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
            raise LLMAPIError(
                f"HTTP {exc.code} from {url}: {err_body[:300]}",
                status_code=exc.code,
            ) from exc
        except error.URLError as exc:
            raise LLMAPIError(f"Network error calling {url}: {exc.reason}") from exc
        except TimeoutError as exc:
            raise LLMAPIError(f"Request timed out after {target_timeout}s calling {url}") from exc

        latency_ms = (time.perf_counter() - t0) * 1000.0

        try:
            parsed = json.loads(raw_text)
            choice = parsed["choices"][0]
            content = choice["message"]["content"] or ""
            usage = parsed.get("usage") or {}
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise LLMAPIError(f"Malformed response JSON from {url}: {exc}") from exc

        prompt_tokens = int(usage.get("prompt_tokens", 0))
        completion_tokens = int(usage.get("completion_tokens", 0))
        total_tokens = int(usage.get("total_tokens", prompt_tokens + completion_tokens))

        return LLMResponse(
            text=content,
            model=str(parsed.get("model", target_model)),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_ms=latency_ms,
            mode="live",
            raw=parsed,
        )

    @staticmethod
    def _dry_run_chat(
        messages: list[ChatMessage],
        model: str,
        max_output_tokens: int,
        elapsed_ms: float,
    ) -> LLMResponse:
        last_user = next((m.content for m in reversed(messages) if m.role == "user"), "")
        prompt_est = sum(max(1, len(m.content) // 4) for m in messages)
        reply = f"[DRY-RUN:{model}] Received prompt ({len(last_user)} chars): {last_user[:120]}"
        completion_est = min(max_output_tokens, max(1, len(reply) // 4))
        return LLMResponse(
            text=reply,
            model=model,
            prompt_tokens=prompt_est,
            completion_tokens=completion_est,
            total_tokens=prompt_est + completion_est,
            latency_ms=elapsed_ms,
            mode="dry_run",
        )


if __name__ == "__main__":
    cfg = LLMConfig.from_env()
    client = LLMAPIClient(cfg, allow_dry_run=True)

    msgs = [
        ChatMessage(role="system", content="You are a concise backend engineering assistant."),
        ChatMessage(role="user", content="Summarize why explicit timeouts matter in HTTP API clients."),
    ]

    result = client.chat(msgs, max_output_tokens=120)
    print("--- Day 113: LLM API Calls ---")
    print(f"Mode:       {result.mode} | Model: {result.model}")
    print(f"Latency:    {result.latency_ms:.2f} ms")
    print(f"Tokens:     prompt={result.prompt_tokens}, completion={result.completion_tokens}, total={result.total_tokens}")
    print(f"Response:   {result.text}")