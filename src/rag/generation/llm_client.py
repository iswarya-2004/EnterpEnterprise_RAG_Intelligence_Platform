"""Provider-agnostic LLM client.

Phase 2 needs only non-streaming generation with structured (JSON) output, for drafting
golden-set candidates. Phase 4.1 adds streaming, a hosted provider and the fallback path; the
interface stays: generate(messages, ...) -> LLMResponse(text, usage).
"""

import logging
import time
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

log = logging.getLogger(__name__)

Message = dict[str, str]  # {"role": "system" | "user" | "assistant", "content": "..."}


@dataclass
class Usage:
    input_tokens: int
    output_tokens: int


@dataclass
class LLMResponse:
    text: str
    usage: Usage
    model: str
    latency_s: float


class LLMError(RuntimeError):
    pass


class LLMClient(Protocol):
    model: str

    def generate(
        self,
        messages: list[Message],
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        json_schema: dict[str, Any] | None = None,
    ) -> LLMResponse: ...


class OllamaClient:
    """Local models through Ollama's HTTP API (http://127.0.0.1:11434)."""

    RETRY_STATUS = {429, 500, 502, 503, 504}

    def __init__(
        self,
        model: str,
        base_url: str = "http://127.0.0.1:11434",
        timeout_s: float = 300.0,
        retries: int = 2,
        num_ctx: int = 4096,
    ):
        self.model = model
        self.retries = retries
        self.num_ctx = num_ctx
        self._http = httpx.Client(base_url=base_url, timeout=timeout_s)

    def generate(
        self,
        messages: list[Message],
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        json_schema: dict[str, Any] | None = None,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "num_ctx": self.num_ctx,
            },
        }
        if json_schema is not None:
            payload["format"] = json_schema  # constrained decoding: output must match the schema

        start = time.perf_counter()
        for attempt in range(self.retries + 1):
            # Retry only what can succeed later: network errors, 429 and 5xx. A 4xx such as
            # 404 "model not found" fails the same way every time.
            try:
                resp = self._http.post("/api/chat", json=payload)
                retryable = resp.status_code in self.RETRY_STATUS
                error = None if resp.is_success else f"HTTP {resp.status_code}: {resp.text[:200]}"
            except httpx.TransportError as e:
                retryable, error = True, f"{type(e).__name__}: {e}"
            if error is None:
                break
            if not retryable or attempt >= self.retries:
                raise LLMError(f"ollama request failed: {error}")
            wait = 2**attempt
            log.warning("ollama attempt %d failed (%s); retrying in %ds", attempt + 1, error, wait)
            time.sleep(wait)
        data = resp.json()
        return LLMResponse(
            text=data["message"]["content"],
            usage=Usage(data.get("prompt_eval_count", 0), data.get("eval_count", 0)),
            model=self.model,
            latency_s=time.perf_counter() - start,
        )
