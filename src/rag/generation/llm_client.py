"""Provider-agnostic LLM client (Phase 4.1).

One interface, two providers:

    client.generate(messages, max_tokens=...)  -> LLMResponse(text, usage, ...)
    client.stream(messages, max_tokens=...)    -> LLMDelta(text) ... then one final LLMResponse

- OllamaClient: local models over Ollama's HTTP API (free; slow on CPU).
- AnthropicClient: Claude through the official `anthropic` SDK (hosted).

Messages are {"role": "system" | "user" | "assistant", "content": str}; each client maps them to
its provider's format.

Failure policy:
- Retry only what can succeed later (network errors, 429, 5xx, 529 overloaded), with
  exponential backoff, at most `retries` times. A 4xx such as "model not found" or "bad API key"
  fails the same way every time and is raised at once.
- When streaming, retry only before the first token: after text has reached the user, a retry
  would repeat it. A failure mid-stream raises LLMError; the caller falls back (answer.py).
"""

import json
import logging
import time
from collections.abc import Iterator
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
    ttft_s: float | None = None  # time to first token, when streamed
    # "end_turn" | "max_tokens" | "refusal" (provider safety decline) | provider-specific
    stop_reason: str = "end_turn"


@dataclass
class LLMDelta:
    text: str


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

    def stream(
        self, messages: list[Message], *, max_tokens: int = 512, temperature: float = 0.0
    ) -> Iterator[LLMDelta | LLMResponse]: ...


def collect(events: Iterator[LLMDelta | LLMResponse]) -> LLMResponse:
    """Drain a stream and return its final response."""
    final = None
    for ev in events:
        if isinstance(ev, LLMResponse):
            final = ev
    if final is None:
        raise LLMError("stream ended without a final response")
    return final


# --- Ollama -----------------------------------------------------------------------------------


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
        # The read timeout applies between chunks: for a stream, the first one arrives only after
        # the whole prompt is processed (tens of seconds for a 7B model on CPU).
        self._http = httpx.Client(base_url=base_url, timeout=httpx.Timeout(timeout_s, connect=10.0))

    def _payload(self, messages, max_tokens, temperature, stream, json_schema=None) -> dict:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": stream,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "num_ctx": self.num_ctx,
            },
        }
        if json_schema is not None:
            payload["format"] = json_schema  # constrained decoding: output must match the schema
        return payload

    def _with_retries(self, send):
        """Call send() -> httpx.Response, retrying network errors, 429 and 5xx."""
        for attempt in range(self.retries + 1):
            try:
                resp = send()
                retryable = resp.status_code in self.RETRY_STATUS
                if resp.is_success:
                    return resp
                resp.read()
                error = f"HTTP {resp.status_code}: {resp.text[:200]}"
                resp.close()
            except httpx.TransportError as e:
                retryable, error = True, f"{type(e).__name__}: {e}"
            if not retryable or attempt >= self.retries:
                raise LLMError(f"ollama request failed: {error}")
            wait = 2**attempt
            log.warning("ollama attempt %d failed (%s); retrying in %ds", attempt + 1, error, wait)
            time.sleep(wait)
        raise AssertionError("unreachable")

    def generate(
        self,
        messages: list[Message],
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        json_schema: dict[str, Any] | None = None,
    ) -> LLMResponse:
        payload = self._payload(messages, max_tokens, temperature, False, json_schema)
        start = time.perf_counter()
        resp = self._with_retries(lambda: self._http.post("/api/chat", json=payload))
        data = resp.json()
        return LLMResponse(
            text=data["message"]["content"],
            usage=Usage(data.get("prompt_eval_count", 0), data.get("eval_count", 0)),
            model=self.model,
            latency_s=time.perf_counter() - start,
            stop_reason=_ollama_stop(data),
        )

    def stream(
        self, messages: list[Message], *, max_tokens: int = 512, temperature: float = 0.0
    ) -> Iterator[LLMDelta | LLMResponse]:
        payload = self._payload(messages, max_tokens, temperature, True)
        start = time.perf_counter()
        request = self._http.build_request("POST", "/api/chat", json=payload)
        resp = self._with_retries(lambda: self._http.send(request, stream=True))
        parts: list[str] = []
        ttft = None
        last: dict[str, Any] = {}
        try:
            for line in resp.iter_lines():  # NDJSON: one object per line
                if not line.strip():
                    continue
                data = json.loads(line)
                if "error" in data:
                    raise LLMError(f"ollama stream error: {data['error']}")
                text = data.get("message", {}).get("content", "")
                if text:
                    if ttft is None:
                        ttft = time.perf_counter() - start
                    parts.append(text)
                    yield LLMDelta(text)
                if data.get("done"):
                    last = data
                    break
        except httpx.TransportError as e:
            raise LLMError(f"ollama stream interrupted: {type(e).__name__}: {e}") from e
        finally:
            resp.close()
        if not last:
            raise LLMError("ollama stream ended without a final message")
        yield LLMResponse(
            text="".join(parts),
            usage=Usage(last.get("prompt_eval_count", 0), last.get("eval_count", 0)),
            model=self.model,
            latency_s=time.perf_counter() - start,
            ttft_s=ttft,
            stop_reason=_ollama_stop(last),
        )


def _ollama_stop(data: dict) -> str:
    return "max_tokens" if data.get("done_reason") == "length" else "end_turn"


# --- Anthropic (hosted) -----------------------------------------------------------------------


class AnthropicClient:
    """Claude through the official SDK. Credentials: ANTHROPIC_API_KEY, or a profile from
    `ant auth login` (the SDK finds either). The SDK itself retries 429/5xx/529 and connection
    errors with backoff (`max_retries`), so there is no retry loop here.

    - Thinking is adaptive (current models cannot turn it off); `effort` sets how much. "low"
      suits short grounded answers and keeps time-to-first-token down.
    - Server-side refusal fallbacks are on for the models that support them: if a safety
      classifier declines, the API re-runs the request on a fallback model in the same call.
      A decline that still happens ends with stop_reason "refusal", which the answer step
      turns into a normal refusal.
    - Sampling parameters (temperature) are not sent: current models reject them.
    """

    FALLBACK_BETA = "server-side-fallback-2026-07-01"
    # Families with server-side fallbacks (Haiku has none).
    FALLBACK_MODELS = ("claude-opus-", "claude-sonnet-", "claude-fable-")
    # Thinking tokens count against max_tokens; a small cap would cut answers off mid-thought.
    # Answer length is set by the prompt ("at most 5 sentences"), not by this cap.
    MIN_MAX_TOKENS = 16000

    def __init__(
        self,
        model: str,
        *,
        timeout_s: float = 30.0,
        retries: int = 2,
        effort: str = "low",
        client: Any = None,  # injected in tests; built lazily otherwise
    ):
        self.model = model
        self.effort = effort
        if client is None:
            import anthropic  # heavy import (~3500 modules): only when this provider is used

            client = anthropic.Anthropic(timeout=timeout_s, max_retries=retries)
            self._api_error: type[BaseException] = anthropic.APIError
        else:
            self._api_error = Exception
        self._client = client

    def _params(self, messages: list[Message], max_tokens: int, json_schema=None) -> dict:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max(max_tokens, self.MIN_MAX_TOKENS),
            "messages": [m for m in messages if m["role"] != "system"],
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": self.effort},
        }
        if system:
            params["system"] = system
        if json_schema is not None:
            params["output_config"]["format"] = {"type": "json_schema", "schema": json_schema}
        if self.model.startswith(self.FALLBACK_MODELS):
            params["betas"] = [self.FALLBACK_BETA]
            params["fallbacks"] = "default"
        return params

    def stream(
        self, messages: list[Message], *, max_tokens: int = 512, temperature: float = 0.0
    ) -> Iterator[LLMDelta | LLMResponse]:
        params = self._params(messages, max_tokens)
        start = time.perf_counter()
        ttft = None
        parts: list[str] = []
        try:
            with self._client.beta.messages.stream(**params) as s:
                for text in s.text_stream:
                    if ttft is None:
                        ttft = time.perf_counter() - start
                    parts.append(text)
                    yield LLMDelta(text)
                final = s.get_final_message()
        except self._api_error as e:
            raise LLMError(f"anthropic request failed: {type(e).__name__}: {e}") from e
        yield LLMResponse(
            text="".join(parts),
            usage=Usage(final.usage.input_tokens, final.usage.output_tokens),
            model=final.model,  # the fallback model's name if a fallback answered
            latency_s=time.perf_counter() - start,
            ttft_s=ttft,
            stop_reason=final.stop_reason or "end_turn",
        )

    def generate(
        self,
        messages: list[Message],
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        json_schema: dict[str, Any] | None = None,
    ) -> LLMResponse:
        if json_schema is None:
            return collect(self.stream(messages, max_tokens=max_tokens))
        params = self._params(messages, max_tokens, json_schema)
        start = time.perf_counter()
        try:
            with self._client.beta.messages.stream(**params) as s:
                final = s.get_final_message()
        except self._api_error as e:
            raise LLMError(f"anthropic request failed: {type(e).__name__}: {e}") from e
        text = "".join(b.text for b in final.content if b.type == "text")
        return LLMResponse(
            text=text,
            usage=Usage(final.usage.input_tokens, final.usage.output_tokens),
            model=final.model,
            latency_s=time.perf_counter() - start,
            stop_reason=final.stop_reason or "end_turn",
        )


# --- Factory ----------------------------------------------------------------------------------


def get_llm_client(settings, role: str = "answer") -> LLMClient:
    """The configured client for a role: "answer" (the main model) or "rewrite" (small, cheap:
    query rewriting and history summaries)."""
    if settings.llm_provider == "anthropic":
        model = settings.anthropic_model if role == "answer" else settings.anthropic_rewrite_model
        return AnthropicClient(
            model,
            timeout_s=settings.anthropic_timeout_s,
            retries=settings.llm_retries,
            effort=settings.anthropic_effort,
        )
    model = settings.llm_model if role == "answer" else settings.rewrite_model
    return OllamaClient(
        model,
        base_url=settings.ollama_base_url,
        timeout_s=settings.llm_timeout_s,
        retries=settings.llm_retries,
        num_ctx=settings.ollama_num_ctx,
    )
