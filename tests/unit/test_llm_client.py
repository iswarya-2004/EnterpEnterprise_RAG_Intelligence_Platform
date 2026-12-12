"""OllamaClient against a fake HTTP transport: no model, no network."""

import json

import httpx
import pytest

import rag.generation.llm_client as llm_client
from rag.generation.llm_client import LLMError, OllamaClient

OK = {"message": {"content": '{"a": 1}'}, "prompt_eval_count": 12, "eval_count": 5}


def _client(handler, retries=2) -> OllamaClient:
    c = OllamaClient("test-model", retries=retries)
    c._http = httpx.Client(base_url="http://ollama", transport=httpx.MockTransport(handler))
    return c


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.setattr(llm_client.time, "sleep", lambda s: None)


def test_request_shape_and_usage():
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return httpx.Response(200, json=OK)

    schema = {"type": "object"}
    resp = _client(handler).generate(
        [{"role": "user", "content": "hi"}], max_tokens=50, temperature=0.1, json_schema=schema
    )
    assert (
        resp.text == '{"a": 1}' and resp.usage.input_tokens == 12 and resp.usage.output_tokens == 5
    )
    assert seen["model"] == "test-model" and seen["stream"] is False
    assert seen["options"]["num_predict"] == 50 and seen["options"]["temperature"] == 0.1
    assert seen["format"] == schema


def test_retries_on_503_then_succeeds():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(503) if len(calls) < 3 else httpx.Response(200, json=OK)

    assert _client(handler).generate([{"role": "user", "content": "x"}]).text == '{"a": 1}'
    assert len(calls) == 3


def test_gives_up_after_retries():
    def handler(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(LLMError):
        _client(handler, retries=1).generate([{"role": "user", "content": "x"}])


def test_client_error_is_not_retried():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(404, json={"error": "model not found"})

    with pytest.raises(LLMError):
        _client(handler).generate([{"role": "user", "content": "x"}])
    assert len(calls) == 1


# --- streaming (Ollama) ------------------------------------------------------------------------


def _ndjson(*objs) -> bytes:
    return b"".join(json.dumps(o).encode() + b"\n" for o in objs)


STREAM_OK = _ndjson(
    {"message": {"content": "Contractors "}, "done": False},
    {"message": {"content": "are excluded [1]."}, "done": False},
    {"message": {"content": ""}, "done": True, "prompt_eval_count": 900, "eval_count": 7},
)


def test_ollama_stream_yields_deltas_then_final():
    from rag.generation.llm_client import LLMDelta, LLMResponse

    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return httpx.Response(200, content=STREAM_OK)

    events = list(_client(handler).stream([{"role": "user", "content": "q"}], max_tokens=64))
    assert seen["stream"] is True and seen["options"]["num_predict"] == 64
    assert [e.text for e in events if isinstance(e, LLMDelta)] == [
        "Contractors ",
        "are excluded [1].",
    ]
    final = events[-1]
    assert isinstance(final, LLMResponse)
    assert final.text == "Contractors are excluded [1]." and final.usage.input_tokens == 900
    assert final.ttft_s is not None and final.stop_reason == "end_turn"


def test_ollama_stream_retries_before_first_token():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(503) if len(calls) == 1 else httpx.Response(200, content=STREAM_OK)

    final = llm_client.collect(_client(handler).stream([{"role": "user", "content": "q"}]))
    assert final.text.startswith("Contractors") and len(calls) == 2


def test_ollama_stream_error_line_raises():
    body = _ndjson({"message": {"content": "Hi"}, "done": False}, {"error": "out of memory"})

    def handler(request):
        return httpx.Response(200, content=body)

    with pytest.raises(LLMError, match="out of memory"):
        list(_client(handler).stream([{"role": "user", "content": "q"}]))


def test_ollama_length_stop_reported():
    body = _ndjson({"message": {"content": "x"}, "done": True, "done_reason": "length"})
    final = llm_client.collect(
        _client(lambda r: httpx.Response(200, content=body)).stream(
            [{"role": "user", "content": "q"}]
        )
    )
    assert final.stop_reason == "max_tokens"


def test_ollama_404_is_not_retried():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(404, json={"error": "model not found"})

    with pytest.raises(LLMError, match="404"):
        list(_client(handler).stream([{"role": "user", "content": "q"}]))
    assert len(calls) == 1


# --- Anthropic, with the SDK replaced by a stand-in -------------------------------------------


class _FakeStream:
    def __init__(self, chunks, final):
        self.text_stream = iter(chunks)
        self._final = final

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        return self._final


class _FakeSDK:
    def __init__(self, chunks=("Hello ", "[1]."), stop_reason="end_turn", error=None):
        from types import SimpleNamespace

        self.params = None
        self.error = error
        final = SimpleNamespace(
            usage=SimpleNamespace(input_tokens=1000, output_tokens=12),
            model="claude-opus-5-5",
            stop_reason=stop_reason,
            content=[
                SimpleNamespace(type="thinking"),
                SimpleNamespace(type="text", text='{"a": 1}'),
            ],
        )
        self._stream = _FakeStream(list(chunks), final)
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._open))

    def _open(self, **params):
        self.params = params
        if self.error:
            raise self.error
        return self._stream


def _anthropic(model="claude-opus-5-5", **kw):
    from rag.generation.llm_client import AnthropicClient

    sdk = _FakeSDK(**kw)
    return AnthropicClient(model, client=sdk, effort="low"), sdk


MSGS = [{"role": "system", "content": "rules"}, {"role": "user", "content": "q"}]


def test_anthropic_request_shape():
    client, sdk = _anthropic()
    final = llm_client.collect(client.stream(MSGS, max_tokens=512, temperature=0.3))
    p = sdk.params
    assert p["system"] == "rules" and p["messages"] == [{"role": "user", "content": "q"}]
    assert p["max_tokens"] >= 16000  # thinking counts against it: never a small cap
    assert p["thinking"] == {"type": "adaptive"} and p["output_config"] == {"effort": "low"}
    assert p["fallbacks"] == "default" and p["betas"] == ["server-side-fallback-2026-07-01"]
    assert "temperature" not in p  # rejected by current models
    assert final.text == "Hello [1]." and final.usage.input_tokens == 1000
    assert final.ttft_s is not None


def test_anthropic_haiku_has_no_fallbacks():
    client, sdk = _anthropic("claude-haiku-5-5")
    llm_client.collect(client.stream(MSGS))
    assert "fallbacks" not in sdk.params and "betas" not in sdk.params


def test_anthropic_refusal_stop_reason_passed_through():
    client, _ = _anthropic(chunks=(), stop_reason="refusal")
    assert llm_client.collect(client.stream(MSGS)).stop_reason == "refusal"


def test_anthropic_api_error_becomes_llm_error():
    client, _ = _anthropic(error=RuntimeError("overloaded"))
    with pytest.raises(LLMError, match="overloaded"):
        list(client.stream(MSGS))


def test_anthropic_json_schema_uses_output_config_format():
    client, sdk = _anthropic()
    resp = client.generate(MSGS, json_schema={"type": "object"})
    assert sdk.params["output_config"]["format"] == {
        "type": "json_schema",
        "schema": {"type": "object"},
    }
    assert resp.text == '{"a": 1}'


def test_factory_picks_provider_and_role():
    from rag.config import Settings
    from rag.generation.llm_client import AnthropicClient, OllamaClient, get_llm_client

    s = Settings(database_url="postgresql+psycopg://x@localhost/x")
    assert isinstance(get_llm_client(s, "answer"), OllamaClient)
    assert get_llm_client(s, "rewrite").model == s.rewrite_model
    s2 = s.model_copy(update={"llm_provider": "anthropic"})
    import rag.generation.llm_client as mod

    built = {}

    class Spy(AnthropicClient):
        def __init__(self, model, **kw):
            built.update(model=model, **kw)

    orig, mod.AnthropicClient = mod.AnthropicClient, Spy
    try:
        get_llm_client(s2, "rewrite")
    finally:
        mod.AnthropicClient = orig
    assert built["model"] == "claude-haiku-5-5" and built["timeout_s"] == 30.0
