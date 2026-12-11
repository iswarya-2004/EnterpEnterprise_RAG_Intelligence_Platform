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
