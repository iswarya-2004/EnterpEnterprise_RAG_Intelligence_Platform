"""Test doubles. Deterministic and free: no model download, no randomness between runs."""

import dataclasses
import hashlib
import re

import numpy as np


class FakeEmbedder:
    """Bag-of-words hashing into 384 dimensions: texts sharing words get similar vectors,
    which is enough to test storage and search plumbing (not retrieval quality)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", dim: int = 384):
        self.model_name = model_name
        self.dim = dim
        self.query_prefix = ""

    def _vector(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            h = int.from_bytes(hashlib.md5(word.encode()).digest()[:4], "little")
            v[h % self.dim] += 1.0
        norm = np.linalg.norm(v)
        return v / norm if norm else np.full(self.dim, 1 / np.sqrt(self.dim), dtype=np.float32)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vector(t) for t in texts]) if texts else np.zeros((0, self.dim))

    def embed_query(self, text: str) -> np.ndarray:
        return self._vector(text)


class FakeLLM:
    """Scripted LLM: returns `replies` in order (the last one repeats) and records every
    request. A reply that is an Exception instance is raised instead (before any token), or
    after the first token if `fail_mid_stream` is set."""

    def __init__(self, *replies, model: str = "fake-llm", fail_mid_stream: bool = False):
        self.replies = list(replies) or ["ok"]
        self.model = model
        self.fail_mid_stream = fail_mid_stream
        self.calls: list[list[dict]] = []

    def _next(self):
        reply = self.replies[0] if len(self.replies) == 1 else self.replies.pop(0)
        return reply

    def generate(self, messages, *, max_tokens=512, temperature=0.0, json_schema=None):
        from rag.generation.llm_client import collect

        return collect(self.stream(messages, max_tokens=max_tokens))

    def stream(self, messages, *, max_tokens=512, temperature=0.0):
        from rag.generation.llm_client import LLMDelta, LLMError, LLMResponse, Usage

        self.calls.append(messages)
        reply = self._next()
        if isinstance(reply, Exception) and not self.fail_mid_stream:
            raise reply
        words = str(reply).split(" ") if not isinstance(reply, Exception) else ["partial"]
        for i, w in enumerate(words):
            yield LLMDelta(w if i == 0 else " " + w)
            if self.fail_mid_stream:
                raise LLMError("connection dropped mid-stream")
        yield LLMResponse(str(reply), Usage(10, len(words)), self.model, 0.01, ttft_s=0.001)


class KeywordReranker:
    """Scores 0.9 if the chunk shares a word with the query, else 0.0 (stands in for the
    cross-encoder so low-confidence refusals can be tested)."""

    def rerank(self, query, hits):
        q = set(query.lower().replace("?", "").split())
        out = []
        for h in hits:
            s = 0.9 if q & set(h.content.lower().split()) - {"the", "a", "of", "are", "is"} else 0.0
            out.append(dataclasses.replace(h, score=s, scores=h.scores | {"rerank": s}))
        return sorted(out, key=lambda h: -h.score)
