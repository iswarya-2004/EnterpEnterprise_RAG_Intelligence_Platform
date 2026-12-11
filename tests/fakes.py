"""Test doubles. Deterministic and free: no model download, no randomness between runs."""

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
