"""Embedding service (Phase 1.4).

- One model instance per process (loading takes seconds; encoding is the hot path).
- Batched encoding; vectors L2-normalised, so cosine similarity == dot product.
- Queries and passages are encoded differently for models that need it (bge: query prefix).
- The model name is stored on every document: vectors from different models are not
  comparable, so a mismatch must block search, not silently return noise.
"""

import logging
from functools import lru_cache

import numpy as np

log = logging.getLogger(__name__)

# Instruction prefixes are part of how these models were trained (model cards).
QUERY_PREFIXES = {
    "BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "BAAI/bge-base-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "BAAI/bge-large-en-v1.5": "Represent this sentence for searching relevant passages: ",
}


class Embedder:
    def __init__(self, model_name: str, batch_size: int = 32, device: str = "cpu"):
        from sentence_transformers import SentenceTransformer  # heavy import, only when used

        self.model_name = model_name
        self.batch_size = batch_size
        self.model = SentenceTransformer(model_name, device=device)
        self.dim = int(self.model.get_sentence_embedding_dimension())
        self.max_tokens = int(self.model.max_seq_length)
        self.query_prefix = QUERY_PREFIXES.get(model_name, "")
        log.info("loaded embedding model %s (dim=%d)", model_name, self.dim)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vectors = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vectors.astype(np.float32, copy=False)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_passages([self.query_prefix + text])[0]


@lru_cache
def get_embedder(model_name: str, batch_size: int = 32) -> Embedder:
    return Embedder(model_name, batch_size)
