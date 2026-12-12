"""Cross-encoder reranking (Phase 3.4).

A bi-encoder (the embedder) encodes question and chunk separately and compares two vectors; a
cross-encoder reads question and chunk together and outputs one relevance score. It is much more
accurate and much more expensive: every candidate is a full transformer pass over
question + chunk, so cost grows with (number of candidates x chunk length). That is why it only
reorders a short candidate list from the cheap retrievers.

Scores go through a sigmoid so both supported models give 0..1 (bge-reranker-base already does
this by default; ms-marco-MiniLM outputs raw logits). A threshold on the top score is the
"is there anything relevant at all?" signal used for refusals (spec: refuse >= 90%).
"""

import logging
import time
from dataclasses import replace
from functools import lru_cache

from rag.retrieval.semantic import SearchHit

log = logging.getLogger(__name__)


class Reranker:
    def __init__(self, model_name: str, max_length: int = 512, batch_size: int = 16):
        import torch
        from sentence_transformers import CrossEncoder  # heavy import, only when used

        self.model_name = model_name
        self.batch_size = batch_size
        self._sigmoid = torch.nn.Sigmoid()
        self.model = CrossEncoder(model_name, device="cpu", max_length=max_length)
        log.info("loaded reranker %s", model_name)

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        scores = self.model.predict(
            [(query, p) for p in passages],
            batch_size=self.batch_size,
            activation_fn=self._sigmoid,
            show_progress_bar=False,
        )
        return [float(s) for s in scores]

    def rerank(self, query: str, hits: list[SearchHit]) -> list[SearchHit]:
        """Reorder by cross-encoder score (ties: keep the earlier rank). Does not drop hits."""
        t = time.perf_counter()
        # The section path is part of what a chunk is about (it is in the embedded text too).
        scores = self.score(query, [_passage(h) for h in hits])
        out = []
        for h, s in zip(hits, scores, strict=True):
            out.append(replace(h, score=s, scores=h.scores | {"rerank": s}))
        out.sort(key=lambda h: -h.score)  # stable sort keeps the fused order on ties
        log.debug("reranked %d in %.0f ms", len(hits), (time.perf_counter() - t) * 1000)
        return out


def _passage(hit: SearchHit) -> str:
    return f"{hit.section}\n{hit.content}" if hit.section else hit.content


@lru_cache
def get_reranker(model_name: str, max_length: int = 512) -> Reranker:
    return Reranker(model_name, max_length)
