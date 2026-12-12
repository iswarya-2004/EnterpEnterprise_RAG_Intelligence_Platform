"""The retrieval pipeline (Phase 3): question + caller's groups -> ranked, access-checked chunks.

    semantic (pgvector HNSW) ─┐
                              ├─ RRF fusion ─ cross-encoder rerank ─ top_k
    keyword  (Postgres FTS) ──┘

Every stage is a setting, so the experiment grid and the eval runner use this same code path
as the API. Timings are recorded per stage; NFR-2 is retrieval + rerank < 600 ms p95.
"""

import time
from dataclasses import dataclass, field
from typing import Literal

from sqlalchemy import Connection

from rag.config import Settings
from rag.retrieval.hybrid import rrf_fuse
from rag.retrieval.keyword import KeywordOperator, keyword_search
from rag.retrieval.semantic import SearchHit, semantic_search


@dataclass(frozen=True)
class RetrievalConfig:
    mode: Literal["semantic", "keyword", "hybrid"] = "hybrid"
    candidate_k: int = 30
    top_k: int = 10
    rrf_k: int = 60
    keyword_operator: KeywordOperator = "or"
    ef_search: int = 100
    iterative_scan: str = "relaxed_order"
    rerank_model: str = ""  # "" = no reranking
    rerank_candidates: int = 20
    rerank_max_length: int = 512
    rerank_min_score: float = 0.1

    @classmethod
    def from_settings(cls, s: Settings) -> "RetrievalConfig":
        return cls(
            mode=s.retrieval_mode,
            candidate_k=s.retrieval_candidate_k,
            top_k=s.retrieval_top_k,
            rrf_k=s.retrieval_rrf_k,
            keyword_operator=s.keyword_operator,
            ef_search=s.hnsw_ef_search,
            iterative_scan=s.hnsw_iterative_scan,
            rerank_model=s.rerank_model,
            rerank_candidates=s.rerank_candidates,
            rerank_max_length=s.rerank_max_length,
            rerank_min_score=s.rerank_min_score,
        )

    def describe(self) -> str:
        parts = [self.mode]
        if self.mode in ("keyword", "hybrid"):
            parts.append(f"kw={self.keyword_operator}")
        if self.rerank_model:
            parts.append(f"rerank={self.rerank_model.split('/')[-1]}@{self.rerank_candidates}")
        return "+".join(parts)


@dataclass
class RetrievalResult:
    hits: list[SearchHit]
    timings_ms: dict[str, float] = field(default_factory=dict)
    # Only meaningful with a reranker: the top cross-encoder score is below rerank_min_score.
    low_confidence: bool = False

    @property
    def top_score(self) -> float | None:
        return self.hits[0].score if self.hits else None


class Retriever:
    def __init__(self, config: RetrievalConfig, embedder, reranker=None):
        if config.rerank_model and reranker is None:
            from rag.retrieval.rerank import get_reranker

            reranker = get_reranker(config.rerank_model, config.rerank_max_length)
        self.config = config
        self.embedder = embedder
        self.reranker = reranker if config.rerank_model else None

    def retrieve(self, conn: Connection, query: str, groups: list[str]) -> RetrievalResult:
        cfg = self.config
        timings: dict[str, float] = {}
        if not groups:  # no group, no documents: never run an unfiltered query
            return RetrievalResult([], timings, low_confidence=True)

        def timed(name, fn, *args, **kwargs):
            t = time.perf_counter()
            out = fn(*args, **kwargs)
            timings[name] = round((time.perf_counter() - t) * 1000, 1)
            return out

        lists = []
        if cfg.mode in ("semantic", "hybrid"):
            qvec = timed("embed", self.embedder.embed_query, query)
            lists.append(
                timed(
                    "semantic",
                    semantic_search,
                    conn,
                    qvec,
                    groups,
                    cfg.candidate_k,
                    cfg.ef_search,
                    cfg.iterative_scan,
                )
            )
        if cfg.mode in ("keyword", "hybrid"):
            lists.append(
                timed(
                    "keyword",
                    keyword_search,
                    conn,
                    query,
                    groups,
                    cfg.candidate_k,
                    cfg.keyword_operator,
                )
            )
        hits = lists[0] if len(lists) == 1 else timed("fuse", rrf_fuse, lists, cfg.rrf_k)

        low_confidence = False
        if self.reranker is not None and hits:
            head = hits[: cfg.rerank_candidates]
            hits = timed("rerank", self.reranker.rerank, query, head)
            low_confidence = hits[0].score < cfg.rerank_min_score
        timings["total"] = round(sum(timings.values()), 1)
        return RetrievalResult(hits[: cfg.top_k], timings, low_confidence)
