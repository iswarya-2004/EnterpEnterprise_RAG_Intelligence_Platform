"""Hybrid retrieval: Reciprocal Rank Fusion of ranked lists (Phase 3.3).

    rrf(d) = sum over lists L containing d of 1 / (k + rank_L(d)),  rank starting at 1

RRF uses ranks only, so cosine similarities and ts_rank_cd values (different scales, different
distributions) never need normalising. k = 60 is the value from Cormack et al. (2009); a larger
k flattens the difference between rank 1 and rank 10. A chunk found by both retrievers beats one
found high by only one of them, which is the point of fusing.
"""

from dataclasses import replace

from rag.retrieval.semantic import SearchHit


def rrf_fuse(ranked_lists: list[list[SearchHit]], k: int = 60, limit: int | None = None):
    fused: dict[int, SearchHit] = {}
    totals: dict[int, float] = {}
    for hits in ranked_lists:
        for rank, hit in enumerate(hits, start=1):
            if hit.chunk_id not in fused:
                fused[hit.chunk_id] = replace(hit, scores=dict(hit.scores))
            else:
                fused[hit.chunk_id].scores.update(hit.scores)
            totals[hit.chunk_id] = totals.get(hit.chunk_id, 0.0) + 1.0 / (k + rank)
    # Ties broken by chunk id so runs are reproducible.
    order = sorted(fused, key=lambda cid: (-totals[cid], cid))
    out = []
    for cid in order[:limit]:
        hit = fused[cid]
        hit.score = totals[cid]
        hit.scores["rrf"] = totals[cid]
        out.append(hit)
    return out
