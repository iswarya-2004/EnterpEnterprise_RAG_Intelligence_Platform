"""RRF fusion, reranking order and the context builder: pure functions, no database or model."""

from rag.retrieval.context import build_context
from rag.retrieval.hybrid import rrf_fuse
from rag.retrieval.rerank import Reranker
from rag.retrieval.semantic import SearchHit


def hit(cid: int, content: str = "", doc: str = "d1", stage: str = "semantic", **kw) -> SearchHit:
    base = dict(
        chunk_id=cid,
        document_id=doc,
        filename=f"{doc}.pdf",
        title=f"Title {doc}",
        page=1,
        section=None,
        content=content or f"chunk {cid} text",
        score=1.0,
        scores={stage: 1.0},
    )
    return SearchHit(**(base | kw))


# --- RRF -------------------------------------------------------------------------------------


def test_rrf_scores_are_sums_of_reciprocal_ranks():
    fused = rrf_fuse([[hit(1), hit(2)], [hit(2, stage="keyword"), hit(3, stage="keyword")]], k=60)
    scores = {h.chunk_id: h.score for h in fused}
    assert scores[2] == 1 / 62 + 1 / 61
    assert scores[1] == 1 / 61 and scores[3] == 1 / 62
    assert [h.chunk_id for h in fused] == [2, 1, 3]  # found by both lists wins


def test_rrf_keeps_stage_scores_of_both_lists_and_does_not_mutate_inputs():
    a, b = [hit(7)], [hit(7, stage="keyword")]
    fused = rrf_fuse([a, b])
    assert set(fused[0].scores) == {"semantic", "keyword", "rrf"}
    assert a[0].scores == {"semantic": 1.0} and a[0].score == 1.0


def test_rrf_ties_broken_by_chunk_id_and_limit_applied():
    fused = rrf_fuse([[hit(5)], [hit(3)]], limit=1)
    assert [h.chunk_id for h in fused] == [3]


def test_rrf_of_nothing_is_nothing():
    assert rrf_fuse([[], []]) == []


# --- Rerank (model replaced by a scoring function) -------------------------------------------


class FakeReranker(Reranker):
    def __init__(self, scores: dict[str, float]):  # no model load
        self._scores = scores

    def score(self, query, passages):
        return [self._scores.get(p.split("\n")[-1], 0.0) for p in passages]


def test_rerank_orders_by_cross_encoder_score_and_keeps_all_hits():
    hits = [hit(1, "alpha"), hit(2, "beta"), hit(3, "gamma")]
    out = FakeReranker({"alpha": 0.1, "beta": 0.9, "gamma": 0.5}).rerank("q", hits)
    assert [h.chunk_id for h in out] == [2, 3, 1]
    assert out[0].score == 0.9 and out[0].scores["rerank"] == 0.9
    assert out[0].scores["semantic"] == 1.0  # earlier stage scores kept


def test_rerank_ties_keep_retrieval_order():
    out = FakeReranker({}).rerank("q", [hit(4, "x"), hit(2, "y")])
    assert [h.chunk_id for h in out] == [4, 2]


# --- Context builder -------------------------------------------------------------------------


def words(text: str) -> int:
    return len(text.split())


def test_context_numbers_sources_in_rank_order_with_headers():
    hits = [hit(1, "first chunk", section="Leave > Parental"), hit(2, "second", page=None)]
    ctx = build_context(hits, words, max_tokens=1000)
    assert ctx.text.startswith("[1] Leave > Parental (d1.pdf, p. 1)\nfirst chunk")
    assert "[2] Title d1 (d1.pdf)\nsecond" in ctx.text
    assert [(s.n, s.chunk_id) for s in ctx.sources] == [(1, 1), (2, 2)]


def test_context_skips_chunks_over_budget_but_keeps_later_ones_that_fit():
    long = " ".join(["word"] * 50)
    hits = [hit(1, "short one"), hit(2, long), hit(3, "also short")]
    ctx = build_context(hits, words, max_tokens=20)
    assert [s.chunk_id for s in ctx.sources] == [1, 3]
    assert [s.n for s in ctx.sources] == [1, 2]  # numbering has no gaps
    assert ctx.dropped_budget == 1 and ctx.tokens <= 20


def test_context_drops_near_duplicate_from_same_document_only():
    text = "employees may take twelve weeks of paid parental leave after birth"
    hits = [
        hit(1, text),
        hit(2, text + " or adoption"),  # overlapping neighbour: adds nothing
        hit(3, text, doc="d2"),  # same words, other document: kept (separate source)
    ]
    ctx = build_context(hits, words, max_tokens=1000)
    assert [s.chunk_id for s in ctx.sources] == [1, 3]
    assert ctx.dropped_duplicates == 1


def test_empty_context():
    ctx = build_context([], words, max_tokens=100)
    assert ctx.text == "" and ctx.sources == [] and ctx.tokens == 0
