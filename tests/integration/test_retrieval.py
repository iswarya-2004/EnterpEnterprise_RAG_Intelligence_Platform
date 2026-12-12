"""Semantic, keyword and hybrid search against real Postgres: ranking, filters, hostile input."""

import hashlib

import pytest

from rag.db.repositories import documents as repo
from rag.retrieval.keyword import keyword_search
from rag.retrieval.retriever import RetrievalConfig, Retriever
from rag.retrieval.semantic import semantic_search

pytestmark = pytest.mark.postgres

HR = [
    "Contractors are not eligible for paid parental leave.",
    "Employees receive twelve weeks of paid parental leave after a birth or adoption.",
    "Annual leave accrues at two days per month of service.",
]
ENG = [
    "Rollback the payments service with the deploy tool when error rates exceed 5 percent.",
    "Incident severity SEV-1 means customer payments are failing.",
]


def _add(conn, embedder, group: str, filename: str, texts: list[str]) -> None:
    sha = hashlib.sha256(filename.encode()).hexdigest()
    doc_id = repo.create_document(
        conn,
        title=filename,
        filename=filename,
        content_type="pdf",
        size_bytes=1,
        sha256=sha,
        storage_path=filename,
        access_group=group,
        status="ready",
        chunking="test",
        embed_model=embedder.model_name,
    )
    rows = [
        {
            "chunk_index": i,
            "chunk_key": f"{sha[:12]}#p1#c{i}",
            "page": 1,
            "page_end": 1,
            "section": None,
            "content": t,
            "token_count": len(t.split()),
            "metadata": {},
        }
        for i, t in enumerate(texts)
    ]
    repo.replace_chunks(conn, doc_id, group, rows, embedder.embed_passages(texts))


@pytest.fixture
def conn(pg_engine, fake_embedder):
    with pg_engine.begin() as c:
        _add(c, fake_embedder, "hr", "hr.pdf", HR)
        _add(c, fake_embedder, "engineering", "eng.pdf", ENG)
    with pg_engine.connect() as c:
        yield c


def contents(hits) -> list[str]:
    return [h.content for h in hits]


# --- semantic --------------------------------------------------------------------------------


def test_semantic_returns_only_allowed_groups_and_fills_k(conn, fake_embedder):
    # The query is closest to engineering text, but the caller is HR only.
    q = fake_embedder.embed_query("rollback the payments service deploy")
    hits = semantic_search(conn, q, ["hr"], k=10)
    assert len(hits) == 3 and all(h.filename == "hr.pdf" for h in hits)
    both = semantic_search(conn, q, ["hr", "engineering"], k=1)
    assert both[0].content == ENG[0]


def test_semantic_scores_descending(conn, fake_embedder):
    q = fake_embedder.embed_query("paid parental leave contractors")
    hits = semantic_search(conn, q, ["hr", "engineering"], k=5)
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)
    assert hits[0].scores == {"semantic": hits[0].score}


# --- keyword ---------------------------------------------------------------------------------


def test_keyword_or_ranks_chunks_matching_more_terms_first(conn):
    hits = keyword_search(
        conn, "Are contractors eligible for parental leave?", ["hr"], operator="or"
    )
    assert hits[0].content == HR[0]
    assert set(contents(hits)) == set(HR)  # "leave" alone still matches the others


def test_keyword_and_requires_every_term(conn):
    hits = keyword_search(conn, "contractors parental leave", ["hr"], operator="and")
    assert contents(hits) == [HR[0]]
    assert keyword_search(conn, "contractors rollback", ["hr", "engineering"], operator="and") == []


def test_keyword_finds_exact_identifier(conn):
    hits = keyword_search(conn, "What does SEV-1 mean?", ["engineering"])
    assert hits[0].content == ENG[1]


def test_keyword_respects_access_group(conn):
    assert keyword_search(conn, "rollback payments deploy", ["hr"]) == []
    assert keyword_search(conn, "rollback payments deploy", []) == []


@pytest.mark.parametrize(
    "query",
    [
        "",
        "the and of",  # stop words only: no lexemes
        "leave' OR 1=1; --",
        "!!! & | :* <-> ()",
        "O'Brien's \\ \"quoted\" leave",
        "a" * 5000,
    ],
)
@pytest.mark.parametrize("operator", ["or", "and"])
def test_keyword_hostile_or_empty_queries_do_not_error_or_leak(conn, query, operator):
    hits = keyword_search(conn, query, ["hr"], operator=operator)
    assert all(h.filename == "hr.pdf" for h in hits)


# --- the pipeline ----------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["semantic", "keyword", "hybrid"])
def test_retriever_never_crosses_groups(conn, fake_embedder, mode):
    r = Retriever(RetrievalConfig(mode=mode, rerank_model=""), fake_embedder)
    result = r.retrieve(conn, "rollback payments SEV-1 incident deploy", ["hr"])
    assert all(h.filename == "hr.pdf" for h in result.hits)
    assert "total" in result.timings_ms


def test_retriever_with_no_groups_returns_nothing(conn, fake_embedder):
    r = Retriever(RetrievalConfig(rerank_model=""), fake_embedder)
    result = r.retrieve(conn, "parental leave", [])
    assert result.hits == [] and result.low_confidence


def test_hybrid_fuses_both_lists(conn, fake_embedder):
    r = Retriever(RetrievalConfig(mode="hybrid", rerank_model="", top_k=3), fake_embedder)
    result = r.retrieve(conn, "contractors parental leave", ["hr", "engineering"])
    assert result.hits[0].content == HR[0]
    assert {"semantic", "keyword", "rrf"} <= set(result.hits[0].scores)
    assert len(result.hits) == 3


class StubReranker:
    def rerank(self, query, hits):
        return list(reversed(hits))  # any order the model picks


def test_rerank_stage_applied_to_head_only_and_low_confidence_flag(conn, fake_embedder):
    cfg = RetrievalConfig(
        mode="semantic", rerank_model="stub", rerank_candidates=2, rerank_min_score=2.0
    )
    r = Retriever(cfg, fake_embedder, reranker=StubReranker())
    result = r.retrieve(conn, "parental leave", ["hr"])
    assert len(result.hits) == 2  # only the reranked head is returned
    assert result.low_confidence  # scores (cosine) below the 2.0 threshold
    assert "rerank" in result.timings_ms
