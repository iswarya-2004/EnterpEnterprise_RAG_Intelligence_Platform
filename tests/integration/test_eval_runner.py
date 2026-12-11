"""The retrieval evaluation end to end on a tiny corpus: metrics, access filter, leak check."""

import pytest

import rag.evaluation.run_retrieval as runner
from rag.config import Settings
from rag.evaluation.dataset import GoldenItem
from rag.ingestion.pipeline import ingest_document
from rag.ingestion.service import register_document
from rag.ingestion.uploads import save_upload
from tests.builders import make_docx

pytestmark = pytest.mark.postgres
DOC = "policy.docx"  # the name the builder's file is registered under


@pytest.fixture
def corpus(pg_engine, pg_url, fake_embedder, tmp_path, monkeypatch):
    settings = Settings(database_url=pg_url, upload_dir=tmp_path / "up")
    path = make_docx(tmp_path / DOC)
    with path.open("rb") as f:
        saved = save_upload(f, DOC, settings.upload_dir, 50 << 20, 200 << 20)
    with pg_engine.begin() as conn:
        reg = register_document(conn, saved, DOC, "hr", settings)
    ingest_document(reg.document_id, engine=pg_engine, embedder=fake_embedder, settings=settings)
    monkeypatch.setattr(runner, "get_engine", lambda: pg_engine)
    monkeypatch.setattr(runner, "get_embedder", lambda *a, **k: fake_embedder)


def _item(**kw) -> GoldenItem:
    base = {
        "id": "q1",
        "question": "Are contractors eligible for paid parental leave?",
        "reference_answer": "No.",
        "evidence": [{"document": DOC, "quote": "Contractors are not eligible for paid parental"}],
        "type": "single_hop",
        "access_group": "hr",
    }
    return GoldenItem(**(base | kw))


def test_relevant_chunk_found(corpus):
    result = runner.evaluate([_item()])
    m = result["metrics"]
    assert m["n_scored"] == 1 and m["overall"]["hit@5"] == 1.0 and m["overall"]["recall@5"] == 1.0
    assert result["per_question"][0]["retrieved"][0]["doc"] == DOC


def test_cross_group_question_retrieves_nothing_and_does_not_leak(corpus):
    item = _item(id="q2", asker_groups=["engineering"], expected="refuse", type="adversarial")
    result = runner.evaluate([item])
    row = result["per_question"][0]
    assert row["retrieved"] == [] and row["leaked"] is False
    assert result["metrics"]["leaks"] == []
