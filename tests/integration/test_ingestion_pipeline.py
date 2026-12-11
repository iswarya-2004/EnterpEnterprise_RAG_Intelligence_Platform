"""Upload -> pipeline -> chunks in Postgres with embeddings and a full-text index (Phase 1.5)."""

import re

import pytest
from sqlalchemy import text

from rag.config import Settings
from rag.db.repositories import documents as repo
from rag.ingestion.pipeline import ingest_document
from rag.ingestion.service import register_document
from rag.ingestion.uploads import save_upload
from tests.builders import make_blank_pdf, make_docx, make_pdf

pytestmark = pytest.mark.postgres


@pytest.fixture
def settings(tmp_path, pg_url):
    return Settings(
        database_url=pg_url, upload_dir=tmp_path / "uploads", chunking_strategy="structure"
    )


def _register(engine, settings, path, group="hr"):
    with path.open("rb") as f:
        saved = save_upload(f, path.name, settings.upload_dir, 50 << 20, 200 << 20)
    with engine.begin() as conn:
        return register_document(conn, saved, path.name, group, settings)


def _ingest(engine, settings, embedder, doc_id):
    return ingest_document(doc_id, engine=engine, embedder=embedder, settings=settings)


def test_docx_ingested_ready_with_chunks(pg_engine, settings, fake_embedder, tmp_path):
    reg = _register(pg_engine, settings, make_docx(tmp_path / "p.docx"))
    result = _ingest(pg_engine, settings, fake_embedder, reg.document_id)
    assert result.status == "ready", result.error

    with pg_engine.connect() as conn:
        doc = repo.get_document(conn, reg.document_id)
        rows = (
            conn.execute(
                text("SELECT * FROM chunks WHERE document_id = :d ORDER BY chunk_index"),
                {"d": reg.document_id},
            )
            .mappings()
            .all()
        )
    assert doc["status"] == "ready" and doc["chunk_count"] == len(rows) > 0
    assert doc["title"] == "Test Leave Policy"  # file-name default replaced by the real title
    assert doc["chunking"] == "structure:max=400"
    assert all(r["access_group"] == "hr" for r in rows)
    assert all(re.fullmatch(r"[0-9a-f]{12}#p\d+#c\d+", r["chunk_key"]) for r in rows)
    assert set(result.timings) == {"parse_s", "chunk_s", "embed_s", "store_s"}


def test_keyword_and_vector_search_find_the_chunk(pg_engine, settings, fake_embedder, tmp_path):
    reg = _register(pg_engine, settings, make_docx(tmp_path / "p.docx"))
    _ingest(pg_engine, settings, fake_embedder, reg.document_id)
    with pg_engine.connect() as conn:
        kw = conn.execute(
            text(
                "SELECT content FROM chunks, websearch_to_tsquery('english', :q) q "
                "WHERE tsv @@ q ORDER BY ts_rank_cd(tsv, q) DESC LIMIT 1"
            ),
            {"q": "contractor eligible"},  # stemming: contractor ~ Contractors
        ).scalar_one()
        qvec = fake_embedder.embed_query("contractors not eligible paid parental leave")
        sem = conn.execute(
            text("SELECT content FROM chunks ORDER BY embedding <=> CAST(:v AS vector) LIMIT 1"),
            {"v": str(qvec.tolist())},
        ).scalar_one()
    assert "Contractors are not eligible" in kw
    assert "Contractors are not eligible" in sem


def test_reingest_replaces_chunks(pg_engine, settings, fake_embedder, tmp_path):
    reg = _register(pg_engine, settings, make_pdf(tmp_path / "h.pdf", pages=3))
    _ingest(pg_engine, settings, fake_embedder, reg.document_id)
    with pg_engine.connect() as conn:
        first_ids = set(conn.execute(text("SELECT id FROM chunks")).scalars())
    _ingest(pg_engine, settings, fake_embedder, reg.document_id)
    with pg_engine.connect() as conn:
        second_ids = set(conn.execute(text("SELECT id FROM chunks")).scalars())
        keys = conn.execute(text("SELECT chunk_key FROM chunks ORDER BY chunk_index")).scalars()
        keys = list(keys)
    assert len(first_ids) == len(second_ids) and first_ids.isdisjoint(second_ids)
    assert keys[0].endswith("#p1#c0")  # stable keys even though ids changed


def test_scanned_pdf_marked_failed_not_ready(pg_engine, settings, fake_embedder, tmp_path):
    reg = _register(pg_engine, settings, make_blank_pdf(tmp_path / "scan.pdf"))
    result = _ingest(pg_engine, settings, fake_embedder, reg.document_id)
    assert result.status == "failed"
    with pg_engine.connect() as conn:
        doc = repo.get_document(conn, reg.document_id)
        assert repo.count_chunks(conn, reg.document_id) == 0
    assert doc["status"] == "failed" and "scanned" in doc["error"]


def test_duplicate_upload_is_deduplicated_per_group(pg_engine, settings, tmp_path):
    path = make_docx(tmp_path / "p.docx")
    first = _register(pg_engine, settings, path, "hr")
    again = _register(pg_engine, settings, path, "hr")
    other_group = _register(pg_engine, settings, path, "finance")
    assert again.duplicate and again.document_id == first.document_id
    assert not other_group.duplicate and other_group.document_id != first.document_id


def test_delete_cascades_to_chunks(pg_engine, settings, fake_embedder, tmp_path):
    reg = _register(pg_engine, settings, make_docx(tmp_path / "p.docx"))
    _ingest(pg_engine, settings, fake_embedder, reg.document_id)
    with pg_engine.begin() as conn:
        repo.delete_document(conn, reg.document_id)
    with pg_engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM chunks")).scalar() == 0
