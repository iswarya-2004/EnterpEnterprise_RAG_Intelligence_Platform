"""/documents end to end through HTTP. TestClient runs background tasks before returning,
so the ingestion has finished by the time the upload call returns.

The client is logged in as an editor of hr and engineering; permission cases (other groups,
other roles) are in tests/security."""

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

import rag.ingestion.pipeline as pipeline
from rag.api.main import app
from rag.config import Settings, get_settings
from rag.db.session import get_engine
from tests.builders import TEST_JWT_SECRET, add_user, bearer, make_docx, make_pdf

pytestmark = pytest.mark.postgres


@pytest.fixture
def client(pg_engine, pg_url, fake_embedder, tmp_path, monkeypatch):
    settings = Settings(
        database_url=pg_url,
        upload_dir=tmp_path / "uploads",
        max_upload_mb=1,
        jwt_secret=TEST_JWT_SECRET,
    )
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_engine] = lambda: pg_engine
    # The background job resolves its own dependencies: point them at the test doubles.
    monkeypatch.setattr(pipeline, "get_engine", lambda: pg_engine)
    monkeypatch.setattr(pipeline, "get_settings", lambda: settings)
    monkeypatch.setattr(pipeline, "get_embedder", lambda *a, **k: fake_embedder)
    with pg_engine.begin() as conn:
        editor = add_user(conn, "editor@example.com", "editor", ["hr", "engineering"])
    yield TestClient(app, headers=bearer(editor, settings))
    app.dependency_overrides.clear()


def _upload(client, path, group="hr", name=None, mime="application/octet-stream"):
    with path.open("rb") as f:
        return client.post(
            "/documents",
            files={"file": (name or path.name, f, mime)},
            data={"access_group": group},
        )


def test_upload_then_ready(client, tmp_path):
    resp = _upload(client, make_docx(tmp_path / "policy.docx"))
    assert resp.status_code == 202, resp.text
    body = resp.json()
    assert body["status"] == "queued" and body["duplicate"] is False
    doc = client.get(f"/documents/{body['id']}").json()
    assert doc["status"] == "ready" and doc["chunk_count"] > 0
    assert doc["title"] == "Test Leave Policy"


def test_duplicate_upload_returns_existing(client, tmp_path):
    path = make_docx(tmp_path / "policy.docx")
    first = _upload(client, path).json()
    second = _upload(client, path)
    assert second.status_code == 200
    assert second.json()["duplicate"] is True and second.json()["id"] == first["id"]


def test_list_filters_by_group(client, tmp_path):
    _upload(client, make_docx(tmp_path / "a.docx"), group="hr")
    _upload(client, make_pdf(tmp_path / "b.pdf"), group="engineering")
    groups = [d["access_group"] for d in client.get("/documents?access_group=hr").json()]
    assert groups == ["hr"]
    assert len(client.get("/documents").json()) == 2


def test_wrong_type_is_415(client, tmp_path):
    exe = tmp_path / "invoice.pdf"
    exe.write_bytes(b"MZ\x90\x00" + b"\0" * 100)
    resp = _upload(client, exe)
    assert resp.status_code == 415
    assert resp.json()["detail"] == "invoice.pdf: not a PDF or DOCX file"  # no internal paths


def test_oversized_is_413(client, tmp_path):
    big = tmp_path / "big.pdf"
    big.write_bytes(b"%PDF-1.7\n" + b"0" * (2 << 20))  # 2 MB > max_upload_mb=1
    assert _upload(client, big).status_code == 413


def test_invalid_group_is_422(client, tmp_path):
    assert _upload(client, make_docx(tmp_path / "p.docx"), group="HR; DROP").status_code == 422


def test_delete_removes_document_chunks_and_file(client, pg_engine, tmp_path):
    doc = _upload(client, make_docx(tmp_path / "p.docx")).json()
    stored = list((tmp_path / "uploads").glob("*.docx"))
    assert len(stored) == 1
    assert client.delete(f"/documents/{doc['id']}").status_code == 204
    assert client.get(f"/documents/{doc['id']}").status_code == 404
    with pg_engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM chunks")).scalar() == 0
    assert not stored[0].exists()
    assert client.delete(f"/documents/{doc['id']}").status_code == 404


def test_reingest(client, tmp_path):
    doc = _upload(client, make_docx(tmp_path / "p.docx")).json()
    resp = client.post(f"/documents/{doc['id']}/reingest")
    assert resp.status_code == 202
    assert client.get(f"/documents/{doc['id']}").json()["status"] == "ready"
