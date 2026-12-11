"""/health logic with a fake session: no database needed."""

from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

from rag.api.main import app
from rag.db.session import get_session


def _client_with(session) -> TestClient:
    app.dependency_overrides[get_session] = lambda: session
    return TestClient(app)


@pytest.fixture(autouse=True)
def _clear_overrides():
    yield
    app.dependency_overrides.clear()


def test_health_ok_when_pgvector_installed():
    session = MagicMock()
    session.execute.return_value.scalar_one_or_none.return_value = "0.8.1"
    resp = _client_with(session).get("/health")
    assert resp.status_code == 200
    assert resp.json() == {
        "status": "ok",
        "database": "ok",
        "pgvector": "0.8.1",
        "embed_model_mismatch": [],
    }


def test_health_503_when_extension_missing():
    session = MagicMock()
    session.execute.return_value.scalar_one_or_none.return_value = None
    resp = _client_with(session).get("/health")
    assert resp.status_code == 503
    assert resp.json()["pgvector"] is None


def test_health_503_when_database_down():
    session = MagicMock()
    session.execute.side_effect = OperationalError("SELECT 1", {}, Exception("refused"))
    resp = _client_with(session).get("/health")
    assert resp.status_code == 503
    assert resp.json()["database"] == "unreachable"
