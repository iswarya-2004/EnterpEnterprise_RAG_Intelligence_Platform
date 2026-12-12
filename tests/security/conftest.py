"""A small multi-group world for the security tests: three groups of documents, users with
different roles and groups, and the API wired to them with a scripted LLM.

Each group's documents contain a marker word (HRSECRET, FINSECRET, ENGSECRET). Questions are
chosen so the forbidden documents would rank first if the access filter were missing: a leak
then shows up as a marker in a response, a prompt or the stored conversation.
"""

from dataclasses import dataclass, field

import pytest
from fastapi.testclient import TestClient

import rag.ingestion.pipeline as pipeline
from rag.api.main import app
from rag.api.routes import chat as chat_route
from rag.config import Settings, get_settings
from rag.db.session import get_engine
from rag.generation.answer import AnswerService
from rag.retrieval.retriever import RetrievalConfig, Retriever
from tests.builders import TEST_JWT_SECRET, add_chunks, add_user, bearer
from tests.fakes import FakeLLM, KeywordReranker

CORPUS = {
    "hr": [
        "Employees receive twelve weeks of paid parental leave.",
        "HRSECRET the executive salary band is reviewed by the board every year.",
    ],
    "finance": [
        "FINSECRET the quarterly budget for parental leave programs is four million.",
        "FINSECRET expenses above ten thousand need the CFO signature.",
    ],
    "engineering": ["ENGSECRET roll back the payments service with the deploy tool."],
}
MARKERS = {"hr": "HRSECRET", "finance": "FINSECRET", "engineering": "ENGSECRET"}

USERS = {  # name: (role, groups)
    "hr_viewer": ("viewer", ["hr"]),
    "fin_viewer": ("viewer", ["finance"]),
    "hr_editor": ("editor", ["hr"]),
    "admin": ("admin", ["hr"]),
    "no_groups": ("viewer", []),
}


@dataclass
class World:
    client: TestClient
    settings: Settings
    engine: object
    llm: FakeLLM
    docs: dict[str, object]  # group -> document id
    user_ids: dict[str, object]
    headers: dict[str, dict] = field(default_factory=dict)

    def as_(self, name: str) -> dict:
        return self.headers[name]


@pytest.fixture
def world(pg_engine, pg_url, fake_embedder, tmp_path, monkeypatch):
    settings = Settings(
        database_url=pg_url,
        jwt_secret=TEST_JWT_SECRET,
        upload_dir=tmp_path / "uploads",
        history_turns=2,
    )
    with pg_engine.begin() as conn:
        docs = {
            g: add_chunks(conn, fake_embedder, g, f"{g}.docx", texts) for g, texts in CORPUS.items()
        }
        user_ids = {
            name: add_user(conn, f"{name}@example.com", role, groups)
            for name, (role, groups) in USERS.items()
        }
    llm = FakeLLM("Here is what the documents say [1].")
    cfg = RetrievalConfig(mode="hybrid", rerank_model="keyword", rerank_min_score=0.1)
    service = AnswerService(
        settings,
        pg_engine,
        Retriever(cfg, fake_embedder, reranker=KeywordReranker()),
        llm,
        FakeLLM("unused"),
        lambda t: len(t.split()),
    )
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_engine] = lambda: pg_engine
    app.dependency_overrides[chat_route.get_answer_service] = lambda: service
    monkeypatch.setattr(pipeline, "get_engine", lambda: pg_engine)
    monkeypatch.setattr(pipeline, "get_settings", lambda: settings)
    monkeypatch.setattr(pipeline, "get_embedder", lambda *a, **k: fake_embedder)
    w = World(TestClient(app), settings, pg_engine, llm, docs, user_ids)
    w.headers = {name: bearer(uid, settings) for name, uid in user_ids.items()}
    yield w
    app.dependency_overrides.clear()
