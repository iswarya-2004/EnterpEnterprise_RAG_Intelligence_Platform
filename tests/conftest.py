import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# Unit tests must never need a real .env: give Settings a harmless URL before anything imports it.
os.environ.setdefault("DATABASE_URL", "postgresql+psycopg://test:test@127.0.0.1:1/test")
os.environ.setdefault("ENVIRONMENT", "test")

# Local convenience: pick up TEST_DATABASE_URL from .env (CI sets it in the environment).
if "TEST_DATABASE_URL" not in os.environ and (ROOT / ".env").exists():
    from dotenv import dotenv_values

    if url := dotenv_values(ROOT / ".env").get("TEST_DATABASE_URL"):
        os.environ["TEST_DATABASE_URL"] = url


def pytest_collection_modifyitems(config, items):
    """Skip tests marked `postgres` unless TEST_DATABASE_URL points at a real database."""
    if os.environ.get("TEST_DATABASE_URL"):
        return
    skip = pytest.mark.skip(reason="TEST_DATABASE_URL not set")
    for item in items:
        if "postgres" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def pg_url() -> str:
    """The test database, created if missing and migrated to head once per test session."""
    from alembic import command
    from alembic.config import Config
    from sqlalchemy import create_engine, text
    from sqlalchemy.engine import make_url

    url = make_url(os.environ["TEST_DATABASE_URL"])
    admin = create_engine(url.set(database="postgres"), isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        exists = conn.execute(
            text("SELECT 1 FROM pg_database WHERE datname = :d"), {"d": url.database}
        ).scalar()
        if not exists:
            conn.execute(text(f'CREATE DATABASE "{url.database}"'))
    admin.dispose()

    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", url.render_as_string(hide_password=False))
    cfg.attributes["configure_logger"] = False  # keep pytest's log capture intact
    command.upgrade(cfg, "head")
    return url.render_as_string(hide_password=False)


@pytest.fixture
def pg_engine(pg_url):
    """Engine on the test database, emptied before each test."""
    from sqlalchemy import create_engine, text

    engine = create_engine(pg_url)
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE documents, conversations, users CASCADE"))
    yield engine
    engine.dispose()


@pytest.fixture(scope="session")
def token_counter():
    from rag.ingestion.tokens import get_token_counter

    return get_token_counter("BAAI/bge-small-en-v1.5")


@pytest.fixture
def fake_embedder():
    from tests.fakes import FakeEmbedder

    return FakeEmbedder()


@pytest.fixture(autouse=True)
def _reset_rate_limits():
    """The limiter is process-wide: without this, one test's requests count against the next."""
    from rag.auth.rate_limit import limiter

    limiter.reset()
    yield
