"""Database engine and sessions.

Sync SQLAlchemy + psycopg 3. FastAPI runs plain `def` endpoints in a thread pool, so a sync
engine does not block the event loop; the LLM calls (Phase 4) are the part that goes async.
"""

from collections.abc import Iterator
from functools import lru_cache

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from rag.config import get_settings


@lru_cache
def get_engine() -> Engine:
    settings = get_settings()
    return create_engine(
        settings.database_url,
        pool_size=settings.db_pool_size,
        pool_pre_ping=True,  # drop dead connections after a DB restart instead of erroring once
        connect_args={
            "connect_timeout": 5,
            "options": f"-c statement_timeout={settings.db_statement_timeout_ms}",
        },
    )


@lru_cache
def _session_factory() -> sessionmaker[Session]:
    return sessionmaker(bind=get_engine(), expire_on_commit=False)


def get_session() -> Iterator[Session]:
    """FastAPI dependency: one session per request, always closed (returned to the pool)."""
    session = _session_factory()()
    try:
        yield session
    finally:
        session.close()
