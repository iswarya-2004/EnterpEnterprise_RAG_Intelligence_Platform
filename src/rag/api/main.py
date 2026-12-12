"""FastAPI application.

Run locally:  uvicorn rag.api.main:app --reload
OpenAPI docs: http://127.0.0.1:8000/docs
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Request, Response, status
from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from rag import __version__
from rag.api.routes import auth, chat, documents
from rag.config import get_settings
from rag.db.repositories import documents as doc_repo
from rag.db.session import get_engine, get_session

log = logging.getLogger(__name__)


def startup_checks(app: FastAPI) -> None:
    """Fail stale in-progress ingestions; detect an embedding-model change.

    Query vectors from model B compared with chunk vectors from model A give confident
    nonsense (spec section 9), so a mismatch marks the API degraded until re-ingestion.
    Never raises: a database that is down at startup is reported by /health instead.
    """
    app.state.embed_model_mismatch = []
    settings = get_settings()
    try:
        with get_engine().begin() as conn:
            failed = doc_repo.fail_interrupted(conn)
            models = doc_repo.embed_models_in_use(conn)
    except SQLAlchemyError as e:
        log.warning("startup checks skipped, database unavailable: %s", e.__class__.__name__)
        return
    if failed:
        log.warning("marked %d interrupted ingestion(s) as failed", failed)
    app.state.embed_model_mismatch = [m for m in models if m != settings.embed_model]
    if app.state.embed_model_mismatch:
        log.error(
            "documents embedded with %s but EMBED_MODEL=%s: re-ingest them",
            app.state.embed_model_mismatch,
            settings.embed_model,
        )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    startup_checks(app)
    yield


app = FastAPI(
    title="Enterprise RAG Intelligence Platform",
    version=__version__,
    description="Permission-aware question answering over company documents, with citations.",
    lifespan=lifespan,
)
app.include_router(auth.router)
app.include_router(documents.router)
app.include_router(chat.router)


class Health(BaseModel):
    status: str  # "ok" or "degraded"
    database: str  # "ok" or "unreachable"
    pgvector: str | None  # extension version, or None if not installed (run migrations)
    embed_model_mismatch: list[str] = []  # models of stored vectors that differ from config


@app.get("/health", response_model=Health, tags=["ops"])
def health(
    request: Request, response: Response, session: Annotated[Session, Depends(get_session)]
) -> Health:
    """Liveness + readiness. 503 when the database or pgvector is missing, or stored vectors
    come from a different embedding model, so traffic goes to an instance that can answer."""
    mismatch = getattr(request.app.state, "embed_model_mismatch", [])
    try:
        pgvector = session.execute(
            text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
        ).scalar_one_or_none()
    except SQLAlchemyError:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return Health(status="degraded", database="unreachable", pgvector=None)

    if pgvector is None or mismatch:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return Health(
            status="degraded", database="ok", pgvector=pgvector, embed_model_mismatch=mismatch
        )
    return Health(status="ok", database="ok", pgvector=pgvector)
