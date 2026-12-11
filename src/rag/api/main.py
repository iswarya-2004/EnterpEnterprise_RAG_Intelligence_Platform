"""FastAPI application. Phase 0: only /health. Routers (auth, documents, chat, feedback,
admin) are added in later phases.

Run locally:  uvicorn rag.api.main:app --reload
OpenAPI docs: http://127.0.0.1:8000/docs
"""

from typing import Annotated

from fastapi import Depends, FastAPI, Response, status
from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from rag import __version__
from rag.db.session import get_session

app = FastAPI(
    title="Enterprise RAG Intelligence Platform",
    version=__version__,
    description="Permission-aware question answering over company documents, with citations.",
)


class Health(BaseModel):
    status: str  # "ok" or "degraded"
    database: str  # "ok" or "unreachable"
    pgvector: str | None  # extension version, or None if not installed (run migrations)


@app.get("/health", response_model=Health, tags=["ops"])
def health(response: Response, session: Annotated[Session, Depends(get_session)]) -> Health:
    """Liveness + readiness. 503 when the database or pgvector is missing, so Docker and the
    load balancer stop sending traffic to an instance that cannot answer questions."""
    try:
        pgvector = session.execute(
            text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
        ).scalar_one_or_none()
    except SQLAlchemyError:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return Health(status="degraded", database="unreachable", pgvector=None)

    if pgvector is None:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return Health(status="degraded", database="ok", pgvector=None)
    return Health(status="ok", database="ok", pgvector=pgvector)
