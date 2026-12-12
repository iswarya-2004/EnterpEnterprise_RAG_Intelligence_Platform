"""/documents: upload, list, status, re-ingest, delete (FR-1, FR-15).

No authentication yet: Phase 5 adds JWT, roles and per-group checks to every route here.
Until then the API is bound to 127.0.0.1 only.
"""

from datetime import datetime
from pathlib import Path
from typing import Annotated
from uuid import UUID

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy import Engine

from rag.config import Settings, get_settings
from rag.db.repositories import documents as repo
from rag.db.session import get_engine
from rag.ingestion.parsers import UnsupportedFileTypeError
from rag.ingestion.pipeline import ingest_document
from rag.ingestion.service import register_document
from rag.ingestion.uploads import FileTooLargeError, save_upload

router = APIRouter(prefix="/documents", tags=["documents"])

GROUP_PATTERN = r"^[a-z][a-z0-9_-]{1,31}$"
MULTIPART_OVERHEAD = 1 << 20  # form fields + boundaries on top of the file itself

SettingsDep = Annotated[Settings, Depends(get_settings)]
EngineDep = Annotated[Engine, Depends(get_engine)]


class DocumentOut(BaseModel):
    id: UUID
    title: str
    filename: str
    content_type: str
    size_bytes: int
    access_group: str
    status: str
    error: str | None
    page_count: int | None
    chunk_count: int | None
    chunking: str
    embed_model: str
    created_at: datetime
    updated_at: datetime


class UploadOut(DocumentOut):
    duplicate: bool


def _ingest_in_background(document_id: UUID) -> None:
    ingest_document(document_id)  # failures are recorded on the document, never raised here


@router.post(
    "",
    response_model=UploadOut,
    status_code=status.HTTP_202_ACCEPTED,
    responses={
        200: {"description": "Duplicate: identical file already in this group"},
        413: {"description": "File too large"},
        415: {"description": "Not a PDF/DOCX, or content does not match extension"},
    },
)
def upload_document(
    request: Request,
    response: Response,
    background: BackgroundTasks,
    file: UploadFile,
    access_group: Annotated[str, Form(pattern=GROUP_PATTERN)],
    settings: SettingsDep,
    engine: EngineDep,
    title: Annotated[str | None, Form(max_length=300)] = None,
) -> UploadOut:
    """Upload a PDF or DOCX. Ingestion runs in the background: poll GET /documents/{id}."""
    max_bytes = settings.max_upload_mb << 20
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > max_bytes + MULTIPART_OVERHEAD:
        raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, "file too large")
    try:
        saved = save_upload(
            file.file,
            file.filename or "",
            settings.upload_dir,
            max_bytes,
            settings.max_docx_uncompressed_mb << 20,
        )
    except FileTooLargeError as e:
        raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, str(e)) from e
    except UnsupportedFileTypeError as e:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, str(e)) from e

    with engine.begin() as conn:
        reg = register_document(
            conn, saved, file.filename or saved.path.name, access_group, settings, title
        )
        doc = repo.get_document(conn, reg.document_id)
    if reg.needs_ingest:
        background.add_task(_ingest_in_background, reg.document_id)
    elif reg.duplicate:
        response.status_code = status.HTTP_200_OK
    return UploadOut(**doc, duplicate=reg.duplicate)


@router.get("", response_model=list[DocumentOut])
def list_documents(
    engine: EngineDep, access_group: Annotated[str | None, Query(pattern=GROUP_PATTERN)] = None
) -> list[DocumentOut]:
    with engine.connect() as conn:
        rows = repo.list_documents(conn, [access_group] if access_group else None)
    return [DocumentOut(**r) for r in rows]


@router.get("/{document_id}", response_model=DocumentOut)
def get_document(document_id: UUID, engine: EngineDep) -> DocumentOut:
    with engine.connect() as conn:
        doc = repo.get_document(conn, document_id)
    if doc is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "document not found")
    return DocumentOut(**doc)


MEDIA_TYPES = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}


@router.get("/{document_id}/file", response_class=FileResponse)
def get_document_file(document_id: UUID, engine: EngineDep) -> FileResponse:
    """The original file, for citation links (/documents/{id}/file#page=4 opens the page in a
    browser's PDF viewer). Phase 5 restricts it to callers in the document's group."""
    with engine.connect() as conn:
        doc = repo.get_document(conn, document_id)
    if doc is None or not Path(doc["storage_path"]).is_file():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "document not found")
    return FileResponse(
        doc["storage_path"],
        media_type=MEDIA_TYPES[doc["content_type"]],
        filename=doc["filename"],
        content_disposition_type="inline",
        headers={"X-Content-Type-Options": "nosniff"},
    )


@router.post("/{document_id}/reingest", response_model=DocumentOut, status_code=202)
def reingest_document(
    document_id: UUID, background: BackgroundTasks, engine: EngineDep
) -> DocumentOut:
    """Re-run ingestion, e.g. after changing the chunking config or the embedding model."""
    with engine.begin() as conn:
        doc = repo.get_document(conn, document_id)
        if doc is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "document not found")
        if doc["status"] in ("parsing", "embedding"):
            raise HTTPException(status.HTTP_409_CONFLICT, "ingestion already running")
        repo.set_status(conn, document_id, "queued", error=None)
        doc = repo.get_document(conn, document_id)
    background.add_task(_ingest_in_background, document_id)
    return DocumentOut(**doc)


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(document_id: UUID, engine: EngineDep) -> Response:
    """Delete the document, all its chunks and embeddings (FR-15), and the stored file if no
    other group holds the same file."""
    with engine.begin() as conn:
        doc = repo.delete_document(conn, document_id)
        if doc is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "document not found")
        still_used = repo.hash_still_referenced(conn, doc["sha256"])
    if not still_used:
        Path(doc["storage_path"]).unlink(missing_ok=True)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
