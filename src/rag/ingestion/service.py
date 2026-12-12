"""Registering a saved upload as a document: shared by the API and the CLI."""

from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

from sqlalchemy import Connection

from rag.config import Settings
from rag.db.repositories import documents as repo
from rag.ingestion.uploads import SavedFile


@dataclass
class Registration:
    document_id: UUID
    duplicate: bool  # same bytes already uploaded to this access group
    needs_ingest: bool


def register_document(
    conn: Connection,
    saved: SavedFile,
    filename: str,
    access_group: str,
    settings: Settings,
    title: str | None = None,
    owner_id: UUID | None = None,
) -> Registration:
    existing = repo.find_by_hash(conn, saved.sha256, access_group)
    if existing is not None:
        # Identical file already here: no second copy, no second set of chunks (FR-1 de-dup).
        # A previously failed one is retried, since the cause may have been fixed since.
        if existing["status"] == "failed":
            repo.set_status(conn, existing["id"], "queued", error=None)
            return Registration(existing["id"], duplicate=True, needs_ingest=True)
        return Registration(existing["id"], duplicate=True, needs_ingest=False)

    document_id = repo.create_document(
        conn,
        title=(title or "").strip() or Path(filename).stem,
        filename=Path(filename).name,
        content_type=saved.content_type,
        size_bytes=saved.size_bytes,
        sha256=saved.sha256,
        storage_path=str(saved.path),
        access_group=access_group,
        status="queued",
        chunking=f"{settings.chunking_strategy}:pending",
        embed_model=settings.embed_model,
        owner_id=owner_id,
    )
    return Registration(document_id, duplicate=False, needs_ingest=True)
