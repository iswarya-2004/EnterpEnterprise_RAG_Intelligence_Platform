"""Data access for documents and chunks. Functions take a Connection so the caller owns the
transaction (the pipeline replaces all chunks of a document in one transaction)."""

from collections.abc import Sequence
from typing import Any
from uuid import UUID

import numpy as np
from sqlalchemy import Connection, RowMapping, delete, func, insert, select, text, update

from rag.db.models import chunks, documents

# Status lifecycle (FR-1). "failed" can go back to "queued" on re-upload or re-ingest.
STATUSES = {"queued", "parsing", "embedding", "ready", "failed", "quarantined"}
IN_PROGRESS = ("queued", "parsing", "embedding")


def create_document(conn: Connection, **fields: Any) -> UUID:
    return conn.execute(insert(documents).values(**fields).returning(documents.c.id)).scalar_one()


def get_document(conn: Connection, document_id: UUID) -> RowMapping | None:
    return conn.execute(select(documents).where(documents.c.id == document_id)).mappings().first()


def find_by_hash(conn: Connection, sha256: str, access_group: str) -> RowMapping | None:
    q = select(documents).where(
        documents.c.sha256 == sha256, documents.c.access_group == access_group
    )
    return conn.execute(q).mappings().first()


def list_documents(conn: Connection, access_groups: Sequence[str] | None = None) -> list:
    q = select(documents).order_by(documents.c.created_at.desc())
    if access_groups is not None:
        q = q.where(documents.c.access_group.in_(access_groups))
    return list(conn.execute(q).mappings())


def set_status(conn: Connection, document_id: UUID, status: str, **fields: Any) -> None:
    if status not in STATUSES:
        raise ValueError(f"unknown status {status!r}")
    conn.execute(
        update(documents)
        .where(documents.c.id == document_id)
        .values(status=status, updated_at=func.now(), **fields)
    )


RELEASED = "released"  # flags entry an admin release appends (rule = "released")


def was_released(doc: RowMapping) -> bool:
    return any(f.get("rule") == RELEASED for f in doc["flags"] or [])


def release(conn: Connection, document_id: UUID, by: str) -> None:
    """Quarantined -> ready, keeping the findings and recording who released it."""
    conn.execute(
        update(documents)
        .where(documents.c.id == document_id)
        .values(
            status="ready",
            updated_at=func.now(),
            flags=documents.c.flags.op("||")(
                func.jsonb_build_array(
                    func.jsonb_build_object(
                        "rule", RELEASED, "excerpt", f"released by {by}", "page", None
                    )
                )
            ),
        )
    )


def replace_chunks(
    conn: Connection,
    document_id: UUID,
    access_group: str,
    rows: list[dict[str, Any]],
    vectors: np.ndarray,
) -> int:
    """Delete the document's old chunks and insert the new ones (call inside a transaction,
    so a search never sees a half-ingested document)."""
    conn.execute(delete(chunks).where(chunks.c.document_id == document_id))
    if rows:
        values = [
            {**row, "document_id": document_id, "access_group": access_group, "embedding": vec}
            for row, vec in zip(rows, vectors, strict=True)
        ]
        conn.execute(insert(chunks), values)
    return len(rows)


def count_chunks(conn: Connection, document_id: UUID) -> int:
    q = select(func.count()).select_from(chunks).where(chunks.c.document_id == document_id)
    return conn.execute(q).scalar_one()


def delete_document(conn: Connection, document_id: UUID) -> RowMapping | None:
    """Delete a document; its chunks go with it (ON DELETE CASCADE). Returns the deleted row."""
    q = delete(documents).where(documents.c.id == document_id).returning(documents)
    return conn.execute(q).mappings().first()


def hash_still_referenced(conn: Connection, sha256: str) -> bool:
    q = select(func.count()).select_from(documents).where(documents.c.sha256 == sha256)
    return conn.execute(q).scalar_one() > 0


def fail_interrupted(conn: Connection, stale_minutes: int = 30) -> int:
    """At startup: documents left mid-ingestion by a crash or restart can never finish.
    Mark them failed (re-ingest to retry) instead of showing "parsing" forever.

    Only documents untouched for `stale_minutes`: with several API workers, another worker may
    be ingesting right now. (The largest sample PDF takes ~1 minute end to end.)"""
    q = (
        update(documents)
        .where(
            documents.c.status.in_(IN_PROGRESS),
            documents.c.updated_at < func.now() - func.make_interval(0, 0, 0, 0, 0, stale_minutes),
        )
        .values(status="failed", error="interrupted by a restart; re-ingest to retry")
    )
    return conn.execute(q).rowcount


def embedding_column_dim(conn: Connection) -> int:
    """Dimension of chunks.embedding as declared in the database (vector(N) -> N)."""
    q = text(
        "SELECT atttypmod FROM pg_attribute "
        "WHERE attrelid = 'chunks'::regclass AND attname = 'embedding'"
    )
    return int(conn.execute(q).scalar_one())


def embed_models_in_use(conn: Connection) -> list[str]:
    q = select(documents.c.embed_model).where(documents.c.status == "ready").distinct()
    return list(conn.execute(q).scalars())
