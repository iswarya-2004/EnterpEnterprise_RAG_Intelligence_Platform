"""Ingestion pipeline (Phase 1.5): parse -> clean -> chunk -> embed -> store.

Status lifecycle (FR-1): queued -> parsing -> embedding -> ready | failed | quarantined
(text that looks like a prompt injection: stored, not searchable until an admin releases it).
Every failure is recorded on the document (status=failed + error); nothing fails silently:
a scanned PDF that yields no text is a *failed* ingestion, not a "ready" document with 0 chunks.

Re-ingestion swaps chunks atomically: until the new chunks are committed, the old ones keep
answering questions, and a search never sees a half-written document.
"""

import logging
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from uuid import UUID

from sqlalchemy import Engine

from rag.config import Settings, get_settings
from rag.db.repositories import documents as repo
from rag.db.session import get_engine
from rag.ingestion.chunking import get_chunker
from rag.ingestion.embed import Embedder, get_embedder
from rag.ingestion.injection import scan
from rag.ingestion.models import Chunk
from rag.ingestion.parsers import parse_file
from rag.ingestion.tokens import get_token_counter

log = logging.getLogger(__name__)


class IngestionError(RuntimeError):
    pass


@dataclass
class IngestResult:
    document_id: UUID
    status: str
    chunk_count: int = 0
    error: str | None = None
    warnings: list[str] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)


def chunk_rows(chunks: list[Chunk], sha256: str) -> list[dict]:
    """DB rows for chunks. chunk_key = <doc hash>#p<page>#c<n-th chunk starting on that page>:
    stable across re-ingestion with the same chunking config, unlike the BIGSERIAL id."""
    per_page: Counter[int] = Counter()
    rows = []
    for index, c in enumerate(chunks):
        page = c.page or 0
        rows.append(
            {
                "chunk_index": index,
                "chunk_key": f"{sha256[:12]}#p{page}#c{per_page[page]}",
                "page": c.page,
                "page_end": c.page_end,
                "section": c.section,
                "content": c.text,
                "token_count": c.token_count,
                "metadata": c.metadata,
            }
        )
        per_page[page] += 1
    return rows


def ingest_document(
    document_id: UUID,
    *,
    engine: Engine | None = None,
    embedder: Embedder | None = None,
    settings: Settings | None = None,
) -> IngestResult:
    settings = settings or get_settings()
    engine = engine or get_engine()
    timings: dict[str, float] = {}

    with engine.begin() as conn:
        doc = repo.get_document(conn, document_id)
        if doc is None:
            raise LookupError(f"document {document_id} not found")
        if doc["status"] == "quarantined":
            # "parsing" would make its old chunks searchable again: release or delete it first.
            log.warning("skipped %s: quarantined", document_id)
            return IngestResult(document_id, "quarantined", doc["chunk_count"] or 0)
        released = repo.was_released(doc)
        repo.set_status(conn, document_id, "parsing", error=None)

    try:
        t = time.perf_counter()
        parsed = parse_file(Path(doc["storage_path"]))
        timings["parse_s"] = time.perf_counter() - t

        embedder = embedder or get_embedder(settings.embed_model, settings.embed_batch_size)
        with engine.connect() as conn:
            column_dim = repo.embedding_column_dim(conn)
        if embedder.dim != column_dim:
            raise IngestionError(
                f"embedding model {embedder.model_name} has dim {embedder.dim}, "
                f"the chunks.embedding column has {column_dim}: a migration is needed first"
            )
        counter = get_token_counter(embedder.model_name)
        chunker = get_chunker(
            settings.chunking_strategy,
            counter,
            settings.chunk_max_tokens,
            settings.chunk_overlap_tokens,
            embed_fn=embedder.embed_passages,
        )
        t = time.perf_counter()
        chunks = chunker.chunk(parsed)
        timings["chunk_s"] = time.perf_counter() - t
        if not chunks:
            raise IngestionError("no text chunks produced (empty or image-only document)")

        # Keep a title the uploader typed; replace the file-name default with the real title.
        title = doc["title"]
        if title == Path(doc["filename"]).stem and parsed.title:
            title = parsed.title
        with engine.begin() as conn:
            repo.set_status(
                conn,
                document_id,
                "embedding",
                title=title,
                page_count=parsed.page_count,
                chunking=chunker.describe(),
            )

        t = time.perf_counter()
        vectors = embedder.embed_passages([c.text for c in chunks])
        timings["embed_s"] = time.perf_counter() - t

        t = time.perf_counter()
        with engine.begin() as conn:  # one transaction: old chunks out, new chunks in
            n = repo.replace_chunks(
                conn, document_id, doc["access_group"], chunk_rows(chunks, doc["sha256"]), vectors
            )
            # Prompt-injection tripwire (T3): searchable only after an admin releases it.
            # A release covers this exact file (same sha256), so re-ingesting keeps it.
            findings = [] if released else [f for b in parsed.blocks for f in scan(b.text, b.page)]
            extra = {} if released else {"flags": [asdict(f) for f in findings[:20]]}
            repo.set_status(
                conn,
                document_id,
                "quarantined" if findings else "ready",
                chunk_count=n,
                embed_model=embedder.model_name,
                **extra,
            )
        timings["store_s"] = time.perf_counter() - t
    except Exception as exc:  # background job: record every failure on the document
        error = f"{type(exc).__name__}: {exc}"[:1000]
        log.exception("ingestion failed for %s", document_id)
        with engine.begin() as conn:
            repo.set_status(conn, document_id, "failed", error=error)
        return IngestResult(document_id, "failed", error=error, timings=timings)

    log.info(
        "ingested %s: %d chunks, %s",
        document_id,
        n,
        {k: round(v, 2) for k, v in timings.items()},
    )
    status = "quarantined" if findings else "ready"
    return IngestResult(document_id, status, n, warnings=parsed.warnings, timings=timings)
