"""Semantic (vector) search with pgvector (Phase 3.1).

Quarantined documents (suspected prompt injection, Phase 5.3) are excluded in SQL too.
The access filter is in the SQL WHERE clause, never applied after retrieval (spec section 7):
post-filtering returns fewer than k rows when the nearest chunks are forbidden, and leaks
information through counts.

Filtered HNSW. An HNSW scan visits about ef_search candidates and the WHERE clause is applied to
those, so a selective filter can leave fewer than k rows. Two settings fix that (pgvector 0.8+):
  - hnsw.ef_search (default 40): a wider beam, better recall, a little slower.
  - hnsw.iterative_scan = relaxed_order: keep scanning until k rows pass the filter. Results
    may come back slightly out of distance order, so the outer query sorts them again over a
    MATERIALIZED CTE, as the pgvector docs recommend.
Both are set with set_config(..., is_local => true): they last only for the current transaction,
so a pooled connection is never left with them. Measured in docs/retrieval.md.
"""

from dataclasses import dataclass, field

import numpy as np
from sqlalchemy import Connection, text

SEMANTIC_SQL = text(
    """
    WITH nn AS MATERIALIZED (
        SELECT c.id, c.embedding <=> CAST(:qvec AS vector) AS distance
        FROM chunks c
        WHERE c.access_group = ANY(:groups)
          AND NOT EXISTS (SELECT 1 FROM documents q
                          WHERE q.id = c.document_id AND q.status = 'quarantined')
        ORDER BY distance
        LIMIT :k
    )
    SELECT c.id, c.document_id, d.filename, d.title, c.page, c.section, c.content,
           1 - nn.distance AS score
    FROM nn
    JOIN chunks c ON c.id = nn.id
    JOIN documents d ON d.id = c.document_id
    ORDER BY nn.distance, c.id
    """
)


@dataclass
class SearchHit:
    chunk_id: int
    document_id: str
    filename: str
    title: str
    page: int | None
    section: str | None
    content: str
    score: float
    # Per-stage scores and ranks ("semantic", "keyword", "rrf", "rerank"), for debugging and eval.
    scores: dict[str, float] = field(default_factory=dict)


def vector_literal(vec: np.ndarray) -> str:
    return "[" + ",".join(f"{x:.7g}" for x in vec.tolist()) + "]"


def hits_from_rows(rows, stage: str) -> list[SearchHit]:
    hits = []
    for r in rows:
        score = float(r["score"])
        hits.append(
            SearchHit(
                chunk_id=r["id"],
                document_id=str(r["document_id"]),
                filename=r["filename"],
                title=r["title"],
                page=r["page"],
                section=r["section"],
                content=r["content"],
                score=score,
                scores={stage: score},
            )
        )
    return hits


def configure_hnsw(conn: Connection, ef_search: int, iterative_scan: str) -> None:
    """Transaction-local HNSW settings (see module docstring)."""
    conn.execute(
        text(
            "SELECT set_config('hnsw.ef_search', :ef, true),"
            " set_config('hnsw.iterative_scan', :it, true)"
        ),
        {"ef": str(ef_search), "it": iterative_scan},
    )


def semantic_search(
    conn: Connection,
    query_vector: np.ndarray,
    groups: list[str],
    k: int = 10,
    ef_search: int = 100,
    iterative_scan: str = "relaxed_order",
) -> list[SearchHit]:
    configure_hnsw(conn, ef_search, iterative_scan)
    rows = conn.execute(
        SEMANTIC_SQL, {"qvec": vector_literal(query_vector), "groups": groups, "k": k}
    ).mappings()
    return hits_from_rows(rows, "semantic")
