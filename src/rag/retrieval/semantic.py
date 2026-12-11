"""Semantic (vector) search with pgvector (Phase 3.1; used as the Phase 2 baseline).

The access filter is in the SQL WHERE clause, never applied after retrieval (spec section 7):
post-filtering returns fewer than k rows when the nearest chunks are forbidden, and leaks
information through counts.
"""

from dataclasses import dataclass

import numpy as np
from sqlalchemy import Connection, text

SEMANTIC_SQL = text(
    """
    SELECT c.id, c.document_id, d.filename, d.title, c.page, c.section, c.content,
           1 - (c.embedding <=> CAST(:qvec AS vector)) AS score
    FROM chunks c
    JOIN documents d ON d.id = c.document_id
    WHERE c.access_group = ANY(:groups)
    ORDER BY c.embedding <=> CAST(:qvec AS vector)
    LIMIT :k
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


def vector_literal(vec: np.ndarray) -> str:
    return "[" + ",".join(f"{x:.7g}" for x in vec.tolist()) + "]"


def semantic_search(
    conn: Connection, query_vector: np.ndarray, groups: list[str], k: int = 10
) -> list[SearchHit]:
    rows = conn.execute(
        SEMANTIC_SQL, {"qvec": vector_literal(query_vector), "groups": groups, "k": k}
    ).mappings()
    return [
        SearchHit(
            chunk_id=r["id"],
            document_id=str(r["document_id"]),
            filename=r["filename"],
            title=r["title"],
            page=r["page"],
            section=r["section"],
            content=r["content"],
            score=float(r["score"]),
        )
        for r in rows
    ]
