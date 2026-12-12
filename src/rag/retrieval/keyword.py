"""Keyword search with Postgres full-text search (Phase 3.2).

chunks.tsv is a generated column: to_tsvector('english', section || ' ' || content), with a GIN
index. Two ways to turn a question into a tsquery:

  - "or": every lexeme of the question, OR-ed: 'contractor' | 'elig' | 'parent' | 'leav'.
    Questions are sentences, not search-engine queries; requiring every word (AND) misses
    chunks that use a synonym for one of them. The ranking puts chunks matching more of the
    terms, more often, first. This is the default.
  - "and": websearch_to_tsquery, as a search box would: all words required, "quoted phrases"
    and -exclusions honoured. High precision, often zero rows for a natural-language question.

Ranking: ts_rank(tsv, query, 1), term frequency divided by 1 + log(chunk length). Measured on
the golden set (docs/retrieval.md) against ts_rank_cd (cover density) and other normalisations:
with OR queries, ts_rank_cd favours long chunks full of common question words (keyword-only
Recall@5 0.57 vs 0.84 here), and fusing that weak list dragged hybrid below semantic alone.

Stop words are dropped by the 'english' configuration in both cases; a question made only of stop
words returns no rows. The access filter is in the WHERE clause, as in semantic search.
"""

from typing import Literal

from sqlalchemy import Connection, text

from rag.retrieval.semantic import SearchHit, hits_from_rows

KeywordOperator = Literal["or", "and"]

_TSQUERY = {
    # unnest(tsvector) yields one row per distinct lexeme; quote_literal makes each one a
    # tsquery operand whatever characters it holds. No lexemes -> NULL -> no rows.
    "or": "(SELECT CAST(string_agg(quote_literal(lexeme), ' | ') AS tsquery)"
    " FROM unnest(to_tsvector('english', :query)))",
    "and": "websearch_to_tsquery('english', :query)",
}

_SQL = """
    WITH q AS (SELECT {tsquery} AS tsq)
    SELECT c.id, c.document_id, d.filename, d.title, c.page, c.section, c.content,
           ts_rank(c.tsv, q.tsq, 1) AS score
    FROM chunks c
    JOIN documents d ON d.id = c.document_id
    CROSS JOIN q
    WHERE c.access_group = ANY(:groups) AND c.tsv @@ q.tsq AND d.status <> 'quarantined'
    ORDER BY score DESC, c.id
    LIMIT :k
"""

KEYWORD_SQL = {op: text(_SQL.format(tsquery=tsq)) for op, tsq in _TSQUERY.items()}


def keyword_search(
    conn: Connection,
    query: str,
    groups: list[str],
    k: int = 10,
    operator: KeywordOperator = "or",
) -> list[SearchHit]:
    rows = conn.execute(
        KEYWORD_SQL[operator], {"query": query, "groups": groups, "k": k}
    ).mappings()
    return hits_from_rows(rows, "keyword")
