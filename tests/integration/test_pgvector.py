"""pgvector works end to end: store vectors, HNSW index, cosine search, access filter.

Uses a TEMP table, so it never touches real data and cleans up when the connection closes.
Run with TEST_DATABASE_URL set (see .env.example) after `alembic upgrade head`.
"""

import os

import pytest
from sqlalchemy import create_engine, text

pytestmark = pytest.mark.postgres


@pytest.fixture
def conn():
    engine = create_engine(os.environ["TEST_DATABASE_URL"])
    with engine.connect() as c:
        c.execute(
            text(
                "CREATE TEMP TABLE t_chunks ("
                " id serial PRIMARY KEY, access_group text NOT NULL, embedding vector(3) NOT NULL)"
            )
        )
        c.execute(text("CREATE INDEX ON t_chunks USING hnsw (embedding vector_cosine_ops)"))
        c.execute(
            text(
                "INSERT INTO t_chunks (access_group, embedding) VALUES"
                " ('hr', '[1,0,0]'), ('hr', '[0.9,0.1,0]'),"
                " ('engineering', '[1,0.05,0]'), ('engineering', '[0,0,1]')"
            )
        )
        yield c
        c.rollback()
    engine.dispose()


def test_extension_installed(conn):
    version = conn.execute(
        text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
    ).scalar_one_or_none()
    assert version is not None, "run `alembic upgrade head` first"


def test_cosine_distance_math(conn):
    # <=> is cosine DISTANCE = 1 - cosine similarity. Orthogonal -> 1, identical -> 0.
    assert conn.execute(text("SELECT '[1,0,0]'::vector <=> '[0,0,1]'")).scalar() == pytest.approx(1)
    assert conn.execute(text("SELECT '[1,0,0]'::vector <=> '[2,0,0]'")).scalar() == pytest.approx(0)


def test_nearest_neighbours_respect_access_filter(conn):
    rows = conn.execute(
        text(
            "SELECT access_group, 1 - (embedding <=> '[1,0,0]') AS score FROM t_chunks"
            " WHERE access_group = ANY(:groups) ORDER BY embedding <=> '[1,0,0]' LIMIT 2"
        ),
        {"groups": ["engineering"]},
    ).all()
    # The two closest vectors overall are HR; an engineer must never see them.
    assert [r.access_group for r in rows] == ["engineering", "engineering"]
    assert rows[0].score > rows[1].score
