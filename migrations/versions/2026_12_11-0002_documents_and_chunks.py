"""documents and chunks: the heart of the system.

Differences from the spec's sketch, and why:
- UNIQUE (sha256, access_group) instead of UNIQUE (sha256): with a global unique key, uploading
  a file to "engineering" would reveal whether the same file already exists in "hr" (threat T2).
- owner_id has no foreign key yet: the users table arrives in Phase 5, which adds the FK.
- chunks.chunk_key: a stable ID (document hash + page + position) for golden-set references,
  since BIGSERIAL ids change on every re-ingestion.
- tsv also indexes the section path, so "parental leave contractors" matches a chunk under the
  heading "Contractors" even if the body only says "they".

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-11
"""

from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE documents (
            id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            title         TEXT NOT NULL,
            filename      TEXT NOT NULL,
            content_type  TEXT NOT NULL CHECK (content_type IN ('pdf', 'docx')),
            size_bytes    BIGINT NOT NULL,
            sha256        TEXT NOT NULL,
            storage_path  TEXT NOT NULL,
            access_group  TEXT NOT NULL,
            owner_id      UUID,
            status        TEXT NOT NULL DEFAULT 'queued'
                          CHECK (status IN ('queued', 'parsing', 'embedding', 'ready', 'failed')),
            error         TEXT,
            page_count    INT,
            chunk_count   INT,
            chunking      TEXT NOT NULL,
            embed_model   TEXT NOT NULL,
            created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE (sha256, access_group)
        )
        """
    )
    op.execute("CREATE INDEX documents_access_group_idx ON documents (access_group)")
    op.execute("CREATE INDEX documents_status_idx ON documents (status)")

    op.execute(
        """
        CREATE TABLE chunks (
            id            BIGSERIAL PRIMARY KEY,
            document_id   UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            access_group  TEXT NOT NULL,
            chunk_index   INT NOT NULL,
            chunk_key     TEXT NOT NULL,
            page          INT,
            page_end      INT,
            section       TEXT,
            content       TEXT NOT NULL,
            token_count   INT NOT NULL,
            metadata      JSONB NOT NULL DEFAULT '{}',
            embedding     vector(384) NOT NULL,
            tsv           tsvector GENERATED ALWAYS AS (
                              to_tsvector('english', coalesce(section, '') || ' ' || content)
                          ) STORED,
            UNIQUE (document_id, chunk_index)
        )
        """
    )
    # HNSW defaults (m=16, ef_construction=64) are a good start; tuned in Phase 3.1.
    op.execute(
        "CREATE INDEX chunks_embedding_hnsw_idx ON chunks USING hnsw (embedding vector_cosine_ops)"
    )
    op.execute("CREATE INDEX chunks_tsv_idx ON chunks USING gin (tsv)")
    op.execute("CREATE INDEX chunks_access_group_idx ON chunks (access_group)")
    op.execute("CREATE INDEX chunks_chunk_key_idx ON chunks (chunk_key)")


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS chunks")
    op.execute("DROP TABLE IF EXISTS documents")
