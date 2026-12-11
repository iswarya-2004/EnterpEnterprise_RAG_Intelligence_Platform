"""Enable the pgvector extension.

Tables (users, documents, chunks, ...) arrive with the phases that use them: documents and
chunks in Phase 1, users and groups in Phase 5. Each migration is small and reviewable.

Revision ID: 0001
Revises:
Create Date: 2026-12-11
"""

from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    # The pgvector/pgvector image ships the extension; it still has to be created per database.
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")


def downgrade() -> None:
    op.execute("DROP EXTENSION IF EXISTS vector")
