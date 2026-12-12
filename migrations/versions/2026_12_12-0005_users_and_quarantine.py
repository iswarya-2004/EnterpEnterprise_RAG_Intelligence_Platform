"""users (Phase 5.1), conversation owners (5.2), quarantined documents (5.3).

- users: e-mail (stored lower-case, unique), Argon2 hash, role, access groups. A user's groups
  are read from this table on every request, never from the token: removing someone from a
  group or deactivating them takes effect on their next request.
- conversations.owner_id: a conversation is readable and continuable only by its owner (and only
  while the owner still has exactly the groups it started with).
- documents.status 'quarantined' + documents.flags: a document that looks like it carries a
  prompt injection is held back from search until an admin releases it.

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-12
"""

from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE users (
            id             UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            email          TEXT NOT NULL UNIQUE CHECK (email = lower(email)),
            password_hash  TEXT NOT NULL,
            role           TEXT NOT NULL CHECK (role IN ('viewer', 'editor', 'admin')),
            access_groups  TEXT[] NOT NULL DEFAULT '{}',
            is_active      BOOLEAN NOT NULL DEFAULT true,
            created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at     TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """
    )
    op.execute(
        "ALTER TABLE conversations ADD COLUMN owner_id UUID REFERENCES users(id) ON DELETE CASCADE"
    )
    op.execute("CREATE INDEX conversations_owner_idx ON conversations (owner_id)")
    op.execute("ALTER TABLE documents DROP CONSTRAINT documents_status_check")
    op.execute(
        "ALTER TABLE documents ADD CONSTRAINT documents_status_check CHECK (status IN "
        "('queued', 'parsing', 'embedding', 'ready', 'failed', 'quarantined'))"
    )
    op.execute("ALTER TABLE documents ADD COLUMN flags JSONB NOT NULL DEFAULT '[]'")


def downgrade() -> None:
    op.execute("ALTER TABLE documents DROP COLUMN flags")
    op.execute("UPDATE documents SET status = 'failed' WHERE status = 'quarantined'")
    op.execute("ALTER TABLE documents DROP CONSTRAINT documents_status_check")
    op.execute(
        "ALTER TABLE documents ADD CONSTRAINT documents_status_check CHECK (status IN "
        "('queued', 'parsing', 'embedding', 'ready', 'failed'))"
    )
    op.execute("DROP INDEX IF EXISTS conversations_owner_idx")
    op.execute("ALTER TABLE conversations DROP COLUMN owner_id")
    op.execute("DROP TABLE IF EXISTS users")
