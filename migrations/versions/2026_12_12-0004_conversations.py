"""conversations and messages: memory for follow-up questions (Phase 4.5) and the answer log.

- A conversation is bound to the access groups it was started with: its history contains
  answers from those groups' documents, so it must never be continued (or read) by a caller
  with different groups. Phase 5 adds the owning user.
- summary + summarized_turns: turns that left the rewrite window are folded into a running
  summary instead of being sent whole.
- messages.meta keeps what is needed to debug an answer: rewritten query, retrieved chunk ids
  and scores, prompt name + hash, models, token usage, per-stage timings.

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-12
"""

from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE conversations (
            id                UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            access_groups     TEXT[] NOT NULL,
            title             TEXT NOT NULL,
            summary           TEXT NOT NULL DEFAULT '',
            summarized_turns  INTEGER NOT NULL DEFAULT 0,
            created_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at        TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """
    )
    op.execute(
        """
        CREATE TABLE messages (
            id               BIGSERIAL PRIMARY KEY,
            conversation_id  UUID NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
            turn             INTEGER NOT NULL,
            role             TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
            content          TEXT NOT NULL,
            verdict          TEXT CHECK (verdict IN ('answer', 'refusal', 'ungrounded', 'fallback')),
            citations        JSONB NOT NULL DEFAULT '[]',
            meta             JSONB NOT NULL DEFAULT '{}',
            created_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE (conversation_id, turn, role)
        )
        """
    )


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS messages")
    op.execute("DROP TABLE IF EXISTS conversations")
