"""eval_runs: every evaluation run, so any two configurations can be compared later.

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-11
"""

from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE eval_runs (
            id            BIGSERIAL PRIMARY KEY,
            created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
            name          TEXT NOT NULL,
            dataset       TEXT NOT NULL,          -- file names + item count
            dataset_hash  TEXT NOT NULL,          -- sha256 of the dataset files
            config        JSONB NOT NULL,         -- retriever, k, chunking, embed model, ...
            config_hash   TEXT NOT NULL,
            metrics       JSONB NOT NULL,         -- aggregates, overall and per question type
            per_question  JSONB NOT NULL          -- for finding regressions question by question
        )
        """
    )
    op.execute("CREATE INDEX eval_runs_config_hash_idx ON eval_runs (config_hash)")


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS eval_runs")
