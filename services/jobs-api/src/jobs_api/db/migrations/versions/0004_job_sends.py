"""When and how many times each Job's step was sent, to find the Jobs left unanswered

Revision ID: 0004
Revises: 0003
"""

import sqlalchemy as sa
from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("jobs", sa.Column("sent_at", sa.DateTime(timezone=True)))
    op.add_column(
        "jobs", sa.Column("sends", sa.Integer, nullable=False, server_default="0")
    )
    # A Job already stuck in flight is found by the first check after this revision.
    op.execute(
        "UPDATE jobs SET sent_at = created_at, sends = 1 WHERE state = 'analyzing'"
    )
    op.create_index("ix_jobs_state_sent_at", "jobs", ["state", "sent_at"])


def downgrade() -> None:
    op.drop_index("ix_jobs_state_sent_at", "jobs")
    op.drop_column("jobs", "sends")
    op.drop_column("jobs", "sent_at")
