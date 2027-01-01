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
    """Jobs already in flight keep no `sent_at`, like those that a process on the previous
    release puts in flight later: `Lifecycle.resend_unanswered` starts their deadline."""
    op.add_column("jobs", sa.Column("sent_at", sa.DateTime(timezone=True)))
    op.add_column(
        "jobs", sa.Column("sends", sa.Integer, nullable=False, server_default="0")
    )
    op.create_index("ix_jobs_state_sent_at", "jobs", ["state", "sent_at"])


def downgrade() -> None:
    op.drop_index("ix_jobs_state_sent_at", "jobs")
    op.drop_column("jobs", "sends")
    op.drop_column("jobs", "sent_at")
