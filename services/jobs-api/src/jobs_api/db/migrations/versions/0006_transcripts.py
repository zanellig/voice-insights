"""Audio Jobs, and the times and words of a Transcript's Segments

Revision ID: 0006
Revises: 0005
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.alter_column("jobs", "language", nullable=True)
    op.add_column("jobs", sa.Column("audio_uri", sa.String))
    op.add_column("jobs", sa.Column("transcribe_options", JSONB))
    op.add_column("segments", sa.Column("start", sa.Float))
    op.add_column("segments", sa.Column("end", sa.Float))
    op.add_column(
        "segments", sa.Column("words", JSONB, nullable=False, server_default="[]")
    )


def downgrade() -> None:
    """Fails while an audio Job without a Transcript exists, rather than delete it."""
    op.drop_column("segments", "words")
    op.drop_column("segments", "end")
    op.drop_column("segments", "start")
    op.drop_column("jobs", "transcribe_options")
    op.drop_column("jobs", "audio_uri")
    op.alter_column("jobs", "language", nullable=False)
