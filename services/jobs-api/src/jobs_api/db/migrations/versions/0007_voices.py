"""Voices, their embeddings, and the Voice of each Speaker

Revision ID: 0007
Revises: 0006
"""

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import VECTOR

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None


def _voice_of_its_tenant() -> sa.ForeignKeyConstraint:
    return sa.ForeignKeyConstraint(
        ["tenant_id", "voice_id"], ["voices.tenant_id", "voices.id"]
    )


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.create_table(
        "voices",
        sa.Column("id", sa.Uuid, primary_key=True),
        sa.Column("tenant_id", sa.String, nullable=False),
        sa.UniqueConstraint("tenant_id", "id"),
    )
    op.create_table(
        "voice_embeddings",
        sa.Column("id", sa.BigInteger, sa.Identity(), primary_key=True),
        sa.Column("tenant_id", sa.String, nullable=False),
        sa.Column("voice_id", sa.Uuid, nullable=False),
        sa.Column("embedding", VECTOR(256), nullable=False),
        _voice_of_its_tenant(),
    )
    op.create_index(
        "ix_voice_embeddings_voice", "voice_embeddings", ["tenant_id", "voice_id"]
    )
    op.create_index(
        "ix_voice_embeddings_nearest",
        "voice_embeddings",
        ["embedding"],
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )
    op.create_table(
        "speaker_voices",
        sa.Column("job_id", sa.Uuid, sa.ForeignKey("jobs.id"), primary_key=True),
        sa.Column("speaker", sa.String, primary_key=True),
        sa.Column("tenant_id", sa.String, nullable=False),
        sa.Column("voice_id", sa.Uuid, nullable=False),
        sa.Column("similarity", sa.Float),
        _voice_of_its_tenant(),
    )


def downgrade() -> None:
    """Deletes every Voice. The extension stays: this database may use it elsewhere."""
    op.drop_table("speaker_voices")
    op.drop_table("voice_embeddings")
    op.drop_table("voices")
