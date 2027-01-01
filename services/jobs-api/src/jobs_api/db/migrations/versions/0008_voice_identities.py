"""The identity a Tenant gives a Voice, and whether its policy allows one

Revision ID: 0008
Revises: 0007
"""

import sqlalchemy as sa
from alembic import op

revision = "0008"
down_revision = "0007"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "tenants",
        sa.Column(
            "identities_allowed",
            sa.Boolean,
            nullable=False,
            server_default=sa.false(),
        ),
    )
    op.create_table(
        "voice_identities",
        sa.Column("voice_id", sa.Uuid, primary_key=True),
        sa.Column("tenant_id", sa.String, nullable=False),
        sa.Column("identity", sa.Text, nullable=False),
        sa.ForeignKeyConstraint(
            ["tenant_id", "voice_id"], ["voices.tenant_id", "voices.id"]
        ),
    )


def downgrade() -> None:
    """Deletes every identity."""
    op.drop_table("voice_identities")
    op.drop_column("tenants", "identities_allowed")
