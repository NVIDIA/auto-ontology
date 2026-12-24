"""add generation column to conversations

Revision ID: a6d8e7f9-1234-5678-9abc-def012345678
Revises: c778a7d94c20
Create Date: 2026-12-23 12:17:00.000000
"""

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision = "a6d8e7f9-1234-5678-9abc-def012345678"
down_revision = "c778a7d94c20"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "conversations",
        sa.Column(
            "generation",
            sa.UUID(),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        schema="frontend",
    )


def downgrade() -> None:
    op.drop_column("conversations", "generation", schema="frontend")
