# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Add conversation digest

Revision ID: b3d1e5f7a902
Revises: ff46ad809f9d
Create Date: 2026-12-14 11:00:00.000000

"""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa


revision: str = "b3d1e5f7a902"
down_revision: str | Sequence[str] | None = "ff46ad809f9d"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create the table of dated notes on spans of a transcript.

    A note at ``level`` 0 is on turns; one above condenses the notes of the
    level below, over ``time_anchor`` through ``until_anchor``.
    """
    op.create_table(
        "conversation_digest",
        sa.Column(
            "id",
            sa.Text(),
            server_default=sa.text("(gen_random_uuid())::text"),
            nullable=False,
        ),
        sa.Column("database_id", sa.Text(), nullable=False),
        sa.Column("conversation_id", sa.Text(), nullable=False),
        sa.Column("session_index", sa.Integer(), nullable=True),
        sa.Column("first_turn", sa.Integer(), nullable=False),
        sa.Column("last_turn", sa.Integer(), nullable=False),
        sa.Column("time_anchor", sa.Text(), nullable=True),
        sa.Column("until_anchor", sa.Text(), nullable=True),
        sa.Column("level", sa.Integer(), server_default="0", nullable=False),
        sa.Column("note", sa.Text(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["database_id"],
            ["catalog_database.id"],
            name=op.f("fk_conversation_digest_database_id_catalog_database"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_conversation_digest")),
        sa.UniqueConstraint(
            "database_id",
            "conversation_id",
            "level",
            "first_turn",
            name="uq_conversation_digest_database_conversation_level_turn",
        ),
    )


def downgrade() -> None:
    """Drop the digest table."""
    op.drop_table("conversation_digest")
