# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Add conversation digest levels

Revision ID: c7e2a4d9f310
Revises: b3d1e5f7a902
Create Date: 2026-12-14 15:00:00.000000

"""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa


revision: str = "c7e2a4d9f310"
down_revision: str | Sequence[str] | None = "b3d1e5f7a902"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Let a note condense the notes below it, over a range of days."""
    op.add_column(
        "conversation_digest",
        sa.Column("level", sa.Integer(), server_default="0", nullable=False),
    )
    op.add_column(
        "conversation_digest",
        sa.Column("until_anchor", sa.Text(), nullable=True),
    )
    op.drop_constraint(
        "uq_conversation_digest_database_conversation_turn",
        "conversation_digest",
        type_="unique",
    )
    op.create_unique_constraint(
        "uq_conversation_digest_database_conversation_level_turn",
        "conversation_digest",
        ["database_id", "conversation_id", "level", "first_turn"],
    )


def downgrade() -> None:
    """Drop the condensed notes and the columns that place them."""
    op.execute("DELETE FROM conversation_digest WHERE level > 0")
    op.drop_constraint(
        "uq_conversation_digest_database_conversation_level_turn",
        "conversation_digest",
        type_="unique",
    )
    op.create_unique_constraint(
        "uq_conversation_digest_database_conversation_turn",
        "conversation_digest",
        ["database_id", "conversation_id", "first_turn"],
    )
    op.drop_column("conversation_digest", "until_anchor")
    op.drop_column("conversation_digest", "level")
