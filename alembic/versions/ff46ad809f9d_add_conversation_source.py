# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Add conversation source

Revision ID: ff46ad809f9d
Revises: 41e7d8f64e0c
Create Date: 2026-12-13 12:00:00.000000

"""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa


revision: str = "ff46ad809f9d"
down_revision: str | Sequence[str] | None = "41e7d8f64e0c"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Record the format every turn was read from.

    Every turn stored before this was read as ``chat``: BEAM and app uploads
    were the only writers. No server default is kept after the backfill, so a
    writer that does not say where a transcript came from fails instead of
    being recorded as chat.
    """
    op.add_column("conversation", sa.Column("source", sa.Text(), nullable=True))
    op.execute("UPDATE conversation SET source = 'chat'")
    op.alter_column("conversation", "source", nullable=False)


def downgrade() -> None:
    """Drop the source column."""
    op.drop_column("conversation", "source")
