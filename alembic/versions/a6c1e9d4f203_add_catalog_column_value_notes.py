# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Add catalog_column.value_notes

Revision ID: a6c1e9d4f203
Revises: 4e8b1f0c6a27
Create Date: 2026-12-29 13:00:00.000000

"""

import sqlalchemy as sa

from alembic import op

revision: str = "a6c1e9d4f203"
down_revision: str = "4e8b1f0c6a27"
branch_labels: str | tuple[str, ...] | None = None
depends_on: str | tuple[str, ...] | None = None


def upgrade() -> None:
    """Add the column; it fills on the next compile."""
    op.add_column("catalog_column", sa.Column("value_notes", sa.Text(), nullable=True))


def downgrade() -> None:
    """Drop the column."""
    op.drop_column("catalog_column", "value_notes")
