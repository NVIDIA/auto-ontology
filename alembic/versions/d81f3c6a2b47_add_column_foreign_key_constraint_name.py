# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""add column__foreign_key_constraint

Revision ID: d81f3c6a2b47
Revises: c4e7a2d9b815
Create Date: 2026-12-23 09:00:00.000000

"""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "d81f3c6a2b47"
down_revision: str | Sequence[str] | None = "c4e7a2d9b815"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "column__foreign_key_constraint",
        sa.Column("source_column_id", sa.Text(), nullable=False),
        sa.Column("target_column_id", sa.Text(), nullable=False),
        sa.Column("constraint_name", sa.Text(), nullable=False),
        sa.PrimaryKeyConstraint(
            "source_column_id", "target_column_id", "constraint_name"
        ),
        sa.ForeignKeyConstraint(
            ["source_column_id", "target_column_id"],
            [
                "column__foreign_key.source_column_id",
                "column__foreign_key.target_column_id",
            ],
            ondelete="CASCADE",
        ),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_table("column__foreign_key_constraint")
