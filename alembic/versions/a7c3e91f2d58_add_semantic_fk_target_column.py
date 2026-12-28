# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""add column__semantic_fk.target_column_id

Revision ID: a7c3e91f2d58
Revises: d81f3c6a2b47
Create Date: 2026-12-28 12:00:00.000000

"""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "a7c3e91f2d58"
down_revision: str | Sequence[str] | None = "d81f3c6a2b47"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column(
        "column__semantic_fk",
        sa.Column("target_column_id", sa.Text(), nullable=True),
    )
    op.create_foreign_key(
        op.f("fk_column__semantic_fk_target_column_id_catalog_column"),
        "column__semantic_fk",
        "catalog_column",
        ["target_column_id"],
        ["id"],
        ondelete="CASCADE",
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_constraint(
        op.f("fk_column__semantic_fk_target_column_id_catalog_column"),
        "column__semantic_fk",
        type_="foreignkey",
    )
    op.drop_column("column__semantic_fk", "target_column_id")
