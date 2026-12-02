# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""add catalog_column_value

The distinct values of the columns profiling read in full, one row per column
and value. ``catalog_column.sample_values`` keeps only a handful per column, so
a question naming a value outside those few left the SQL writer to guess its
spelling; these rows are searched for the question's own words instead.

Revision ID: d1c4a7e92b36
Revises: 8d94b61ac2f0
Create Date: 2026-12-02 12:00:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "d1c4a7e92b36"
down_revision: Union[str, Sequence[str], None] = "8d94b61ac2f0"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "catalog_column_value",
        sa.Column("column_id", sa.Text(), nullable=False),
        sa.Column("value", sa.Text(), nullable=False),
        sa.ForeignKeyConstraint(
            ["column_id"],
            ["catalog_column.id"],
            name=op.f("fk_catalog_column_value_column_id_catalog_column"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint(
            "column_id", "value", name=op.f("pk_catalog_column_value")
        ),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_table("catalog_column_value")
