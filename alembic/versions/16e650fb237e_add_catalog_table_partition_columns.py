# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""add catalog_table partition_columns

Revision ID: 16e650fb237e
Revises: b3d1e5f7a902
Create Date: 2026-12-07 12:00:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = "16e650fb237e"
down_revision: Union[str, Sequence[str], None] = "b3d1e5f7a902"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column(
        "catalog_table",
        sa.Column("partition_columns", sa.ARRAY(sa.Text()), nullable=True),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column("catalog_table", "partition_columns")
