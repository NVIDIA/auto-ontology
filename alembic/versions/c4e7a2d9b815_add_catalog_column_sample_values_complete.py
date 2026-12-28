# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""add catalog_column sample_values_complete

Revision ID: c4e7a2d9b815
Revises: 9551aa9edbb4
Create Date: 2026-12-22 11:30:00.000000

"""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "c4e7a2d9b815"
down_revision: str | Sequence[str] | None = "9551aa9edbb4"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column(
        "catalog_column",
        sa.Column("sample_values_complete", sa.Boolean(), nullable=True),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column("catalog_column", "sample_values_complete")
