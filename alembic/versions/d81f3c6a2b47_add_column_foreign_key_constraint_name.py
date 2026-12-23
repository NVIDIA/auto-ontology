# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""add column__foreign_key constraint_name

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
    op.add_column(
        "column__foreign_key",
        sa.Column("constraint_name", sa.Text(), nullable=True),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column("column__foreign_key", "constraint_name")
