# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Count document attempts

Revision ID: 8d2f5a7c90be
Revises: c4b81d9e6f27
Create Date: 2026-12-28 18:00:00.000000

"""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa


revision: str = "8d2f5a7c90be"
down_revision: str | Sequence[str] | None = "c4b81d9e6f27"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Record how many times a worker took each document."""
    op.add_column(
        "document",
        sa.Column(
            "attempts", sa.Integer(), server_default=sa.text("0"), nullable=False
        ),
    )


def downgrade() -> None:
    """Drop the count."""
    op.drop_column("document", "attempts")
