# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""add owner and edit timestamps to custom and PQL analyses

Revision ID: a7c2e91d4b58
Revises: 41affc225f46
Create Date: 2026-12-13 09:00:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "a7c2e91d4b58"
down_revision: Union[str, Sequence[str], None] = "41affc225f46"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_TABLES = ("custom_analysis", "pql_analysis")


def upgrade() -> None:
    """Upgrade schema.

    ``created`` is added without a default and only then given ``now()``, so
    analyses that already exist stay null rather than claiming the migration
    time (the same order ``f3a91c0e5b27`` used for terms).
    """
    for table in _TABLES:
        op.add_column(table, sa.Column("owner_id", sa.Text(), nullable=True))
        op.add_column(
            table, sa.Column("created", sa.DateTime(timezone=True), nullable=True)
        )
        op.add_column(
            table, sa.Column("modified", sa.DateTime(timezone=True), nullable=True)
        )
        op.add_column(table, sa.Column("created_by", sa.Text(), nullable=True))
        op.add_column(table, sa.Column("modified_by", sa.Text(), nullable=True))
        op.alter_column(table, "created", server_default=sa.text("now()"))


def downgrade() -> None:
    """Downgrade schema."""
    for table in reversed(_TABLES):
        op.drop_column(table, "modified_by")
        op.drop_column(table, "created_by")
        op.drop_column(table, "modified")
        op.drop_column(table, "created")
        op.drop_column(table, "owner_id")
