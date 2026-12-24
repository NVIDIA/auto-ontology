# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Retain history for SQL without an unambiguous source

Revision ID: 6b9a8703f6bd
Revises: ef62363e9111
Create Date: 2026-12-24 10:41:19.947236

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "6b9a8703f6bd"
down_revision: Union[str, Sequence[str], None] = "ef62363e9111"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "sql_query__deferred_usage",
        sa.Column("sql_query_id", sa.Text(), nullable=False),
        sa.Column("database_name", sa.Text(), nullable=False),
        sa.Column("total_counter", sa.Integer(), nullable=False),
        sa.Column("last_query_timestamp", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(
            ["sql_query_id"],
            ["sql_query.id"],
            name=op.f("fk_sql_query__deferred_usage_sql_query_id_sql_query"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint(
            "sql_query_id", "database_name", name=op.f("pk_sql_query__deferred_usage")
        ),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_table("sql_query__deferred_usage")
