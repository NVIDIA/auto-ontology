# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""add supplement_sql_attribute

Which SqlAttributes a Supplement's digest wrote, per database, so a digest of
an edited or deleted Supplement removes them.

Revision ID: 4e8b1f0c6a27
Revises: 7c2e9a41d5b3
Create Date: 2026-12-23 21:00:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "4e8b1f0c6a27"
down_revision: Union[str, Sequence[str], None] = "7c2e9a41d5b3"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "supplement_sql_attribute",
        sa.Column("prompt_id", sa.Text(), primary_key=True),
        sa.Column("database_name", sa.Text(), nullable=False),
        sa.Column(
            "attribute_id",
            sa.Text(),
            sa.ForeignKey("sql_attribute.id", ondelete="CASCADE"),
            primary_key=True,
        ),
    )
    op.create_index(
        "ix_supplement_sql_attribute_attribute_id",
        "supplement_sql_attribute",
        ["attribute_id"],
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index(
        "ix_supplement_sql_attribute_attribute_id",
        table_name="supplement_sql_attribute",
    )
    op.drop_table("supplement_sql_attribute")
