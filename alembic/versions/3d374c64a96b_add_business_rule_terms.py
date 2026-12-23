# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""add business-rule Terms

``term.rule_key`` marks a Term compiled from a business rule and keys it for
recompiles; ``term__column_attribute`` links such a Term to the existing
ColumnAttributes the rule constrains.

Revision ID: 3d374c64a96b
Revises: 9551aa9edbb4
Create Date: 2026-12-16 14:57:28.843424

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "3d374c64a96b"
down_revision: Union[str, Sequence[str], None] = "9551aa9edbb4"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "term__column_attribute",
        sa.Column("term_id", sa.Text(), nullable=False),
        sa.Column("attribute_id", sa.Text(), nullable=False),
        sa.ForeignKeyConstraint(
            ["attribute_id"],
            ["column_attribute.id"],
            name=op.f("fk_term__column_attribute_attribute_id_column_attribute"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["term_id"],
            ["term.id"],
            name=op.f("fk_term__column_attribute_term_id_term"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint(
            "term_id", "attribute_id", name=op.f("pk_term__column_attribute")
        ),
    )
    op.add_column("term", sa.Column("rule_key", sa.Text(), nullable=True))
    op.create_unique_constraint(op.f("uq_term_rule_key"), "term", ["rule_key"])


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_constraint(op.f("uq_term_rule_key"), "term", type_="unique")
    op.drop_column("term", "rule_key")
    op.drop_table("term__column_attribute")
