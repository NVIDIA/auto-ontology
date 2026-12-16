# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""add semantic fk review

Revision ID: 56c2f2a8e15e
Revises: ff46ad809f9d
Create Date: 2026-12-09

"""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "56c2f2a8e15e"
down_revision: str | Sequence[str] | None = "ff46ad809f9d"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_METHOD_CHECK = (
    "method IS NULL OR method IN "
    "('declared', 'llm_pick', 'value_confirmed', 'value_match', "
    "'meaning_judged', 'extension_key', 'reviewed')"
)


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column(
        "column__semantic_fk", sa.Column("reviewed_by", sa.Text(), nullable=True)
    )
    op.add_column(
        "column__semantic_fk",
        sa.Column("reviewed_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.drop_constraint(
        op.f("ck_column__semantic_fk_method_value"),
        "column__semantic_fk",
        type_="check",
    )
    op.create_check_constraint(
        op.f("ck_column__semantic_fk_method_value"),
        "column__semantic_fk",
        _METHOD_CHECK,
    )
    op.add_column(
        "column_attribute",
        sa.Column(
            "embedding_repair_pending",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("false"),
        ),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_constraint(
        op.f("ck_column__semantic_fk_method_value"),
        "column__semantic_fk",
        type_="check",
    )
    # A reviewed edge has no legacy method: convert it before the old
    # constraint returns, or the constraint rejects the row. The edge and
    # its measured evidence survive; only the review itself goes away with
    # the review columns below.
    op.execute("UPDATE column__semantic_fk SET method = NULL WHERE method = 'reviewed'")
    op.create_check_constraint(
        op.f("ck_column__semantic_fk_method_value"),
        "column__semantic_fk",
        "method IS NULL OR method IN "
        "('declared', 'llm_pick', 'value_confirmed', 'value_match', "
        "'meaning_judged', 'extension_key')",
    )
    op.drop_column("column__semantic_fk", "reviewed_at")
    op.drop_column("column__semantic_fk", "reviewed_by")
    op.drop_column("column_attribute", "embedding_repair_pending")
