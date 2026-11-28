# SPDX-FileCopyrightText: Copyright (c) 2026, souljoy
# SPDX-License-Identifier: Apache-2.0

"""Add optional creation provenance to column attributes.

Revision ID: 59ca7e1b4f20
Revises: e7a3d5c19f42
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "59ca7e1b4f20"
down_revision: Union[str, Sequence[str], None] = "e7a3d5c19f42"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("column_attribute", sa.Column("compile_run_id", sa.BigInteger()))
    op.add_column("column_attribute", sa.Column("generation_method", sa.Text()))
    op.add_column("column_attribute", sa.Column("model", sa.Text()))
    op.create_foreign_key(
        op.f("fk_column_attribute_compile_run_id_semantic_compilation_history"),
        "column_attribute",
        "semantic_compilation_history",
        ["compile_run_id"],
        ["id"],
        ondelete="SET NULL",
    )
    op.create_check_constraint(
        op.f("ck_column_attribute_generation_method_value"),
        "column_attribute",
        "generation_method IN ('llm', 'fallback', 'import', 'manual')",
    )


def downgrade() -> None:
    op.drop_constraint(
        op.f("ck_column_attribute_generation_method_value"),
        "column_attribute",
        type_="check",
    )
    op.drop_constraint(
        op.f("fk_column_attribute_compile_run_id_semantic_compilation_history"),
        "column_attribute",
        type_="foreignkey",
    )
    op.drop_column("column_attribute", "model")
    op.drop_column("column_attribute", "generation_method")
    op.drop_column("column_attribute", "compile_run_id")
