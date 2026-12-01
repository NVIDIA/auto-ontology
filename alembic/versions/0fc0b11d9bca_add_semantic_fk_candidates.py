# SPDX-FileCopyrightText: Copyright (c) 2026, souljoy
# SPDX-License-Identifier: Apache-2.0

"""add semantic fk candidates

Revision ID: 0fc0b11d9bca
Revises: e7a3d5c19f42
Create Date: 2026-11-29 02:29:32.515643

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "0fc0b11d9bca"
down_revision: Union[str, Sequence[str], None] = "8d94b61ac2f0"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "semantic_fk_candidate",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("column_id", sa.Text(), nullable=False),
        sa.Column("run_id", sa.BigInteger(), nullable=False),
        sa.Column("stage", sa.Text(), nullable=False),
        sa.Column("outcome", sa.Text(), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column(
            "measurements", postgresql.JSONB(astext_type=sa.Text()), nullable=False
        ),
        sa.CheckConstraint(
            "outcome IN ('flagged', 'linked', 'rejected', 'not_considered')",
            name=op.f("ck_semantic_fk_candidate_outcome_value"),
        ),
        sa.ForeignKeyConstraint(
            ["column_id"],
            ["catalog_column.id"],
            name=op.f("fk_semantic_fk_candidate_column_id_catalog_column"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["run_id"],
            ["semantic_compilation_history.id"],
            name=op.f("fk_semantic_fk_candidate_run_id_semantic_compilation_history"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_semantic_fk_candidate")),
    )
    op.create_index(
        "ix_semantic_fk_candidate_run_id",
        "semantic_fk_candidate",
        ["run_id"],
        unique=False,
    )
    op.create_index(
        "ix_semantic_fk_candidate_screening_column",
        "semantic_fk_candidate",
        ["column_id"],
        unique=True,
        postgresql_where=sa.text("stage = 'screening'"),
    )
    # ### end Alembic commands ###


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index(
        "ix_semantic_fk_candidate_screening_column",
        table_name="semantic_fk_candidate",
        postgresql_where=sa.text("stage = 'screening'"),
    )
    op.drop_index("ix_semantic_fk_candidate_run_id", table_name="semantic_fk_candidate")
    op.drop_table("semantic_fk_candidate")
    # ### end Alembic commands ###
