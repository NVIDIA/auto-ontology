# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Add analysis audit columns and allow tags on schemas.

Revision ID: 41e7d8f64e0c
Revises: 11f763710fd3
Create Date: 2026-12-14 14:05:41.562818

"""

from alembic import op
import sqlalchemy as sa


revision: str = "41e7d8f64e0c"
down_revision: str = "11f763710fd3"
branch_labels: str | tuple[str, ...] | None = None
depends_on: str | tuple[str, ...] | None = None

_ANALYSIS_TABLES = ("custom_analysis", "pql_analysis")
_TAG_TARGET_CHECK = "exactly_one_target"
_TAG_TARGET_BEFORE = (
    "num_nonnulls(term_id, table_id, column_id, column_attribute_id, "
    "sql_attribute_id) = 1"
)
_TAG_TARGET_AFTER = (
    "num_nonnulls(term_id, schema_id, table_id, column_id, "
    "column_attribute_id, sql_attribute_id) = 1"
)


def upgrade() -> None:
    """Add audit columns and schema tag targets."""
    for table in _ANALYSIS_TABLES:
        op.add_column(table, sa.Column("owner_id", sa.Text(), nullable=True))
        op.add_column(
            table, sa.Column("created", sa.DateTime(timezone=True), nullable=True)
        )
        op.add_column(
            table, sa.Column("modified", sa.DateTime(timezone=True), nullable=True)
        )
        op.add_column(table, sa.Column("created_by", sa.Text(), nullable=True))
        op.add_column(table, sa.Column("modified_by", sa.Text(), nullable=True))
        # Set the default only after adding the column so existing rows stay null.
        op.alter_column(table, "created", server_default=sa.text("now()"))

    op.add_column("tag_target", sa.Column("schema_id", sa.Text(), nullable=True))
    op.create_foreign_key(
        op.f("fk_tag_target_schema_id_catalog_schema"),
        "tag_target",
        "catalog_schema",
        ["schema_id"],
        ["id"],
        ondelete="CASCADE",
    )
    op.create_unique_constraint(
        "uq_tag_target_tag_id_schema_id", "tag_target", ["tag_id", "schema_id"]
    )
    op.create_index(
        "ix_tag_target_schema_id", "tag_target", ["schema_id"], unique=False
    )
    op.drop_constraint(_TAG_TARGET_CHECK, "tag_target", type_="check")
    op.create_check_constraint(_TAG_TARGET_CHECK, "tag_target", _TAG_TARGET_AFTER)


def downgrade() -> None:
    """Remove schema tag targets and analysis audit columns."""
    # Schema tags cannot satisfy the original constraint without a schema target.
    op.execute("DELETE FROM tag_target WHERE schema_id IS NOT NULL")
    op.drop_constraint(_TAG_TARGET_CHECK, "tag_target", type_="check")
    op.create_check_constraint(_TAG_TARGET_CHECK, "tag_target", _TAG_TARGET_BEFORE)
    op.drop_index("ix_tag_target_schema_id", table_name="tag_target")
    op.drop_constraint("uq_tag_target_tag_id_schema_id", "tag_target", type_="unique")
    op.drop_constraint(
        op.f("fk_tag_target_schema_id_catalog_schema"), "tag_target", type_="foreignkey"
    )
    op.drop_column("tag_target", "schema_id")

    for table in reversed(_ANALYSIS_TABLES):
        op.drop_column(table, "modified_by")
        op.drop_column(table, "created_by")
        op.drop_column(table, "modified")
        op.drop_column(table, "created")
        op.drop_column(table, "owner_id")
