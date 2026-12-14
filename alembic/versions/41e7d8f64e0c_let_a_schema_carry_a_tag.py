# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Let a schema carry a tag

Adds ``tag_target.schema_id`` and widens ``exactly_one_target`` to count it.
Autogenerate does not compare CHECK constraints, so that half is written by
hand.

Revision ID: 41e7d8f64e0c
Revises: d6f62f4256e5
Create Date: 2026-12-14 14:05:41.562818

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "41e7d8f64e0c"
down_revision: Union[str, Sequence[str], None] = "d6f62f4256e5"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_CHECK = "exactly_one_target"
_BEFORE = (
    "num_nonnulls(term_id, table_id, column_id, column_attribute_id, "
    "sql_attribute_id) = 1"
)
_AFTER = (
    "num_nonnulls(term_id, schema_id, table_id, column_id, "
    "column_attribute_id, sql_attribute_id) = 1"
)


def upgrade() -> None:
    """Upgrade schema."""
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
    op.drop_constraint(_CHECK, "tag_target", type_="check")
    op.create_check_constraint(_CHECK, "tag_target", _AFTER)


def downgrade() -> None:
    """Downgrade schema."""
    # Labels on schemas have nowhere to live under the narrower constraint.
    op.execute("DELETE FROM tag_target WHERE schema_id IS NOT NULL")
    op.drop_constraint(_CHECK, "tag_target", type_="check")
    op.create_check_constraint(_CHECK, "tag_target", _BEFORE)
    op.drop_index("ix_tag_target_schema_id", table_name="tag_target")
    op.drop_constraint("uq_tag_target_tag_id_schema_id", "tag_target", type_="unique")
    op.drop_constraint(
        op.f("fk_tag_target_schema_id_catalog_schema"), "tag_target", type_="foreignkey"
    )
    op.drop_column("tag_target", "schema_id")
