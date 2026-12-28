# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""add column__semantic_fk.target_column_id

Revision ID: a7c3e91f2d58
Revises: d81f3c6a2b47
Create Date: 2026-12-28 12:00:00.000000

"""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "a7c3e91f2d58"
down_revision: str | Sequence[str] | None = "d81f3c6a2b47"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# An inferred edge whose attribute has one owner joins to that column today,
# so pinning it changes no join; it only stops a later owner from taking it.
# Edges with no method may be imports, and shared attributes do not say which
# owner was checked: both stay NULL and join through every owner, as before.
BACKFILL = """
UPDATE column__semantic_fk AS edge
SET target_column_id = (
    SELECT owner.column_id FROM column__has_attribute AS owner
    WHERE owner.attribute_id = edge.attribute_id
)
WHERE edge.target_column_id IS NULL
  AND edge.method IN (
    'value_confirmed', 'value_match', 'meaning_judged', 'llm_pick', 'extension_key'
  )
  AND (
    SELECT count(*) FROM column__has_attribute AS owner
    WHERE owner.attribute_id = edge.attribute_id
  ) = 1
"""


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column(
        "column__semantic_fk",
        sa.Column("target_column_id", sa.Text(), nullable=True),
    )
    op.create_foreign_key(
        op.f("fk_column__semantic_fk_target_column_id_catalog_column"),
        "column__semantic_fk",
        "catalog_column",
        ["target_column_id"],
        ["id"],
        ondelete="CASCADE",
    )
    op.execute(BACKFILL)


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_constraint(
        op.f("fk_column__semantic_fk_target_column_id_catalog_column"),
        "column__semantic_fk",
        type_="foreignkey",
    )
    op.drop_column("column__semantic_fk", "target_column_id")
