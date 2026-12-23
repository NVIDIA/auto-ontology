# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""add supplement_note, and 'supplement' as a semantic FK method and SqlAttribute source

supplement_note holds the definitions a Supplement gives for tables and
columns; a SEMANTIC_FK edge a Supplement stated is recorded as method
'supplement', and a SqlAttribute it defined as source 'supplement'.

Revision ID: 7c2e9a41d5b3
Revises: 9551aa9edbb4
Create Date: 2026-12-22 19:30:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "7c2e9a41d5b3"
down_revision: Union[str, Sequence[str], None] = "9551aa9edbb4"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_METHOD_CHECK = "ck_column__semantic_fk_method_value"
_METHODS_BEFORE = (
    "'declared', 'llm_pick', 'value_confirmed', 'value_match', "
    "'meaning_judged', 'extension_key'"
)
_METHODS_AFTER = _METHODS_BEFORE + ", 'supplement'"
_SOURCE_CHECK = "ck_sql_attribute_source_value"
_SOURCES_BEFORE = "'manual', 'sql', 'table', 'bridgeTable'"
_SOURCES_AFTER = _SOURCES_BEFORE + ", 'supplement'"


def _method_check(methods: str) -> None:
    op.drop_constraint(op.f(_METHOD_CHECK), "column__semantic_fk", type_="check")
    op.create_check_constraint(
        op.f(_METHOD_CHECK),
        "column__semantic_fk",
        f"method IS NULL OR method IN ({methods})",
    )


def _source_check(sources: str) -> None:
    op.drop_constraint(op.f(_SOURCE_CHECK), "sql_attribute", type_="check")
    op.create_check_constraint(
        op.f(_SOURCE_CHECK), "sql_attribute", f"source IS NULL OR source IN ({sources})"
    )


def upgrade() -> None:
    """Upgrade schema."""
    _method_check(_METHODS_AFTER)
    _source_check(_SOURCES_AFTER)
    op.create_table(
        "supplement_note",
        sa.Column(
            "id",
            sa.Text(),
            primary_key=True,
            server_default=sa.text("(gen_random_uuid())::text"),
        ),
        sa.Column("prompt_id", sa.Text(), nullable=False),
        sa.Column(
            "table_id",
            sa.Text(),
            sa.ForeignKey("catalog_table.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "column_id",
            sa.Text(),
            sa.ForeignKey("catalog_column.id", ondelete="CASCADE"),
            nullable=True,
        ),
        sa.Column("text", sa.Text(), nullable=False),
    )
    op.create_index("ix_supplement_note_table_id", "supplement_note", ["table_id"])
    op.create_index("ix_supplement_note_prompt_id", "supplement_note", ["prompt_id"])


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index("ix_supplement_note_prompt_id", table_name="supplement_note")
    op.drop_index("ix_supplement_note_table_id", table_name="supplement_note")
    op.drop_table("supplement_note")
    op.execute("DELETE FROM column__semantic_fk WHERE method = 'supplement'")
    _method_check(_METHODS_BEFORE)
    op.execute("UPDATE sql_attribute SET source = 'manual' WHERE source = 'supplement'")
    _source_check(_SOURCES_BEFORE)
    # The notes and FKs are gone, so no database has digested a Supplement any
    # more. The frontend owns the table, which may not exist yet.
    op.execute(
        """
        DO $$
        BEGIN
            IF EXISTS (
                SELECT 1 FROM information_schema.columns
                WHERE table_schema = 'frontend' AND table_name = 'prompts'
                  AND column_name = 'digests'
            ) THEN
                UPDATE frontend.prompts SET digests = '{}'::jsonb;
            END IF;
        END $$
        """
    )
