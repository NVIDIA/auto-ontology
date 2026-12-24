# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Isolate SQL history by source scope

Revision ID: b9aaeae2cc63
Revises: 6b9a8703f6bd
Create Date: 2026-12-24 11:19:42.278661

"""

from typing import Sequence, Union

from alembic import context, op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "b9aaeae2cc63"
down_revision: Union[str, Sequence[str], None] = "6b9a8703f6bd"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _repair_legacy_artifacts() -> None:
    # The old save path assigned one synthetic execution to new definitions.
    # PostgreSQL now() is constant within the save transaction. A statement
    # already present before the save, including a genuine singleton history,
    # has a different creation timestamp and keeps its counters.
    op.execute(
        """
        WITH owners AS (
            SELECT link.sql_query_id, a.created, a.modified
            FROM custom_analysis__sql AS link
            JOIN custom_analysis AS a ON a.id = link.analysis_id
            UNION ALL
            SELECT link.sql_query_id, a.created, a.modified
            FROM sql_attribute__sql AS link
            JOIN sql_attribute AS a ON a.id = link.attribute_id
        )
        UPDATE sql_query AS q
        SET total_counter = 0, last_query_timestamp = NULL
        WHERE q.total_counter = 1
          AND EXISTS (
              SELECT 1 FROM owners AS o
              WHERE o.sql_query_id = q.id AND q.created IN (o.created, o.modified)
          )
        """
    )
    # The earlier backfill saw only live links. An artifact can have added
    # those links after an unrelated source first recorded this statement.
    op.execute(
        """
        UPDATE sql_query AS q
        SET source_database_name = NULL, source_ambiguous = TRUE
        WHERE (q.total_counter > 0 OR q.last_query_timestamp IS NOT NULL)
               AND (EXISTS (SELECT 1 FROM custom_analysis__sql AS x WHERE x.sql_query_id = q.id)
                 OR EXISTS (SELECT 1 FROM sql_attribute__sql AS x WHERE x.sql_query_id = q.id))
        """
    )


def upgrade() -> None:
    """Stop older writers before replacing their text-only conflict target."""
    op.add_column(
        "sql_query",
        sa.Column(
            "history_scope", sa.Text(), server_default=sa.text("''"), nullable=False
        ),
    )
    op.add_column(
        "sql_query",
        sa.Column(
            "source_ambiguous",
            sa.Boolean(),
            server_default=sa.text("false"),
            nullable=False,
        ),
    )
    # Saves from ef62363e9111 onwards start at zero. In those catalogs a
    # count of one on a definition can be a real, later history sighting.
    starting_heads = context.config.attributes.get("starting_heads")
    if starting_heads and not {"ef62363e9111", "6b9a8703f6bd"}.intersection(
        starting_heads
    ):
        _repair_legacy_artifacts()
    op.execute(
        "UPDATE sql_query SET source_ambiguous = TRUE WHERE source_database_name IS NULL"
    )
    op.drop_index(op.f("uq_sql_query_text_md5"), table_name="sql_query")
    op.create_index(
        "uq_sql_query_text_scope",
        "sql_query",
        [sa.literal_column("md5(sql_full_query)"), "history_scope"],
        unique=True,
    )


def downgrade() -> None:
    """Refuse to merge independent histories into a single statement."""
    op.execute("LOCK TABLE sql_query IN ACCESS EXCLUSIVE MODE")
    op.execute(
        """
        DO $$
        BEGIN
            IF EXISTS (
                SELECT 1 FROM sql_query
                GROUP BY md5(sql_full_query)
                HAVING count(*) > 1
            ) THEN
                RAISE EXCEPTION 'Cannot downgrade SQL history with multiple scopes '
                                'for the same statement. Restore the pre-upgrade backup.';
            END IF;
        END $$
        """
    )
    op.drop_index("uq_sql_query_text_scope", table_name="sql_query")
    op.create_index(
        op.f("uq_sql_query_text_md5"),
        "sql_query",
        [sa.literal_column("md5(sql_full_query)")],
        unique=True,
    )
    op.drop_column("sql_query", "source_ambiguous")
    op.drop_column("sql_query", "history_scope")
