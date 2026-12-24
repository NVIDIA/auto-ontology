# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record the source database of a SQL query

Revision ID: ef62363e9111
Revises: d81f3c6a2b47
Create Date: 2026-12-24 09:24:43.054304

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "ef62363e9111"
down_revision: Union[str, Sequence[str], None] = "d81f3c6a2b47"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column(
        "sql_query", sa.Column("source_database_name", sa.Text(), nullable=True)
    )
    # A reset can erase catalog links for one or all sources. Reviews survive
    # the reset and identify a source only for the exact SQL reviewed.
    op.execute(
        """
        WITH query_tables AS (
            SELECT sql_query_id, table_id FROM sql_query__table
            UNION
            SELECT qc.sql_query_id, c.table_id
            FROM sql_query__column AS qc
            JOIN catalog_column AS c ON c.id = qc.column_id
        ), evidence AS (
            SELECT qt.sql_query_id, d.name AS database_name
            FROM query_tables AS qt
            JOIN catalog_table AS t ON t.id = qt.table_id
            JOIN catalog_schema AS s ON s.id = t.schema_id
            JOIN catalog_database AS d ON d.id = s.database_id
            UNION ALL
            SELECT link.sql_query_id, review.database_name
            FROM sql_attribute__sql AS link
            JOIN sql_attribute_review AS review ON review.attribute_id = link.attribute_id
            JOIN sql_query AS q ON q.id = link.sql_query_id
            WHERE review.expression = q.sql_full_query
        ), sources AS (
            SELECT sql_query_id, min(database_name) AS database_name
            FROM evidence
            GROUP BY sql_query_id
            HAVING count(DISTINCT database_name) = 1
        )
        UPDATE sql_query AS q
        SET source_database_name = sources.database_name
        FROM sources
        WHERE q.id = sources.sql_query_id
        """
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column("sql_query", "source_database_name")
