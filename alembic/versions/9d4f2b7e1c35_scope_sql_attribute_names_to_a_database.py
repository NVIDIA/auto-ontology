# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""scope sql_attribute names to a database

A SqlAttribute name was unique across the whole instance, so two databases
could not each define their own "Total revenue": the second was refused as a
name conflict. Names are now unique per ``database_name``. A SqlAttribute's
statement (``sql_query``) is kept per database too, so the same text in two
databases no longer shares one row linked to the tables of both.

Existing attributes get the database of the tables their SQL reads, when that
is one database; existing statements keep a NULL database and stay shared.

Revision ID: 9d4f2b7e1c35
Revises: 4e8b1f0c6a27
Create Date: 2026-12-30 15:00:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "9d4f2b7e1c35"
down_revision: Union[str, Sequence[str], None] = "4e8b1f0c6a27"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column("sql_attribute", sa.Column("database_name", sa.Text(), nullable=True))
    op.execute(
        """
        UPDATE sql_attribute AS attr
        SET database_name = owner.database_name
        FROM (
            SELECT link.attribute_id, min(db.name) AS database_name
            FROM sql_attribute__sql AS link
            JOIN sql_query__table AS qt ON qt.sql_query_id = link.sql_query_id
            JOIN catalog_table AS t ON t.id = qt.table_id
            JOIN catalog_schema AS sc ON sc.id = t.schema_id
            JOIN catalog_database AS db ON db.id = sc.database_id
            GROUP BY link.attribute_id
            HAVING count(DISTINCT db.name) = 1
        ) AS owner
        WHERE attr.id = owner.attribute_id
        """
    )
    op.drop_constraint("uq_sql_attribute_name", "sql_attribute", type_="unique")
    op.create_unique_constraint(
        "uq_sql_attribute_name_database",
        "sql_attribute",
        ["name", "database_name"],
        postgresql_nulls_not_distinct=True,
    )

    op.add_column("sql_query", sa.Column("database_name", sa.Text(), nullable=True))
    op.drop_index("uq_sql_query_text_md5", table_name="sql_query")
    op.create_index(
        "uq_sql_query_text_md5_database",
        "sql_query",
        [sa.text("md5(sql_full_query)"), sa.text("database_name")],
        unique=True,
        postgresql_nulls_not_distinct=True,
    )


def downgrade() -> None:
    """Downgrade schema.

    Fails while two SqlAttributes share a name, or two statements their text:
    the old constraints cannot hold them.
    """
    op.execute(
        """
        DO $$
        BEGIN
            IF EXISTS (
                SELECT 1 FROM sql_attribute GROUP BY name HAVING count(*) > 1
            ) THEN
                RAISE EXCEPTION 'Cannot downgrade: several SqlAttributes share a '
                    'name across databases; rename or delete all but one first';
            END IF;
            IF EXISTS (
                SELECT 1 FROM sql_query GROUP BY md5(sql_full_query)
                HAVING count(*) > 1
            ) THEN
                RAISE EXCEPTION 'Cannot downgrade: one SQL text is stored once per '
                    'database; delete the per-database SqlAttributes first';
            END IF;
        END $$
        """
    )
    op.drop_index("uq_sql_query_text_md5_database", table_name="sql_query")
    op.create_index(
        "uq_sql_query_text_md5",
        "sql_query",
        [sa.text("md5(sql_full_query)")],
        unique=True,
    )
    op.drop_column("sql_query", "database_name")

    op.drop_constraint(
        "uq_sql_attribute_name_database", "sql_attribute", type_="unique"
    )
    op.create_unique_constraint("uq_sql_attribute_name", "sql_attribute", ["name"])
    op.drop_column("sql_attribute", "database_name")
