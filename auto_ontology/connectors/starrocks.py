# SPDX-FileCopyrightText: Copyright (c) 2026, xiaochen.zhou
# SPDX-License-Identifier: Apache-2.0

"""StarRocks over the Frontend's MySQL protocol, scoped to one database."""

from __future__ import annotations

import math
from typing import Any

import mysql.connector
import pandas as pd

from auto_ontology.catalog.constants import TableTypes
from auto_ontology.connectors.connection_string_factory import DEFAULT_STARROCKS_PORT
from auto_ontology.connectors.mysql import MySQLDatabase


class StarRocksDatabase(MySQLDatabase):
    """Use StarRocks SQL and metadata with the existing MySQL wire driver."""

    _engine = "StarRocks"
    _default_port = DEFAULT_STARROCKS_PORT
    # The FE accepts SET TRANSACTION READ ONLY but does not enforce it.
    supports_read_only = False

    @property
    def dialect(self) -> str:
        return "starrocks"

    def _set_statement_timeout(self, cursor: Any, timeout_s: float) -> None:
        # MySQL's max_execution_time is accepted but ignored by StarRocks.
        cursor.execute(
            "SET SESSION query_timeout = %s", (max(1, math.ceil(timeout_s)),)
        )

    def _is_statement_timeout(self, exc: mysql.connector.Error) -> bool:
        # A coordinator cancellation can surface the FE's ERR_TIMEOUT text
        # under a generic MySQL error code.
        return exc.errno == 5024 or "Query reached its timeout of " in (exc.msg or "")

    def get_tables(self) -> pd.DataFrame:
        # Simple database predicates let the FE answer tables and views
        # directly. Both regular and asynchronous materialized views report
        # VIEW, but only the latter have a StarRocks storage engine.
        tables = self.execute(
            """
            SELECT TABLE_SCHEMA AS table_schema, TABLE_NAME AS table_name,
                   TABLE_TYPE AS table_type, ENGINE AS engine,
                   NULLIF(TABLE_COMMENT, '') AS description
            FROM information_schema.tables
            WHERE TABLE_SCHEMA = DATABASE()
            """
        )
        materialized = (tables["table_type"] == "VIEW") & (
            tables.pop("engine") == "StarRocks"
        )
        tables["table_type"] = tables["table_type"].map(
            {"BASE TABLE": TableTypes.BASE_TABLE, "VIEW": TableTypes.VIEW}
        )
        tables.loc[materialized, "table_type"] = TableTypes.MATERIALIZED_VIEW
        return tables.dropna(subset=["table_type"])

    def get_views(self) -> pd.DataFrame:
        return self.execute(
            """
            SELECT TABLE_SCHEMA AS table_schema, TABLE_NAME AS table_name,
                   VIEW_DEFINITION AS view_definition
            FROM information_schema.views
            WHERE TABLE_SCHEMA = DATABASE()
            """
        )

    def get_columns(self) -> pd.DataFrame:
        columns = self.execute(
            """
            SELECT TABLE_SCHEMA AS table_schema, TABLE_NAME AS table_name,
                   COLUMN_NAME AS column_name, DATA_TYPE AS data_type,
                   IS_NULLABLE AS is_nullable, ORDINAL_POSITION AS ordinal_position,
                   NULLIF(COLUMN_COMMENT, '') AS description
            FROM information_schema.columns
            WHERE TABLE_SCHEMA = DATABASE()
            ORDER BY TABLE_SCHEMA, TABLE_NAME, ORDINAL_POSITION
            """
        )
        columns["is_nullable"] = columns["is_nullable"].map({"YES": True, "NO": False})
        return columns

    def get_pks(self) -> pd.DataFrame:
        # tables_config.PRIMARY_KEY also lists Unique Key columns. COLUMN_KEY
        # distinguishes the four native models (PRI, UNI, DUP, AGG).
        return self.execute(
            """
            SELECT TABLE_SCHEMA AS table_schema, TABLE_NAME AS table_name,
                   COLUMN_NAME AS column_name, ORDINAL_POSITION AS ordinal_position
            FROM information_schema.columns
            WHERE TABLE_SCHEMA = DATABASE() AND COLUMN_KEY = 'PRI'
            ORDER BY TABLE_SCHEMA, TABLE_NAME, ORDINAL_POSITION
            """
        )

    def get_partition_columns(self) -> pd.DataFrame:
        tables = self.execute(
            """
            SELECT TABLE_SCHEMA AS table_schema, TABLE_NAME AS table_name,
                   PARTITION_KEY AS partition_columns
            FROM information_schema.tables_config
            WHERE TABLE_SCHEMA = DATABASE() AND PARTITION_KEY IS NOT NULL
            """
        )
        # The FE emits a list of backtick-quoted column names, or an empty
        # string for an unpartitioned table. A comma can be part of a name.
        keys = tables["partition_columns"]
        # Leave unknown formats out of the result so a later ingest cannot
        # clear previously recorded partition columns.
        known = keys.eq("") | keys.str.fullmatch(r"`[^`]+`(?:,\s*`[^`]+`)*", na=False)
        tables["partition_columns"] = keys.str.findall(r"`([^`]+)`")
        return tables.loc[known]

    def get_fks(self) -> pd.DataFrame:
        # StarRocks' KEY_COLUMN_USAGE is a compatibility stub. Optimizer
        # hints in table properties are not enforced foreign keys.
        return pd.DataFrame(
            columns=[
                "table_schema",
                "table_name",
                "column_name",
                "referenced_schema",
                "referenced_table",
                "referenced_column",
            ]
        )
