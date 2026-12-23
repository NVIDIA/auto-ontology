# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for shared SQL validation helpers."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
import sqlglot

from auto_ontology.connectors.bigquery import BigQueryDatabase
from auto_ontology.connectors.trino import TrinoDatabase
from auto_ontology.server import sql_utils


def _connector(database_name: str, dialect: str) -> MagicMock:
    connector = MagicMock()
    connector.database_name = database_name
    connector.dialect = dialect
    return connector


@pytest.mark.parametrize("dialect", sql_utils._DEFAULT_DIALECTS)
def test_every_default_dialect_is_one_sqlglot_accepts(dialect: str) -> None:
    """An unknown dialect name raises before any candidate is tried."""
    assert sqlglot.parse_one("SELECT 1", dialect=dialect or None) is not None


@patch("auto_ontology.server.sql_utils.get_connectors")
def test_falls_back_when_no_connector_matches_the_database(
    mock_connectors: MagicMock,
) -> None:
    mock_connectors.return_value = [_connector("retail", "snowflake")]

    assert sql_utils.get_dialects("warehouse") == sql_utils._DEFAULT_DIALECTS


@patch("auto_ontology.server.sql_utils.get_connectors")
def test_uses_the_matching_connector_dialect(mock_connectors: MagicMock) -> None:
    mock_connectors.return_value = [
        _connector("retail", "snowflake"),
        _connector("warehouse", "mysql"),
    ]

    assert sql_utils.get_dialects("warehouse") == ["mysql"]


@patch("auto_ontology.server.sql_utils.get_connectors")
def test_falls_back_when_there_are_no_connectors(mock_connectors: MagicMock) -> None:
    mock_connectors.return_value = []

    assert sql_utils.get_dialects() == sql_utils._DEFAULT_DIALECTS


def test_source_with_no_schema_ids_does_not_load_all_databases() -> None:
    with (
        patch.object(sql_utils, "fetch_schema_ids_for_database", return_value=[]),
        patch.object(sql_utils, "get_schemas_by_ids") as load_schemas,
    ):
        assert sql_utils.get_schemas("east") == {}
        load_schemas.assert_not_called()


def test_sql_naming_no_catalog_table_asks_for_a_full_query() -> None:
    with patch.object(sql_utils, "parse_query_single", return_value=None):
        with pytest.raises(sql_utils.SqlParseError) as raised:
            sql_utils.validate_sql("SUM(amount)", ["postgres"], {})
    message = str(raised.value)
    assert "known to the catalog" in message
    assert "Write a full query" in message


def test_sql_naming_a_column_its_table_lacks_is_rejected() -> None:
    columns = pd.DataFrame(
        [("wwi_order_lines", "quantity")], columns=["table_name", "column_name"]
    )
    schemas = {"dbt_wwi": SimpleNamespace(columns_df=columns)}
    sql = (
        "SELECT SUM(CASE WHEN order_line__quantity >= 20 THEN quantity END) "
        "AS bulk_units FROM dbt_wwi.wwi_order_lines"
    )
    parsed = MagicMock(dialect_used="postgres")
    with patch.object(sql_utils, "parse_query_single", return_value=parsed):
        with pytest.raises(sql_utils.SqlParseError, match="order_line__quantity"):
            sql_utils.validate_sql(sql, ["postgres"], schemas)
        valid = sql.replace("order_line__quantity", "quantity")
        assert sql_utils.validate_sql(valid, ["postgres"], schemas) is parsed


def _sales_snapshot(*owners: str, schema: str = "sales", table: str = "orders") -> dict:
    from auto_ontology.retrieval.data_access import graph_schemas

    rows = [
        {
            "database_name": owner,
            "table_schema": schema,
            "table_name": table,
            "table_id": f"{owner}-{table}",
            "column_name": "id",
            "column_id": f"{owner}-id",
            "data_type": "INT",
        }
        for owner in owners
    ]
    with patch.object(graph_schemas, "fetch_schemas_by_ids", return_value=rows):
        return graph_schemas.get_schemas_by_ids()


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT id FROM west.sales.orders",
        "SELECT a.id FROM sales.orders a JOIN west.sales.orders b ON a.id = b.id",
        "WITH orders AS (SELECT id FROM west.sales.orders) SELECT id FROM orders",
        "SELECT a.id FROM east.sales.orders a JOIN east.sales.missing b ON a.id = b.id",
    ],
)
def test_validation_rejects_unverified_catalog_tables(sql: str) -> None:
    connector = TrinoDatabase("trino://analyst@localhost:8080/east")
    with patch.object(sql_utils, "get_connectors", return_value=[connector]):
        with pytest.raises(sql_utils.SqlParseError, match="west|missing"):
            sql_utils.validate_sql(sql, ["trino"], _sales_snapshot("east"))


@pytest.mark.parametrize(
    ("schema", "table"),
    [("sales.audit", "orders"), ("retail", "audit.orders")],
)
def test_dotted_identifiers_cannot_redirect_catalog_bindings(
    schema: str, table: str
) -> None:
    connector = TrinoDatabase("trino://analyst@localhost:8080/east")
    schemas = _sales_snapshot("east", schema=schema, table=table) | _sales_snapshot(
        "west"
    )
    # A second, known source would otherwise mask an unresolved table.
    sql = f'SELECT a.id FROM east."{schema}"."{table}" a JOIN sales.orders b ON a.id = b.id'
    with patch.object(sql_utils, "get_connectors", return_value=[connector]):
        with pytest.raises(sql_utils.SqlParseError, match="east"):
            sql_utils.validate_sql(sql, ["trino"], schemas)


def test_review_binds_a_table_sharing_a_cte_name_only_in_its_own_catalog() -> None:
    from auto_ontology.dal import sql_attribute_baselines as baselines

    connector = TrinoDatabase("trino://analyst@localhost:8080/east")
    sql = "WITH orders AS (SELECT id FROM west.sales.orders) SELECT id FROM orders"
    with (
        patch.object(sql_utils, "get_connectors", return_value=[connector]),
        patch.object(baselines, "get_schemas", return_value=_sales_snapshot("east")),
        patch.object(baselines, "review_sources", return_value=[("east", "trino")]),
    ):
        with pytest.raises(sql_utils.SqlParseError, match="west"):
            baselines.validate_for_review("attr", sql)
        _, query = baselines.validate_for_review("attr", sql.replace("west", "EAST"))
        assert query.get_tables_ids() == ["east-orders"]
        assert query.get_column_ids() == ["east-id"]


def test_explicit_catalog_needs_one_verifiable_source() -> None:
    sql = "SELECT id FROM east.sales.orders"
    with patch.object(sql_utils, "get_connectors", return_value=[]):
        with pytest.raises(sql_utils.SqlParseError, match="east"):
            sql_utils.validate_sql(sql, ["trino"], _sales_snapshot("east"))
        query = sql_utils.validate_sql(
            "SELECT id FROM sales.orders", ["trino"], _sales_snapshot("east")
        )
        assert query.get_column_ids() == ["east-id"]
    connector = TrinoDatabase("trino://analyst@localhost:8080/east")
    with patch.object(sql_utils, "get_connectors", return_value=[connector]):
        with pytest.raises(sql_utils.SqlParseError, match="east"):
            sql_utils.validate_sql(sql, ["trino"], _sales_snapshot("east", "west"))


def test_tsql_does_not_bind_a_linked_server_as_the_local_database() -> None:
    connector = _connector("east", "tsql")
    connector.qualify.return_value = "[sales].[_]"
    schemas = _sales_snapshot("east")
    with patch.object(sql_utils, "get_connectors", return_value=[connector]):
        query = sql_utils.validate_sql(
            "SELECT id FROM east.sales.orders", ["tsql"], schemas
        )
        assert query.get_tables_ids() == ["east-orders"]
        with pytest.raises(sql_utils.SqlParseError, match="east"):
            sql_utils.validate_sql(
                "SELECT id FROM east.sales.wrong.orders", ["tsql"], schemas
            )


def test_bigquery_uses_the_dataset_owner_instead_of_the_connection_name() -> None:
    connector = BigQueryDatabase(
        "bigquery://billing/reporting?dataset=owner.sales&dataset=other.Sales"
    )
    schemas = _sales_snapshot("reporting")
    with patch.object(sql_utils, "get_connectors", return_value=[connector]):
        query = sql_utils.validate_sql(
            "SELECT id FROM `owner.sales.orders`", ["bigquery"], schemas
        )
        assert query.get_tables_ids() == ["reporting-orders"]
        with pytest.raises(sql_utils.SqlParseError, match="other"):
            sql_utils.validate_sql(
                "SELECT id FROM `other.Sales.orders`", ["bigquery"], schemas
            )
        for project in ("billing", "reporting", "other"):
            with pytest.raises(sql_utils.SqlParseError, match=project):
                sql_utils.validate_sql(
                    f"SELECT id FROM `{project}.sales.orders`", ["bigquery"], schemas
                )


def test_snowflake_folds_only_unquoted_catalog_names() -> None:
    connector = _connector("EAST", "snowflake")
    connector.qualify.return_value = '"sales"."orders"'
    schemas = _sales_snapshot("EAST")
    with patch.object(sql_utils, "get_connectors", return_value=[connector]):
        query = sql_utils.validate_sql(
            "SELECT id FROM east.sales.orders", ["snowflake"], schemas
        )
        assert query.get_tables_ids() == ["EAST-orders"]
        with pytest.raises(sql_utils.SqlParseError, match="east"):
            sql_utils.validate_sql(
                'SELECT id FROM "east".sales.orders', ["snowflake"], schemas
            )


def test_bigquery_wildcard_checks_the_catalog_without_loading_shards() -> None:
    connector = BigQueryDatabase("bigquery://billing/reporting?dataset=owner.Sales")
    schemas = _sales_snapshot("reporting", schema="Sales", table="events_*")
    with (
        patch.object(sql_utils, "get_connectors", return_value=[connector]),
        patch.object(connector, "_shard_families", return_value={}) as load_shards,
    ):
        query = sql_utils.validate_sql(
            "SELECT id FROM `owner.Sales.events_*`", ["bigquery"], schemas
        )
        load_shards.assert_not_called()
        assert query.get_tables_ids() == ["reporting-events_*"]
