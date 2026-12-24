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

from auto_ontology.catalog import sql_parse
from auto_ontology.connectors.bigquery import BigQueryDatabase
from auto_ontology.connectors.duckdb import DuckDBDatabase
from auto_ontology.connectors.snowflake import SnowflakeDatabase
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
    parsed = MagicMock(dialect_used="postgres", schemas=schemas)
    with patch.object(sql_utils, "parse_query_single", return_value=parsed):
        with pytest.raises(sql_utils.SqlParseError, match="order_line__quantity"):
            sql_utils.validate_sql(sql, ["postgres"], schemas)
        valid = sql.replace("order_line__quantity", "quantity")
        assert sql_utils.validate_sql(valid, ["postgres"], schemas) is parsed


def _sales_snapshot(*owners: str, schema: str = "sales", table: str = "orders") -> dict:
    return _snapshot(*((owner, table) for owner in owners), schema=schema)


def _snapshot(
    *tables: tuple[str, str],
    schema: str = "sales",
    columns: tuple[tuple[str, str], ...] = (("id", ""),),
) -> dict:
    from auto_ontology.retrieval.data_access import graph_schemas

    rows = [
        {
            "database_name": owner,
            "table_schema": schema,
            "table_name": table,
            "table_id": f"{owner}-{table}",
            "column_name": name,
            "column_id": f"{owner}-{table}-{name}",
            "ordinal_position": position,
            "data_type": "INT",
        }
        for owner, table in tables
        for name, position in columns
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
    with patch.object(sql_parse, "get_connectors", return_value=[connector]):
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
    with patch.object(sql_parse, "get_connectors", return_value=[connector]):
        with pytest.raises(sql_utils.SqlParseError, match="east"):
            sql_utils.validate_sql(sql, ["trino"], schemas)


@pytest.mark.parametrize(
    "source", ['sales."audit.orders"', '"sales.orders"', '"sales.audit".orders']
)
def test_quoted_dots_never_redirect_to_another_table(source: str) -> None:
    schemas = _snapshot(("east", "orders"), ("east", "audit.orders"))
    sql = f"SELECT id FROM {source}"
    with pytest.raises(sql_utils.SqlParseError, match="Cannot verify"):
        sql_utils.validate_sql(sql, ["postgres"], schemas)


@pytest.mark.parametrize("columns", [("id", "ID"), ("ID", "id")])
def test_review_rejects_ambiguous_physical_column_ids(columns: tuple[str, str]) -> None:
    from auto_ontology.dal import sql_attribute_baselines as baselines
    from auto_ontology.retrieval.data_access import graph_schemas

    rows = [
        dict(
            database_name="east",
            table_schema="sales",
            table_name="orders",
            table_id="orders",
            column_name=name,
            column_id=f"col-{name}",
            data_type="INT",
        )
        for name in (*columns, "amount")
    ]
    with (
        patch.object(graph_schemas, "fetch_schemas_by_ids", return_value=rows),
        patch.object(
            baselines, "get_schemas", return_value=graph_schemas.get_schemas_by_ids()
        ),
        patch.object(baselines, "review_sources", return_value=[("east", "postgres")]),
    ):
        sql = 'WITH orders AS (SELECT "ID" FROM sales.orders) SELECT "ID" FROM orders'
        with pytest.raises(sql_utils.SqlParseError, match="Ambiguous column"):
            baselines.validate_for_review("attr", sql)
        _, query = baselines.validate_for_review("attr", sql.replace('"ID"', "amount"))
        assert query.get_column_ids() == ["col-amount"]


def test_quoted_input_cannot_bind_to_a_differently_cased_column() -> None:
    sql = 'WITH orders AS (SELECT "ID" FROM sales.orders) SELECT "ID" FROM orders'
    schemas = _sales_snapshot("east")
    with pytest.raises(sql_utils.SqlParseError, match="Cannot verify column"):
        sql_utils.validate_sql(sql, ["postgres"], schemas)
    assert sql_utils.validate_sql(
        sql.replace('"ID"', "ID"), ["postgres"], schemas
    ).get_column_ids() == ["east-orders-id"]


@pytest.mark.parametrize(
    "physical,valid,invalid",
    [("ID", "id", '"id"'), ("id", '"id"', "id"), ("Id", '"Id"', '"ID"')],
)
def test_snowflake_review_checks_the_physical_column_spelling(
    physical: str, valid: str, invalid: str
) -> None:
    from auto_ontology.dal import sql_attribute_baselines as baselines

    schemas = _sales_snapshot("east", schema="SALES", table="ORDERS")
    schemas["sales"].columns_df["column_name"] = physical
    connector = SnowflakeDatabase(
        "snowflake://user:password@account?warehouse=wh&database=east"
    )
    sql = "WITH orders AS (SELECT {} FROM east.sales.orders) SELECT * FROM orders"
    with (
        patch.object(sql_parse, "get_connectors", return_value=[connector]),
        patch.object(baselines, "get_schemas", return_value=schemas),
        patch.object(baselines, "review_sources", return_value=[("east", "snowflake")]),
    ):
        with pytest.raises(sql_utils.SqlParseError, match="Cannot verify column"):
            baselines.validate_for_review("attr", sql.format(invalid))
        _, query = baselines.validate_for_review("attr", sql.format(valid))
        assert query.get_column_ids() == ["east-ORDERS-id"]


def test_using_checks_identifiers_before_join_rewriting() -> None:
    schemas = _snapshot(("east", "ORDERS"), ("east", "ITEMS"), schema="SALES")
    schemas["sales"].columns_df["column_name"] = "ID"
    sql = "SELECT 1 FROM sales.orders JOIN sales.items USING ({})"
    with pytest.raises(sql_utils.SqlParseError, match="Cannot verify column"):
        sql_utils.validate_sql(sql.format('"id"'), ["snowflake"], schemas)
    query = sql_utils.validate_sql(sql.format("id"), ["snowflake"], schemas)
    assert set(query.get_column_ids()) == {"east-ORDERS-id", "east-ITEMS-id"}


@pytest.mark.parametrize(
    "sql",
    [
        'SELECT o."ID" FROM sales.orders AS o("ID")',
        'SELECT "OrderKey" FROM sales.orders AS o("OrderKey")',
        "SELECT o.order_key FROM sales.orders AS o(order_key)",
    ],
)
def test_table_column_aliases_resolve_to_the_physical_column(sql: str) -> None:
    query = sql_utils.validate_sql(sql, ["postgres"], _sales_snapshot("east"))
    assert query.get_column_ids() == ["east-orders-id"]


@pytest.mark.parametrize(
    "sql",
    [
        'SELECT 1 FROM sales.orders AS o("ID") JOIN sales.items AS i("ID") USING ("ID")',
        'SELECT o."OrderKey" FROM sales.orders o("OrderKey") '
        'JOIN sales.items i(item_key) ON o."OrderKey" = i.item_key',
        "SELECT order_key FROM sales.orders o(order_key) "
        "JOIN sales.items i(order_key) USING (order_key)",
    ],
)
def test_joins_respect_explicit_column_aliases(sql: str) -> None:
    schemas = _snapshot(("east", "orders"), ("east", "items"))
    query = sql_utils.validate_sql(sql, ["postgres"], schemas)
    assert set(query.get_column_ids()) == {"east-orders-id", "east-items-id"}
    assert query.join_count == 1


def test_partial_column_aliases_follow_positions_and_keep_tail_spelling() -> None:
    schemas = _snapshot(("east", "orders"), columns=(("Amount", "10"), ("id", "2")))

    def resolve(projection: str) -> set[str]:
        sql = f'SELECT {projection} FROM sales.orders o("OrderKey")'
        return set(sql_utils.validate_sql(sql, ["postgres"], schemas).get_column_ids())

    assert resolve('o."OrderKey"') == {"east-orders-id"}
    assert resolve("o.*") == {"east-orders-id", "east-orders-Amount"}
    for invalid in ["o.amount", "o.id", "id", "o.orderkey"]:
        with pytest.raises(sql_utils.SqlParseError, match="Cannot verify column"):
            resolve(invalid)


@pytest.mark.parametrize("position", ["", "1"])
def test_partial_column_aliases_require_unambiguous_positions(position: str) -> None:
    schemas = _snapshot(("east", "orders"), columns=(("amount", position), ("id", "1")))
    with pytest.raises(sql_utils.SqlParseError, match="Cannot verify column order"):
        sql_utils.validate_sql(
            "SELECT o.k FROM sales.orders o(k)", ["postgres"], schemas
        )


@pytest.mark.parametrize("alias", ["q", "q(order_num)"])
def test_column_aliases_keep_star_expansion_local_to_each_schema(alias: str) -> None:
    schemas = _snapshot(
        ("east", "orders"), schema="hr", columns=(("ord_ref", "2"), ("ord_id", "1"))
    ) | _sales_snapshot("east")
    sql = f"SELECT q.* FROM hr.orders {alias} CROSS JOIN sales.orders o(k)"
    query = sql_utils.validate_sql(sql, ["postgres"], schemas)
    assert set(query.get_column_ids()) == {"east-orders-ord_id", "east-orders-ord_ref"}


def test_postgres_sort_expressions_use_the_exposed_input_name() -> None:
    schemas = _sales_snapshot("east")
    sql = 'SELECT 1 AS {0} FROM sales.orders o("ID") ORDER BY ABS({0})'
    query = sql_utils.validate_sql(sql.format('"ID"'), ["postgres"], schemas)
    assert query.get_column_ids() == ["east-orders-id"]
    with pytest.raises(sql_utils.SqlParseError, match="Cannot verify column"):
        sql_utils.validate_sql(sql.format("id"), ["postgres"], schemas)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 1 FROM sales.orders o(k) ORDER BY o.*",
        "SELECT COUNT(o.*) FROM sales.orders o(k)",
        "SELECT O.ctid, o.xmin FROM sales.orders O(k)",
        'SELECT o.ctid, CTID, o."ctid", o.xmin, o.xmax, o.cmin, o.cmax, o.tableoid '
        "FROM sales.orders o(k)",
    ],
)
def test_postgres_whole_rows_and_system_columns_keep_only_the_table(sql: str) -> None:
    query = sql_utils.validate_sql(sql, ["postgres"], _sales_snapshot("east"))
    assert query.get_tables_ids() == ["east-orders"]
    assert not query.get_column_ids()


def test_explicit_alias_takes_precedence_over_postgres_system_column() -> None:
    sql = "SELECT o.ctid FROM sales.orders o(ctid)"
    query = sql_utils.validate_sql(sql, ["postgres"], _sales_snapshot("east"))
    assert query.get_column_ids() == ["east-orders-id"]


@pytest.mark.parametrize("name", ['"*"', '"CTID"', "cttid", "id"])
def test_postgres_whole_rows_and_system_columns_still_reject_unknown_names(
    name: str,
) -> None:
    sql = f"SELECT o.{name} FROM sales.orders o(k)"
    with pytest.raises(sql_utils.SqlParseError, match="Cannot verify column"):
        sql_utils.validate_sql(sql, ["postgres"], _sales_snapshot("east"))


def test_two_alias_lists_hide_both_original_columns() -> None:
    sql = "SELECT id FROM sales.orders o(k) JOIN sales.items i(v) ON o.k = i.v"
    with pytest.raises(sql_utils.SqlParseError, match="id"):
        sql_utils.validate_sql(
            sql, ["postgres"], _snapshot(("east", "orders"), ("east", "items"))
        )


@pytest.mark.parametrize("key", ["id", '"ORDER_KEY"'])
def test_using_rejects_a_hidden_or_misspelled_alias(key: str) -> None:
    sql = f"SELECT 1 FROM sales.orders o(order_key) JOIN sales.items i(order_key) USING ({key})"
    with pytest.raises(sql_utils.SqlParseError, match="Cannot verify column"):
        sql_utils.validate_sql(
            sql, ["postgres"], _snapshot(("east", "orders"), ("east", "items"))
        )


def test_using_checks_the_only_left_input_after_another_join() -> None:
    schemas = _snapshot(
        ("east", "ORDERS"), ("east", "LINES"), ("east", "ITEMS"), schema="SALES"
    )
    schemas["sales"].columns_df["column_name"] = ["id", "X", "ID"]
    with pytest.raises(
        sql_utils.SqlParseError, match="Cannot verify column sales.orders"
    ):
        sql_utils.validate_sql(
            "SELECT 1 FROM sales.orders JOIN sales.lines ON TRUE JOIN sales.items USING (id)",
            ["snowflake"],
            schemas,
        )


def test_review_binds_a_table_sharing_a_cte_name_only_in_its_own_catalog() -> None:
    from auto_ontology.dal import sql_attribute_baselines as baselines

    connector = TrinoDatabase("trino://analyst@localhost:8080/east")
    sql = "WITH orders AS (SELECT id FROM west.sales.orders) SELECT id FROM orders"
    with (
        patch.object(sql_parse, "get_connectors", return_value=[connector]),
        patch.object(baselines, "get_schemas", return_value=_sales_snapshot("east")),
        patch.object(baselines, "review_sources", return_value=[("east", "trino")]),
    ):
        with pytest.raises(sql_utils.SqlParseError, match="west"):
            baselines.validate_for_review("attr", sql)
        _, query = baselines.validate_for_review("attr", sql.replace("west", "EAST"))
        assert query.get_tables_ids() == ["east-orders"]
        assert query.get_column_ids() == ["east-orders-id"]


def test_explicit_catalog_needs_one_verifiable_source() -> None:
    sql = "SELECT id FROM east.sales.orders"
    with patch.object(sql_parse, "get_connectors", return_value=[]):
        with pytest.raises(sql_utils.SqlParseError, match="east"):
            sql_utils.validate_sql(sql, ["trino"], _sales_snapshot("east"))
        query = sql_utils.validate_sql(
            "SELECT id FROM sales.orders", ["trino"], _sales_snapshot("east")
        )
        assert query.get_column_ids() == ["east-orders-id"]
    connector = TrinoDatabase("trino://analyst@localhost:8080/east")
    with patch.object(sql_parse, "get_connectors", return_value=[connector]):
        with pytest.raises(sql_utils.SqlParseError, match="east"):
            sql_utils.validate_sql(sql, ["trino"], _sales_snapshot("east", "west"))


@pytest.mark.parametrize("reverse", [False, True])
def test_shared_schema_resolves_the_owner_of_each_table(reverse: bool) -> None:
    tables = [("east", "orders"), ("west", "returns")]
    schemas = _snapshot(*(tables[::-1] if reverse else tables))
    connectors = [
        TrinoDatabase(f"trino://analyst@localhost:8080/{owner}") for owner, _ in tables
    ]
    with patch.object(sql_parse, "get_connectors", return_value=connectors):
        for owner, table in tables:
            sql = f"SELECT id FROM {owner}.sales.{table}"
            query = sql_utils.validate_sql(sql, ["trino"], schemas)
            assert query.get_tables_ids() == [f"{owner}-{table}"]
            assert query.get_column_ids() == [f"{owner}-{table}-id"]
        with pytest.raises(sql_utils.SqlParseError, match="west"):
            sql_utils.validate_sql(
                "SELECT id FROM west.sales.orders", ["trino"], schemas
            )


def test_explicit_catalog_selects_its_own_table_and_columns_in_a_shared_schema() -> (
    None
):
    schemas = _sales_snapshot("west", "east")
    connectors = [
        TrinoDatabase(f"trino://analyst@localhost:8080/{name}")
        for name in ("east", "west")
    ]
    with patch.object(sql_parse, "get_connectors", return_value=connectors):
        for owner in ("east", "west", "east"):
            sql = f"WITH orders AS (SELECT id FROM {owner}.sales.orders) SELECT id FROM orders"
            query = sql_utils.validate_sql(sql, ["trino"], schemas)
            assert query.get_tables_ids() == [f"{owner}-orders"]
            assert query.get_column_ids() == [f"{owner}-orders-id"]
        for sql in (
            "SELECT id FROM sales.orders",
            "SELECT a.id FROM east.sales.orders a JOIN west.sales.orders b ON a.id = b.id",
        ):
            with pytest.raises(sql_utils.SqlParseError, match="Ambiguous|Conflicting"):
                sql_utils.validate_sql(sql, ["trino"], schemas)


def test_two_part_source_does_not_hide_a_three_part_table() -> None:
    mysql = _connector("sales", "mysql")
    mysql.qualify.return_value = "`sales`.`_`"
    trino = TrinoDatabase("trino://analyst@localhost:8080/east")
    with patch.object(sql_parse, "get_connectors", return_value=[mysql, trino]):
        query = sql_utils.validate_sql(
            "SELECT id FROM east.sales.orders",
            ["trino", "mysql"],
            _sales_snapshot("sales", "east"),
        )
        assert query.get_column_ids() == ["east-orders-id"]


def test_schema_qualified_table_uses_its_owners_dialect() -> None:
    connectors = [_connector("west", "snowflake"), _connector("east", "postgres")]
    with patch.object(sql_parse, "get_connectors", return_value=connectors):
        query = sql_utils.validate_sql(
            "SELECT id FROM sales.orders",
            ["snowflake", "postgres"],
            _sales_snapshot("east"),
        )
        assert query.get_column_ids() == ["east-orders-id"]


@pytest.mark.parametrize(
    "dialects", [["snowflake", "postgres"], ["postgres", "snowflake"]]
)
def test_column_spelling_uses_the_physical_source_dialect(dialects: list[str]) -> None:
    schemas = _sales_snapshot("east", schema="SALES", table="ORDERS") | _sales_snapshot(
        "west", schema="shop"
    )
    schemas["sales"].columns_df["column_name"] = "ID"
    connectors = [_connector("east", "snowflake"), _connector("west", "postgres")]
    with patch.object(sql_parse, "get_connectors", return_value=connectors):
        query = sql_utils.validate_sql("SELECT id FROM sales.orders", dialects, schemas)
        assert query.get_column_ids() == ["east-ORDERS-id"]
        with pytest.raises(sql_utils.SqlParseError, match="Cannot verify column"):
            sql_utils.validate_sql('SELECT "ID" FROM shop.orders', dialects, schemas)
        with pytest.raises(sql_utils.SqlParseError, match="Cannot verify column"):
            sql_utils.validate_sql('SELECT "id" FROM sales.orders', dialects, schemas)


def test_duckdb_accepts_only_the_connected_database() -> None:
    with (
        DuckDBDatabase(":memory:", read_only=False) as connector,
        patch.object(sql_parse, "get_connectors", return_value=[connector]),
    ):
        connector.execute("CREATE TABLE orders AS SELECT 7 AS id")
        schemas = _sales_snapshot(connector.database_name, schema="main")
        sql = "SELECT id FROM memory.main.orders"
        assert connector.execute(sql)["id"].tolist() == [7]
        query = sql_utils.validate_sql(sql, ["duckdb"], schemas)
        assert query.get_tables_ids() == ["memory-orders"]
        assert query.get_column_ids() == ["memory-orders-id"]
        with pytest.raises(sql_utils.SqlParseError, match="other"):
            sql_utils.validate_sql(sql.replace("memory", "other"), ["duckdb"], schemas)


@pytest.mark.parametrize("catalog", ["east", "west"])
def test_history_only_records_cte_sources_in_the_selected_catalog(catalog: str) -> None:
    connector = TrinoDatabase("trino://analyst@localhost:8080/east")
    sql = (
        f"WITH orders AS (SELECT id FROM {catalog}.sales.orders) SELECT id FROM orders"
    )
    rows = pd.DataFrame([{"query_text": sql, "end_time": pd.Timestamp("2025-01-01")}])
    schemas = _sales_snapshot("east")
    # Freshly ingested tables get their owner from the schema's database node.
    schemas["sales"].tables_df.drop(columns="database_name", inplace=True)
    parsed = {}
    with (
        patch.object(sql_parse, "get_connectors", return_value=[connector]),
        patch.object(sql_parse, "get_sql_by_full_query", return_value=None) as lookup,
    ):
        failed = sql_parse.parse_queries_df(
            ["trino"], parsed, rows, schemas, pd.DataFrame()
        )
    if catalog == "west":
        lookup.assert_not_called()
        assert [row["query_text"] for row in failed] == [sql]
        assert not parsed
    else:
        assert not failed
        (query,) = parsed.values()
        assert query.get_tables_ids() == ["east-orders"]
        assert query.get_column_ids() == ["east-orders-id"]


def test_export_omits_columns_from_a_foreign_catalog_in_a_cte() -> None:
    from auto_ontology.dal.model_interchange import _column_ids_from_sql

    connector = TrinoDatabase("trino://analyst@localhost:8080/east")
    schemas = _sales_snapshot("east")
    sql = "WITH orders AS (SELECT id FROM east.sales.orders) SELECT id FROM orders"
    with patch.object(sql_parse, "get_connectors", return_value=[connector]):
        assert _column_ids_from_sql(sql, ["trino"], schemas) == ["east-orders-id"]
        assert (
            _column_ids_from_sql(sql.replace("east", "west"), ["trino"], schemas) == []
        )


@pytest.mark.parametrize(
    "source", ['"Orders"', 'sales."Orders"', 'east.sales."Orders"']
)
def test_case_colliding_tables_do_not_bind_the_first_match(source: str) -> None:
    connector = _connector("east", "postgres")
    connector.qualify.return_value = "sales._"
    sql = f"SELECT id FROM {source}"
    if "." in source:
        sql = f"WITH orders AS ({sql}) SELECT id FROM orders"
    with patch.object(sql_parse, "get_connectors", return_value=[connector]):
        query = sql_utils.validate_sql(sql, ["postgres"], _snapshot(("east", "Orders")))
        assert query.get_tables_ids() == ["east-Orders"]
        assert query.get_column_ids() == ["east-Orders-id"]
        with pytest.raises(sql_utils.SqlParseError, match="Cannot verify"):
            sql_utils.validate_sql(sql, ["postgres"], _sales_snapshot("east"))
        ambiguous = _snapshot(("east", "orders"), ("east", "Orders"))
        with pytest.raises(sql_utils.SqlParseError, match="Ambiguous table name"):
            sql_utils.validate_sql(sql, ["postgres"], ambiguous)


@pytest.mark.parametrize("schema,table", [("Sales", "orders"), ("sales", "Orders")])
def test_postgres_folds_unquoted_names_before_binding(schema: str, table: str) -> None:
    sql = f"SELECT id FROM {schema}.{table}"
    with pytest.raises(sql_utils.SqlParseError, match="Cannot verify"):
        sql_utils.validate_sql(
            sql, ["postgres"], _sales_snapshot("east", schema=schema, table=table)
        )
    query = sql_utils.validate_sql(sql, ["postgres"], _sales_snapshot("east"))
    assert query.get_column_ids() == ["east-orders-id"]


def test_tsql_does_not_bind_a_linked_server_as_the_local_database() -> None:
    connector = _connector("east", "tsql")
    connector.qualify.return_value = "[sales].[_]"
    schemas = _sales_snapshot("east")
    with patch.object(sql_parse, "get_connectors", return_value=[connector]):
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
    with patch.object(sql_parse, "get_connectors", return_value=[connector]):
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


@pytest.mark.parametrize(
    "configured,valid,invalid",
    [
        ("EAST", "east", '"east"'),
        ("east", "EAST", '"east"'),
        ("EaSt", "east", '"EaSt"'),
        ("%22east%22", '"east"', "east"),
    ],
)
def test_snowflake_folds_only_unquoted_catalog_names(
    configured: str, valid: str, invalid: str
) -> None:
    connector = SnowflakeDatabase(
        f"snowflake://user:password@account?warehouse=wh&database={configured}"
    )
    schemas = _sales_snapshot(connector.database_name, schema="SALES", table="ORDERS")
    schemas["sales"].columns_df["column_name"] = "ID"
    with patch.object(connector, "execute", return_value=pd.DataFrame()) as execute:
        connector.get_views()
        expected_db = valid if valid.startswith('"') else f'"{valid.upper()}"'
        execute.assert_called_once_with(f"SHOW VIEWS IN DATABASE {expected_db}")
    with patch.object(sql_parse, "get_connectors", return_value=[connector]):
        query = sql_utils.validate_sql(
            f"SELECT id FROM {valid}.sales.orders", ["snowflake"], schemas
        )
        assert query.get_tables_ids() == [f"{connector.database_name}-ORDERS"]
        with pytest.raises(sql_utils.SqlParseError, match="Cannot verify"):
            sql_utils.validate_sql(
                f"SELECT id FROM {invalid}.sales.orders", ["snowflake"], schemas
            )


@pytest.mark.parametrize("prefix", ["", "sales."])
def test_bigquery_bare_and_qualified_table_names_preserve_case(prefix: str) -> None:
    schemas = _sales_snapshot("reporting", table="Orders")
    sql = f"SELECT id FROM {prefix}Orders"
    query = sql_utils.validate_sql(sql, ["bigquery"], schemas)
    assert query.get_column_ids() == ["reporting-Orders-id"]
    with pytest.raises(sql_utils.SqlParseError, match="Cannot verify"):
        sql_utils.validate_sql(sql.replace("Orders", "orders"), ["bigquery"], schemas)


def test_bigquery_wildcard_checks_the_catalog_without_loading_shards() -> None:
    connector = BigQueryDatabase("bigquery://billing/reporting?dataset=owner.Sales")
    schemas = _sales_snapshot("reporting", schema="Sales", table="events_*")
    with (
        patch.object(sql_parse, "get_connectors", return_value=[connector]),
        patch.object(connector, "_shard_families", return_value={}) as load_shards,
    ):
        query = sql_utils.validate_sql(
            "SELECT id FROM `owner.Sales.events_*`", ["bigquery"], schemas
        )
        load_shards.assert_not_called()
        assert query.get_tables_ids() == ["reporting-events_*"]
