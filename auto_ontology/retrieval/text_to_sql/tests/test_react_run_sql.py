# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pandas as pd
import pytest
from sqlglot import exp, parse_one

from auto_ontology.retrieval.text_to_sql.react import run_sql as tool
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
from auto_ontology.retrieval.text_to_sql.tests.react_fakes import (
    SHOP_CATALOG,
    SHOP_SCRIPT,
    FakeCatalog,
    SQLiteConnector,
    show_shop_tables,
)

CATALOG = FakeCatalog(SHOP_CATALOG)


def _problems(sql: str) -> list[str]:
    return tool.check_sql(sql, "sqlite", CATALOG).problems


def test_known_names_pass() -> None:
    assert (
        _problems(
            "SELECT c.status, SUM(o.amount - o.discount) AS revenue "
            "FROM orders o JOIN customers c ON c.customer_id = o.cust_ref "
            "GROUP BY c.status ORDER BY revenue DESC"
        )
        == []
    )


def test_unknown_table_is_reported() -> None:
    assert _problems("SELECT id FROM clients") == ["Unknown table: clients"]


def test_unknown_qualified_column_names_the_closest_real_one() -> None:
    problems = _problems("SELECT o.ammount FROM orders o")
    assert problems == ["Unknown column: o.ammount (did you mean: amount?)"]


def test_unknown_unqualified_column_is_reported() -> None:
    problems = _problems("SELECT customer_name FROM customers")
    assert len(problems) == 1
    assert problems[0].startswith("Unknown column: customer_name")


def test_output_alias_and_cte_columns_are_not_reported() -> None:
    assert _problems("SELECT amount AS total FROM orders ORDER BY total") == []
    assert (
        _problems(
            "WITH t AS (SELECT cust_ref, SUM(amount) AS spent FROM orders "
            "GROUP BY cust_ref) SELECT spent FROM t"
        )
        == []
    )


@pytest.mark.parametrize(
    "sql, message",
    [
        ("DELETE FROM orders", "Only read queries"),
        ("SELECT 1; SELECT 2", "exactly one SQL statement"),
        ("SELECT FROM WHERE (", "does not parse"),
    ],
)
def test_non_queries_are_refused(sql: str, message: str) -> None:
    assert message in _problems(sql)[0]


@pytest.mark.parametrize(
    "sql, problem",
    [
        (
            "WITH d AS (DELETE FROM orders RETURNING *) SELECT * FROM d",
            "DELETE",
        ),
        (
            "WITH i AS (INSERT INTO orders (amount) VALUES (1) RETURNING *) "
            "SELECT * FROM i",
            "INSERT",
        ),
        ("SELECT * INTO orders_copy FROM orders", "INTO"),
        ("SELECT amount FROM orders FOR UPDATE", "LOCK"),
        ("SELECT setval('orders_id_seq', 1)", "function setval()"),
        ("SELECT nextval('orders_id_seq')", "function nextval()"),
        ("SELECT pg_advisory_lock(1)", "function pg_advisory_lock()"),
        (
            "SELECT pg_catalog.pg_terminate_backend(42)",
            "function pg_terminate_backend()",
        ),
        ("SELECT PG_CANCEL_BACKEND(42)", "function pg_cancel_backend()"),
        ("SELECT set_config('search_path', 'x', false)", "function set_config()"),
        ("SELECT * FROM dblink('db', 'SELECT 1') AS t(a INT)", "function dblink()"),
        ("SELECT lo_export(1, '/tmp/x')", "function lo_export()"),
        (
            "SELECT query_to_xml('DELETE FROM orders', true, true, '')",
            "function query_to_xml()",
        ),
    ],
)
def test_side_effects_are_refused(sql: str, problem: str) -> None:
    problems = tool.check_sql(sql, "postgres", CATALOG).problems
    assert problems == [f"Not allowed in a read query: {problem}"]


def test_harmless_functions_still_pass() -> None:
    sql = (
        "SELECT pg_typeof(amount), COALESCE(discount, 0), UPPER(status), COUNT(*) "
        "FROM orders o JOIN customers c ON c.customer_id = o.cust_ref "
        "GROUP BY 1, 2, 3"
    )
    assert tool.check_sql(sql, "postgres", CATALOG).problems == []


def test_render_rows_counts_and_caps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_RESULT_ROWS", "2")
    text = tool.render_rows(pd.DataFrame({"x": [1, 2, 3], "y": [None, "b", "c"]}))
    assert text.splitlines() == ["3 rows, first 2 shown", "x | y", "1 | NULL", "2 | b"]


def test_render_rows_explains_an_empty_result() -> None:
    assert tool.render_rows(pd.DataFrame({"x": []})).startswith("0 rows.")


def _ctx(monkeypatch: pytest.MonkeyPatch) -> tuple[ToolContext, SQLiteConnector]:
    connector = SQLiteConnector(SHOP_SCRIPT)
    monkeypatch.setattr(tool, "catalog_for", lambda *_: CATALOG)
    return show_shop_tables(ToolContext(connectors=[connector])), connector


def test_run_sql_checks_before_touching_the_database(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx, connector = _ctx(monkeypatch)
    text = tool.run_sql(ctx, "SELECT bogus FROM orders")
    assert text.startswith("Not run.")
    assert connector.executed == []
    assert ctx.sql_runs == 0


def test_run_sql_refuses_a_table_retrieve_never_named(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector = SQLiteConnector(SHOP_SCRIPT)
    monkeypatch.setattr(tool, "catalog_for", lambda *_: CATALOG)
    ctx = ToolContext(connectors=[connector])
    ctx.show_table(None, "orders")

    text = tool.run_sql(
        ctx,
        "WITH t AS (SELECT cust_ref FROM orders) "
        "SELECT c.status FROM t JOIN customers c ON c.customer_id = t.cust_ref",
    )

    assert text.splitlines() == [
        "Not run. Fix these first:",
        "- Not in view: customers. Retrieve it (its exact name works) before using it.",
    ]
    assert connector.executed == []
    assert ctx.sql_runs == 0


class _StubSchema:
    def __init__(self, tables: dict[str, list[str]]):
        self.columns_map = {t: dict.fromkeys(cols) for t, cols in tables.items()}

    def table_exists(self, table: str) -> bool:
        return table.lower() in self.columns_map


def test_schema_catalog_guesses_no_copy_for_an_unqualified_name() -> None:
    catalog = tool.SchemaCatalog(
        {
            "sales": _StubSchema({"orders": ["order_id", "amount"]}),
            "archive": _StubSchema({"orders": ["order_id", "archived_at"]}),
            "crm": _StubSchema({"customers": ["customer_id"]}),
        }
    )

    assert catalog.columns("orders", "archive") == ["order_id", "archived_at"]
    assert catalog.columns("orders", None) == ["order_id", "amount", "archived_at"]
    assert catalog.columns("customers", None) == ["customer_id"]
    assert catalog.columns("customers", "sales") is None
    assert sorted(catalog.schemas_with("orders")) == ["archive", "sales"]


class _ThreeLevelConnector(SQLiteConnector):
    """A Trino-like engine: names are ``catalog.schema.table``, bound to ``lake``."""

    dialect = "trino"

    def qualify(self, schema: str | None, table: str) -> str:
        return f'"lake"."{schema}"."{table}"'


def test_the_bound_catalog_comes_from_the_connectors_own_qualify() -> None:
    assert tool.bound_catalog(_ThreeLevelConnector(SHOP_SCRIPT)) == "lake"
    assert tool.bound_catalog(SQLiteConnector(SHOP_SCRIPT)) is None


def test_run_sql_refuses_a_table_in_another_catalog(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector = _ThreeLevelConnector(SHOP_SCRIPT)
    monkeypatch.setattr(tool, "catalog_for", lambda *_: CATALOG)
    ctx = ToolContext(connectors=[connector])
    ctx.show_table("sales", "orders")

    text = tool.run_sql(ctx, "SELECT order_id FROM other.sales.orders")

    assert text.splitlines() == [
        "Not run. Fix these first:",
        "- Not allowed: catalog 'other' in other.sales.orders. This database's "
        "catalog is 'lake'; leave the catalog out or use it.",
    ]
    assert connector.executed == []
    assert ctx.sql_runs == 0


@pytest.mark.parametrize(
    "table", ["sales.orders", "lake.sales.orders", "LAKE.sales.orders"]
)
def test_run_sql_allows_the_bound_catalog_or_none(
    monkeypatch: pytest.MonkeyPatch, table: str
) -> None:
    connector = _ThreeLevelConnector("CREATE TABLE orders (order_id INTEGER);")
    monkeypatch.setattr(tool, "catalog_for", lambda *_: CATALOG)
    ctx = ToolContext(connectors=[connector])
    ctx.show_table("sales", "orders")

    check = tool.check_query(ctx, connector, f"SELECT order_id FROM {table}")

    assert check.problems == []


class _SQLServerConnector(SQLiteConnector):
    dialect = "tsql"
    requires_bound_catalog = True
    bound_catalog = "Shop"


class _FabricTsqlFallbackConnector(SQLiteConnector):
    dialect = "tsql"


@pytest.mark.parametrize(
    "table", ["[sales].[orders]", "[Shop].[sales].[orders]", "[shop].[sales].[orders]"]
)
def test_check_query_uses_the_sql_server_database_binding(
    monkeypatch: pytest.MonkeyPatch, table: str
) -> None:
    connector = _SQLServerConnector(SHOP_SCRIPT)
    monkeypatch.setattr(tool, "catalog_for", lambda *_: CATALOG)
    ctx = ToolContext(connectors=[connector])
    ctx.show_table("sales", "orders")

    assert tool.bound_catalog(connector) == "Shop"
    assert (
        tool.check_query(ctx, connector, f"SELECT order_id FROM {table}").problems == []
    )


def test_check_query_requires_a_sql_server_database_binding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector = _SQLServerConnector(SHOP_SCRIPT)
    monkeypatch.setattr(connector, "bound_catalog", None)
    monkeypatch.setattr(tool, "catalog_for", lambda *_: CATALOG)
    ctx = ToolContext(connectors=[connector])

    assert tool.check_query(ctx, connector, "SELECT 1").problems == [
        "Could not verify the SQL Server database binding."
    ]


def test_check_query_allows_tsql_connector_without_mandatory_bound_catalog(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fabric falls back to dialect 'tsql' without exposing bound_catalog."""
    connector = _FabricTsqlFallbackConnector(SHOP_SCRIPT)
    monkeypatch.setattr(tool, "catalog_for", lambda *_: CATALOG)
    ctx = ToolContext(connectors=[connector])
    ctx.show_table("sales", "orders")

    assert (
        tool.check_query(ctx, connector, "SELECT order_id FROM sales.orders").problems
        == []
    )


@pytest.mark.parametrize(
    ("query", "expected_fragment"),
    [
        (
            "SELECT OtherDb.dbo.fn_x(1) FROM (SELECT 1 AS dbo) AS otherdb",
            "Not allowed: catalog 'OtherDb'",
        ),
        (
            "SELECT OtherDb.dbo.fn_x(1) FROM (SELECT 1 AS Dbo) AS OtherDb",
            "Not allowed: catalog 'OtherDb'",
        ),
        (
            "SELECT O.order_id.value(1) FROM sales.orders AS o",
            "Not allowed: catalog 'O'",
        ),
        (
            "SELECT o.Order_id.value(1) FROM sales.orders AS o",
            "Not allowed: catalog 'o'",
        ),
        ("SELECT linked.Shop.dbo.fn_x(1).ToString()", "must omit the server name"),
        ("SELECT otherdb.dbo.fn_x(1)", "Not allowed: catalog 'otherdb'"),
        ("SELECT linked.Shop.dbo.fn_x(1)", "must omit the server name"),
        (
            "SELECT Other.dbo.fn_x(1) FROM sales.orders AS o "
            "WHERE EXISTS (SELECT 1 FROM sales.orders AS Other)",
            "Not allowed: catalog 'Other'",
        ),
        (
            "WITH Other AS (SELECT 1 AS x) "
            "SELECT Other.dbo.fn_x(1) FROM sales.orders AS o",
            "Not allowed: catalog 'Other'",
        ),
        (
            "SELECT Other.dbo.fn_x(1) FROM sales.orders AS Other",
            "Not allowed: catalog 'Other'",
        ),
        (
            "SELECT (SELECT OtherDb.dbo.fn_x(1)) "
            "UNION ALL "
            "SELECT (SELECT OtherDb.dbo.fn_x(1)) FROM (SELECT 1 AS dbo) AS OtherDb",
            "Not allowed: catalog 'OtherDb'",
        ),
        (
            "SELECT (SELECT OtherDb.dbo.fn_x(1)) FROM (SELECT 1 AS dbo) AS OtherDb "
            "UNION ALL "
            "SELECT (SELECT OtherDb.dbo.fn_x(1))",
            "Not allowed: catalog 'OtherDb'",
        ),
        (
            "WITH c(a) AS (SELECT 1 AS dbo) SELECT c.dbo.fn_x(1) FROM c",
            "Not allowed: catalog 'c'",
        ),
        (
            "SELECT d.dbo.fn_x(1) FROM (SELECT 1 AS dbo) AS d(payload)",
            "Not allowed: catalog 'd'",
        ),
        (
            "WITH c(dbo) AS (SELECT 1) SELECT c2.dbo.fn_x(1) FROM c AS c2(payload)",
            "Not allowed: catalog 'c2'",
        ),
        (
            "WITH c(payload) AS (SELECT * FROM sales.orders) "
            "SELECT c.dbo.value('(/r/@id)[1]', 'int') FROM c",
            "Not allowed: catalog 'c'",
        ),
        (
            "SELECT a.v FROM (SELECT 1 AS x) AS t "
            "CROSS APPLY (SELECT OtherDb.dbo.fn_x(1) AS v) AS a "
            "CROSS APPLY (SELECT 1 AS dbo) AS OtherDb",
            "Not allowed: catalog 'OtherDb'",
        ),
        (
            "SELECT a.dbo.fn_x(1) FROM sales.orders AS o "
            "CROSS APPLY (SELECT o.order_id AS payload) AS a",
            "Not allowed: catalog 'a'",
        ),
        (
            "SELECT a.dbo.fn_x(1) FROM sales.orders AS o "
            "OUTER APPLY (SELECT o.order_id AS payload) AS a",
            "Not allowed: catalog 'a'",
        ),
        (
            "SELECT a.payload.value('(/r/@id)[1]', 'int') FROM sales.orders AS o "
            "OUTER APPLY (SELECT o.order_id AS payload) AS a(z)",
            "Not allowed: catalog 'a'",
        ),
        (
            "SELECT a.dbo.fn_x(1) FROM sales.orders AS o "
            "CROSS APPLY (SELECT * FROM sales.orders) AS a",
            "Not allowed: catalog 'a'",
        ),
        (
            "SELECT OtherDb.dbo.STLeak() FROM sales.orders AS o "
            "CROSS APPLY (SELECT * FROM sales.orders) AS OtherDb",
            "Not allowed: catalog 'OtherDb'",
        ),
        (
            "SELECT OtherDb.dbo.value('(/r/@id)[1]', 'int') FROM sales.orders AS o "
            "CROSS APPLY (SELECT * FROM sales.orders) AS OtherDb",
            "Not allowed: catalog 'OtherDb'",
        ),
        (
            "SELECT OtherDb.dbo.STLeak() FROM sales.orders AS OtherDb",
            "Not allowed: catalog 'OtherDb'",
        ),
        (
            "SELECT a.payload.value('(/r/@id)[1]', 'int') FROM sales.orders AS o "
            "CROSS APPLY fn(o.order_id) AS a",
            "Not allowed: catalog 'a'",
        ),
    ],
)
def test_check_query_rejects_cross_database_and_server_function_calls(
    monkeypatch: pytest.MonkeyPatch, query: str, expected_fragment: str
) -> None:
    connector = _SQLServerConnector(SHOP_SCRIPT)
    monkeypatch.setattr(tool, "catalog_for", lambda *_: CATALOG)
    ctx = ToolContext(connectors=[connector])
    ctx.show_table("sales", "orders")

    problems = tool.check_query(ctx, connector, query).problems
    assert any(expected_fragment in p for p in problems), problems


@pytest.mark.parametrize(
    "query",
    [
        "SELECT o.order_id.STBuffer(1).ToString() FROM sales.orders AS o",
        "SELECT dbo.fn_x(1)",
        "SELECT Shop.dbo.fn_x(1)",
        "SELECT o.order_id.value('(/r/@id)[1]', 'int') FROM sales.orders AS o",
        "SELECT (SELECT OtherDb.dbo.fn_x(1)) FROM (SELECT 1 AS dbo) AS OtherDb",
        "WITH c(payload) AS (SELECT order_id FROM sales.orders) "
        "SELECT c.payload.value('(/r/@id)[1]', 'int') FROM c",
        "WITH c(payload) AS (SELECT order_id FROM sales.orders) "
        "SELECT c2.payload.value('(/r/@id)[1]', 'int') FROM c AS c2",
        "WITH c AS (SELECT order_id FROM sales.orders) "
        "SELECT c2.payload.value('(/r/@id)[1]', 'int') FROM c AS c2(payload)",
        "WITH c(x) AS (SELECT order_id FROM sales.orders) "
        "SELECT c2.payload.value('(/r/@id)[1]', 'int') FROM c AS c2(payload)",
        "SELECT d.payload.value('(/r/@id)[1]', 'int') "
        "FROM (SELECT order_id FROM sales.orders) AS d(payload)",
        "SELECT d.payload.value('(/r/@id)[1]', 'int') "
        "FROM ((SELECT order_id FROM sales.orders)) AS d(payload)",
        "WITH c(payload) AS ("
        "SELECT order_id FROM sales.orders "
        "UNION ALL "
        "SELECT order_id FROM sales.orders"
        ") SELECT c.payload.value('(/r/@id)[1]', 'int') FROM c",
        "WITH c(payload) AS (SELECT * FROM sales.orders) "
        "SELECT c.payload.value('(/r/@id)[1]', 'int') FROM c",
        "WITH c(x) AS (SELECT 1) SELECT a.v FROM c AS c2(payload) "
        "CROSS APPLY (SELECT c2.payload.value('(/r/@id)[1]', 'int') AS v) AS a",
        "SELECT a.payload.value('(/r/@id)[1]', 'int') FROM sales.orders AS o "
        "CROSS APPLY (SELECT o.order_id AS payload) AS a",
        "SELECT a.payload.value('(/r/@id)[1]', 'int') FROM sales.orders AS o "
        "OUTER APPLY (SELECT o.order_id AS payload) AS a",
        "SELECT a.order_id.value('(/r/@id)[1]', 'int') FROM sales.orders AS o "
        "CROSS APPLY (SELECT * FROM sales.orders) AS a",
        "SELECT a.order_id.value('(/r/@id)[1]', 'int') FROM sales.orders AS o "
        "CROSS APPLY (SELECT o2.* FROM sales.orders AS o2) AS a",
        "SELECT a.payload.value('(/r/@id)[1]', 'int') FROM (SELECT 1 AS x) AS t "
        "CROSS APPLY (SELECT * FROM (SELECT 1 AS payload) AS inner_t) AS a",
        "SELECT a.z.value('(/r/@id)[1]', 'int') FROM sales.orders AS o "
        "OUTER APPLY (SELECT o.order_id AS payload) AS a(z)",
        "SELECT b.v FROM sales.orders AS o "
        "CROSS APPLY (SELECT o.order_id AS payload) AS a "
        "CROSS APPLY (SELECT a.payload.value('(/r/@id)[1]', 'int') AS v) AS b",
    ],
)
def test_check_query_allows_local_and_bound_catalog_function_calls(
    monkeypatch: pytest.MonkeyPatch, query: str
) -> None:
    connector = _SQLServerConnector(SHOP_SCRIPT)
    monkeypatch.setattr(tool, "catalog_for", lambda *_: CATALOG)
    ctx = ToolContext(connectors=[connector])
    ctx.show_table("sales", "orders")

    assert tool.check_query(ctx, connector, query).problems == []


@pytest.mark.parametrize(
    "entity_source",
    [
        "OPENQUERY()",
        "OPENROWSET()",
        "OPENDATASOURCE().sales.orders",
    ],
)
def test_run_sql_refuses_sql_server_pass_through_functions(
    monkeypatch: pytest.MonkeyPatch, entity_source: str
) -> None:
    connector = _SQLServerConnector(SHOP_SCRIPT)
    monkeypatch.setattr(tool, "catalog_for", lambda *_: CATALOG)
    ctx = ToolContext(connectors=[connector])
    ctx.show_table("sales", "orders")

    text = tool.run_sql(ctx, f"SELECT order_id FROM {entity_source}")

    assert "Not allowed: SQL Server pass-through function" in text
    assert connector.executed == []
    assert ctx.sql_runs == 0


@pytest.mark.parametrize("catalog", ["CatalogB", "cataloga"])
def test_sql_server_catalog_scope_checks_the_exact_bound_name(catalog: str) -> None:
    reference = exp.Table(
        catalog=exp.to_identifier(catalog), this=exp.to_identifier("t")
    )
    statement = exp.select("*").from_(reference)

    assert tool.catalog_scope_problems(
        statement, "CatalogA", "tsql", case_sensitive=True
    )
    assert bool(tool.catalog_scope_problems(statement, "CatalogA", "tsql")) == (
        catalog == "CatalogB"
    )


def test_sql_server_catalog_scope_requires_local_relation_metadata() -> None:
    reference = exp.Table(
        catalog=exp.to_identifier("scope"),
        db=exp.to_identifier("scope"),
        this=exp.Dot(this=exp.to_identifier("s"), expression=exp.to_identifier("t")),
    )
    statement = exp.select("*").from_(reference)

    assert tool.catalog_scope_problems(statement, "scope", "tsql") == [
        "Not allowed: SQL Server table references must omit the server name."
    ]


@pytest.mark.parametrize(
    "shown, schema, owners, expected",
    [
        ("sales", "sales", ["archive", "sales"], True),
        ("sales", "SALES", ["archive", "sales"], True),
        ("sales", "archive", ["archive", "sales"], False),
        ("sales", None, ["sales"], True),
        ("sales", None, ["archive", "sales"], False),
        ("sales", None, [], False),
        (None, "sales", ["sales"], True),
        (None, "archive", ["archive", "sales"], False),
        (None, "archive", [], False),
        (None, None, ["archive", "sales"], True),
        (None, None, [], True),
    ],
)
def test_was_shown_matches_the_table_each_name_resolves_to(
    shown: str | None, schema: str | None, owners: list[str], expected: bool
) -> None:
    ctx = ToolContext(connectors=[])
    ctx.show_table(shown, "Orders")

    assert ctx.was_shown(schema, "orders", owners) is expected


@pytest.mark.parametrize(
    "shown, sql, problem",
    [
        (
            (None, "orders"),
            "SELECT amount FROM archive.orders",
            "Not in view: archive.orders. "
            "Retrieve it (its exact name works) before using it.",
        ),
        (
            ("archive", "orders"),
            "SELECT amount FROM orders",
            "Ambiguous: orders is in archive, sales. Name its schema.",
        ),
    ],
)
def test_run_sql_refuses_a_same_named_table_in_another_schema(
    monkeypatch: pytest.MonkeyPatch,
    shown: tuple[str | None, str],
    sql: str,
    problem: str,
) -> None:
    connector = SQLiteConnector(SHOP_SCRIPT)
    catalog = FakeCatalog(SHOP_CATALOG, {"orders": ["sales", "archive"]})
    monkeypatch.setattr(tool, "catalog_for", lambda *_: catalog)
    ctx = ToolContext(connectors=[connector])
    ctx.show_table(*shown)

    text = tool.run_sql(ctx, sql)

    assert text.splitlines() == ["Not run. Fix these first:", f"- {problem}"]
    assert connector.executed == []


def test_run_sql_returns_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    ctx, _ = _ctx(monkeypatch)
    text = tool.run_sql(ctx, "SELECT DISTINCT status FROM customers ORDER BY status;")
    assert text.splitlines() == ["2 rows", "status", "ACTIVE", "CHURNED"]
    assert ctx.sql_runs == 1


def test_run_sql_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_SQL_RUNS", "1")
    ctx, _ = _ctx(monkeypatch)
    tool.run_sql(ctx, "SELECT status FROM customers")
    assert "no run_sql calls left" in tool.run_sql(ctx, "SELECT amount FROM orders")


def test_stale_reviewed_sql_is_looked_up_once_per_episode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx, connector = _ctx(monkeypatch)
    calls: list[tuple[str, str]] = []

    def stale(database_name: str, sql: str) -> list[str]:
        calls.append((database_name, sql))
        return ["stale definition"]

    ctx.incompatible_reviewed_sql = stale
    for sql in ("SELECT amount FROM orders;", "SELECT amount FROM orders"):
        assert tool.run_sql(ctx, sql) == "Not run. Fix these first:\n- stale definition"
    assert calls == [("shop", "SELECT amount FROM orders")]
    assert connector.executed == []


def test_a_failed_stale_sql_lookup_does_not_block_the_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx, _ = _ctx(monkeypatch)
    calls = 0

    def unavailable(_database_name: str, _sql: str) -> list[str]:
        nonlocal calls
        calls += 1
        raise RuntimeError("store is down")

    ctx.incompatible_reviewed_sql = unavailable
    for _ in range(2):
        text = tool.run_sql(ctx, "SELECT DISTINCT status FROM customers")
        assert text.splitlines()[0] == "2 rows"
    assert calls == 2


def test_run_sql_reports_database_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    ctx, _ = _ctx(monkeypatch)
    text = tool.run_sql(ctx, "SELECT amount / FROM orders")
    assert "does not parse" in text or text.startswith("Error from the database")


def test_connector_for_prefers_the_target_database() -> None:
    first, second = SQLiteConnector(SHOP_SCRIPT), SQLiteConnector(SHOP_SCRIPT)
    second.database_name = "other"
    ctx = ToolContext([first, second], database_name="other")
    assert tool.connector_for(ctx) is second


def _shown(database_name: str, schema: str, name: str) -> dict:
    return {
        "id": f"{database_name}.{schema}.{name}",
        "database_name": database_name,
        "schema_name": schema,
        "name": name,
    }


def _connectors(*names: str) -> list[SQLiteConnector]:
    connectors = []
    for name in names:
        connector = SQLiteConnector(SHOP_SCRIPT)
        connector.database_name = name
        connectors.append(connector)
    return connectors


def test_connector_for_routes_by_the_tables_the_sql_reads() -> None:
    census, works = _connectors("census", "adventureworks")
    ctx = ToolContext(connectors=[census, works])
    for table in (
        _shown("census", "acs", "state_2014"),
        _shown("adventureworks", "main", "salesorderheader"),
        _shown("census", "acs", "county_2014"),
    ):
        ctx.seen_tables[table["id"]] = table

    assert tool.connector_for(ctx) is None
    sql = "SELECT SUM(totaldue) FROM main.salesorderheader"
    assert tool.connector_for(ctx, sql) is works
    assert tool.connector_for(ctx, "SELECT 1 FROM main.missing") is None


def test_a_name_in_two_databases_has_nowhere_to_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shop, works = _connectors("shop", "adventureworks")
    monkeypatch.setattr(tool, "catalog_for", lambda *_: CATALOG)
    ctx = show_shop_tables(ToolContext(connectors=[shop, works]))
    for table in (
        _shown("adventureworks", "main", "orders"),
        _shown("shop", "main", "orders"),
    ):
        ctx.seen_tables[table["id"]] = table
    sql = "SELECT COUNT(*) FROM orders"

    assert tool.connector_for(ctx, sql) is None
    assert tool.run_sql(ctx, sql).startswith(
        "Error: the tables this query reads are in more than one database "
        "(adventureworks, shop)"
    )
    ctx.database_name = "adventureworks"
    assert tool.connector_for(ctx, sql) is works


def test_catalog_for_loads_only_the_connectors_database(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ids_by_db = {"db_a": ["schema-a"], "db_b": ["schema-b"]}
    loaded: list[list[str]] = []
    monkeypatch.setattr(tool, "fetch_schema_ids_for_database", ids_by_db.__getitem__)
    monkeypatch.setattr(tool, "fetch_all_schema_ids", lambda: ["schema-a", "schema-b"])
    monkeypatch.setattr(
        tool, "get_schemas_by_ids", lambda ids: loaded.append(ids) or {"public": ids}
    )
    db_a, db_b = SQLiteConnector(SHOP_SCRIPT), SQLiteConnector(SHOP_SCRIPT)
    db_a.database_name, db_b.database_name = "db_a", "db_b"
    ctx = ToolContext([db_a, db_b])

    tool.catalog_for(ctx, db_a)
    tool.catalog_for(ctx, db_a)
    tool.catalog_for(ctx, db_b)

    assert loaded == [["schema-a"], ["schema-b"]]
    assert ctx.schemas == {
        "db_a": {"public": ["schema-a"]},
        "db_b": {"public": ["schema-b"]},
    }


def test_a_database_with_no_schemas_gets_an_empty_catalog_not_every_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(*_args: object) -> None:
        raise AssertionError("must not load schemas for a database that has none")

    monkeypatch.setattr(tool, "fetch_schema_ids_for_database", lambda _db: [])
    monkeypatch.setattr(tool, "fetch_all_schema_ids", lambda: ["schema-other"])
    monkeypatch.setattr(tool, "get_schemas_by_ids", fail)
    connector = SQLiteConnector(SHOP_SCRIPT)
    connector.database_name = "empty_db"
    ctx = ToolContext([connector])

    catalog = tool.catalog_for(ctx, connector)

    assert ctx.schemas == {"empty_db": {}}
    assert catalog.columns("orders", None) is None


def test_catalog_for_falls_back_to_every_schema_without_a_database_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tool, "fetch_all_schema_ids", lambda: ["schema-a", "schema-b"])
    monkeypatch.setattr(tool, "get_schemas_by_ids", lambda ids: {"public": ids})
    connector = SQLiteConnector(SHOP_SCRIPT)
    connector.database_name = None
    ctx = ToolContext([connector])

    tool.catalog_for(ctx, connector)

    assert ctx.schemas == {None: {"public": ["schema-a", "schema-b"]}}


GA_CATALOG = FakeCatalog(
    {"ga_sessions_*": ["visitId", "totals", "_TABLE_SUFFIX"], "visitors": ["id"]},
    owners={"ga_sessions_*": ["ga"], "visitors": ["ga"]},
)


@pytest.mark.parametrize(
    "table",
    [
        "ga_sessions_*",
        "ga_sessions_20170801",
        "ga_sessions_2017*",
        "ga_sessions_201708*",
    ],
)
def test_shards_and_partial_wildcards_check_as_the_wildcard_table(table: str) -> None:
    sql = f"SELECT visitId FROM `ga.{table}`"
    check = tool.check_sql(sql, "bigquery", GA_CATALOG)
    ctx = ToolContext(connectors=[])
    ctx.show_table("ga", "ga_sessions_*")

    assert check.problems == []
    assert tool.tables_not_shown(check.statement, ctx, GA_CATALOG) == []


def test_a_shard_name_without_a_wildcard_table_stays_unknown() -> None:
    check = tool.check_sql(
        "SELECT id FROM `ga.visitors_20170801`", "bigquery", GA_CATALOG
    )

    assert check.problems == ['Unknown table: "ga"."visitors_20170801"']


def test_an_unshown_wildcard_is_not_in_view_by_its_shard_name() -> None:
    check = tool.check_sql(
        "SELECT visitId FROM `ga.ga_sessions_20170801`", "bigquery", GA_CATALOG
    )

    problems = tool.tables_not_shown(
        check.statement, ToolContext(connectors=[]), GA_CATALOG
    )

    assert problems == [
        "Not in view: ga.ga_sessions_20170801. Retrieve it (its exact name works) "
        "before using it."
    ]


def test_sql_server_column_methods_use_the_catalog_original_spelling() -> None:
    from auto_ontology.catalog.model.schema import Schema

    owner = Schema(
        schema_tables_df=pd.DataFrame(
            [{"table_schema": "dbo", "table_name": "regions"}]
        ),
        schema_columns_df=pd.DataFrame(
            [
                {
                    "table_schema": "dbo",
                    "table_name": "regions",
                    "column_name": "Shape",
                    "data_type": "geometry",
                }
            ]
        ),
        is_creation_mode=False,
    )
    catalog = tool.SchemaCatalog({"dbo": owner})
    for column in ("shape", "Shape"):
        sql = f"SELECT r.{column}.STBuffer(1).ToString() FROM dbo.regions AS r"
        statement = tool.check_sql(sql, "tsql", catalog).statement
        assert statement is not None
        problems = tool.catalog_scope_problems(
            statement, "Shop", "tsql", schema_catalog=catalog
        )
        assert bool(problems) == (column != "Shape")


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT NEXT VALUE FOR sales.seq",
        "SELECT NEXT VALUE FOR OtherDb.dbo.seq",
    ],
)
def test_check_query_and_run_sql_reject_next_value_for_before_execution(
    monkeypatch: pytest.MonkeyPatch, sql: str
) -> None:
    connector = _SQLServerConnector(SHOP_SCRIPT)
    executed: list[str] = []
    monkeypatch.setattr(connector, "execute", lambda q, **_: executed.append(q))
    monkeypatch.setattr(tool, "catalog_for", lambda *_: CATALOG)
    ctx = ToolContext(connectors=[connector])
    ctx.show_table("sales", "orders")

    check = tool.check_query(ctx, connector, sql)
    assert check.problems
    assert any("NEXTVALUEFOR" in problem for problem in check.problems)

    result = tool.run_sql(ctx, sql)
    assert "NEXTVALUEFOR" in result
    assert executed == []

    assert (
        tool.check_query(
            ctx, connector, "SELECT order_id FROM [sales].[orders]"
        ).problems
        == []
    )


@pytest.mark.parametrize("sql", ["SELECT * FROM shop.dbo.t", "SELECT shop.dbo.fn(1)"])
def test_sql_server_catalog_binding_respects_server_collation(sql: str) -> None:
    connector = _SQLServerConnector(SHOP_SCRIPT)
    statement = parse_one(sql, read="tsql")
    assert not tool.sql_server_catalog_scope_problems(statement, connector)
    connector.catalog_case_sensitive = True
    assert tool.sql_server_catalog_scope_problems(statement, connector)


def _receiver_catalog(*, case_sensitive: bool) -> tool.SchemaCatalog:
    from auto_ontology.catalog.model.schema import Schema

    def owner(schema: str, pairs: list[tuple[str, str]]) -> Schema:
        columns = pd.DataFrame(
            [
                {
                    "table_schema": schema,
                    "table_name": table,
                    "column_name": column,
                    "data_type": "geometry",
                }
                for table, column in pairs
            ]
        )
        return Schema(
            schema_tables_df=columns[["table_schema", "table_name"]]
            .drop_duplicates()
            .copy(),
            schema_columns_df=columns,
            is_creation_mode=False,
        )

    return tool.SchemaCatalog(
        {
            "sales": owner("sales", [("Orders", "id"), ("orders", "shape")]),
            "archive": owner("archive", [("Orders", "shape")]),
            "Sales": owner("Sales", [("Orders", "shape")]),
        },
        identifier_case_sensitive=case_sensitive,
    )


@pytest.mark.parametrize(
    "table,case_sensitive,allowed",
    [
        ("sales.Orders", True, False),
        ("sales.orders", True, True),
        ("Sales.Orders", True, True),
        ("SALES.Orders", True, False),
        ("Orders", True, False),
        ("sales.Orders", False, False),
        ("ARCHIVE.orders", False, True),
        ("ARCHIVE.orders", True, False),
    ],
)
def test_column_method_requires_one_matching_table(
    table: str,
    case_sensitive: bool,
    allowed: bool,
) -> None:
    catalog = _receiver_catalog(case_sensitive=case_sensitive)
    for source in [table, f"(SELECT * FROM {table})"]:
        statement = parse_one(
            f"SELECT r.shape.STArea() FROM {source} AS r", read="tsql"
        )
        problems = tool.catalog_scope_problems(
            statement, "Shop", "tsql", schema_catalog=catalog
        )
        assert (not problems) == allowed


def test_column_method_cannot_borrow_another_tables_column(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector = _SQLServerConnector(SHOP_SCRIPT)
    catalog = _receiver_catalog(case_sensitive=True)
    monkeypatch.setattr(tool, "catalog_for", lambda *_: catalog)
    ctx = ToolContext(connectors=[connector])
    ctx.show_table("sales", "Orders")
    result = tool.run_sql(ctx, "SELECT r.shape.STArea() FROM sales.Orders AS r")
    assert "Not allowed: catalog" in result
    assert connector.executed == []


def test_column_method_uses_physical_schema_not_folded_catalog_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology.retrieval.data_access import graph_schemas

    monkeypatch.setattr(
        graph_schemas,
        "fetch_schemas_by_ids",
        lambda _: [
            {
                "database_name": "Shop",
                "table_schema": "Sales",
                "table_name": "Orders",
                "table_id": "t",
                "column_name": "shape",
                "column_id": "c",
                "data_type": "geometry",
            }
        ],
    )
    schemas = graph_schemas.get_schemas_by_ids(["s"])
    assert list(schemas) == ["sales"]
    catalog = tool.SchemaCatalog(schemas, identifier_case_sensitive=True)
    assert catalog.original_columns("Orders", "Sales") == {"shape"}
    assert catalog.original_columns("Orders", "sales") == set()
    for schema in ("Sales", "sales"):
        statement = parse_one(
            f"SELECT o.shape.STArea() FROM {schema}.Orders AS o", read="tsql"
        )
        problems = tool.catalog_scope_problems(
            statement, "Shop", "tsql", schema_catalog=catalog
        )
        assert bool(problems) == (schema != "Sales")


@pytest.mark.parametrize(
    "dialect, query",
    [
        ("bigquery", "SELECT bqutil.fn.median(x) FROM ds.t"),
        ("databricks", "SELECT system.ai.python_exec('1') FROM s.t"),
        ("trino", "SELECT other.u.my_func(x) FROM s.t"),
    ],
)
def test_non_tsql_catalog_scope_only_restricts_tables(dialect: str, query: str) -> None:
    assert not tool.catalog_scope_problems(
        parse_one(query, read=dialect), "local", dialect
    )
    assert tool.catalog_scope_problems(
        parse_one("SELECT * FROM other.s.t", read=dialect), "local", dialect
    )


def test_unqualified_receiver_suggests_schema() -> None:
    query = parse_one(
        "SELECT o.payload.value('(/a)[1]', 'int') FROM orders o", read="tsql"
    )
    problems = tool.catalog_scope_problems(
        query, "Shop", "tsql", schema_catalog=_receiver_catalog(case_sensitive=True)
    )
    assert "schema" in problems[0] and "orders" in problems[0]


def test_hierarchyid_getdescendant_on_verified_column_is_allowed() -> None:
    from auto_ontology.catalog.model.schema import Schema

    columns = pd.DataFrame(
        [
            {
                "table_schema": "dbo",
                "table_name": "nodes",
                "column_name": "path",
                "data_type": "hierarchyid",
            }
        ]
    )
    catalog = tool.SchemaCatalog(
        {
            "dbo": Schema(
                schema_tables_df=columns[["table_schema", "table_name"]]
                .drop_duplicates()
                .copy(),
                schema_columns_df=columns,
                is_creation_mode=False,
            )
        },
        identifier_case_sensitive=True,
    )
    query = parse_one(
        "SELECT n.path.GetDescendant(NULL, NULL) FROM dbo.nodes AS n", read="tsql"
    )
    assert (
        tool.catalog_scope_problems(query, "Shop", "tsql", schema_catalog=catalog) == []
    )


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT ft.[KEY] FROM FREETEXTTABLE(OtherDb.dbo.docs, body, 'needle') AS ft",
        "SELECT ct.[KEY] FROM CONTAINSTABLE(OtherDb.dbo.docs, body, 'needle') AS ct",
        "SELECT ft.[KEY] FROM dbo.orders CROSS APPLY FREETEXTTABLE(OtherDb.dbo.docs, body, 'needle') AS ft",
        "SELECT OtherDb.dbo.orders.id FROM dbo.orders",
    ],
)
def test_sql_server_table_function_and_four_part_column_foreign_catalogs_rejected(
    sql: str,
) -> None:
    connector = _SQLServerConnector(SHOP_SCRIPT)
    statement = parse_one(sql, read="tsql")
    problems = tool.sql_server_catalog_scope_problems(statement, connector)
    assert any("OtherDb" in problem for problem in problems)


def test_sql_server_table_function_same_or_unqualified_catalog_allowed() -> None:
    connector = _SQLServerConnector(SHOP_SCRIPT)
    for sql in (
        "SELECT ft.[KEY] FROM FREETEXTTABLE(Shop.dbo.docs, body, 'needle') AS ft",
        "SELECT ft.[KEY] FROM FREETEXTTABLE(dbo.docs, body, 'needle') AS ft",
        "SELECT SUM(dbo.orders.amount) FROM dbo.orders",
        "SELECT s.value FROM dbo.orders CROSS APPLY STRING_SPLIT(dbo.orders.tags, ',') AS s",
        "SELECT s.value FROM dbo.orders AS o CROSS APPLY STRING_SPLIT(o.tags, ',') AS s",
    ):
        statement = parse_one(sql, read="tsql")
        assert tool.sql_server_catalog_scope_problems(statement, connector) == []

    # Scalar TVF arguments with a four-part foreign column reference are still rejected.
    foreign_scalar_arg = parse_one(
        "SELECT s.value FROM dbo.orders CROSS APPLY STRING_SPLIT(OtherDb.dbo.orders.tags, ',') AS s",
        read="tsql",
    )
    problems = tool.sql_server_catalog_scope_problems(foreign_scalar_arg, connector)
    assert any("OtherDb" in problem for problem in problems)


@pytest.mark.parametrize(
    "sql",
    [
        """
        SELECT 1
        FROM (SELECT 1 AS id) AS a
        JOIN (SELECT 1 AS id) AS b
          ON OtherDb.dbo.fn_x(1) = 1
        CROSS JOIN (SELECT 1 AS dbo) AS OtherDb
        """,
        """
        SELECT 1
        FROM (
            dbo.orders AS a
            JOIN dbo.orders AS b
              ON OtherDb.dbo.fn_x(1) = 1
            CROSS JOIN (SELECT 1 AS dbo) AS OtherDb
        )
        """,
        """
        SELECT 1
        FROM (
            (dbo.orders AS a JOIN dbo.orders AS b ON OtherDb.dbo.fn_x(1) = 1)
            CROSS JOIN (SELECT 1 AS dbo) AS OtherDb
        )
        """,
        """
        SELECT 1
        FROM (SELECT 1 AS dbo) AS OtherDb
        JOIN (dbo.orders AS a JOIN dbo.orders AS b ON OtherDb.dbo.fn_x(1) = 1)
          ON 1 = 1
        """,
        """
        SELECT 1
        FROM (
            dbo.orders AS a
            CROSS APPLY (
                SELECT 1 AS ok
                FROM dbo.orders AS b
                JOIN dbo.orders AS c
                  ON OtherDb.dbo.fn_x(1) = 1
            ) AS z
        )
        CROSS JOIN (SELECT 1 AS dbo) AS OtherDb
        """,
        """
        SELECT 1
        FROM (
            dbo.orders AS a
            CROSS APPLY (
                SELECT OtherDb.dbo.fn_x(1) AS ok
            ) AS z
        )
        CROSS JOIN (SELECT 1 AS dbo) AS OtherDb
        """,
    ],
)
def test_sql_server_join_on_condition_cannot_use_out_of_scope_join_alias_to_exempt_foreign_call(
    sql: str,
) -> None:
    connector = _SQLServerConnector(SHOP_SCRIPT)
    bypass = parse_one(sql, read="tsql")
    problems = tool.sql_server_catalog_scope_problems(bypass, connector)
    assert any("OtherDb" in problem for problem in problems)

    # Column method on an earlier source in ON or CROSS APPLY stays allowed.
    for valid_sql in (
        """
        SELECT 1
        FROM (SELECT CAST('<a/>' AS xml) AS payload) AS o
        JOIN (SELECT 1 AS id) AS b
          ON o.payload.value('(/a)[1]', 'int') = b.id
        """,
        """
        SELECT 1
        FROM (
            (SELECT CAST('<a/>' AS xml) AS payload) AS o
            JOIN (SELECT 1 AS id) AS b
              ON o.payload.value('(/a)[1]', 'int') = b.id
        )
        """,
        """
        SELECT 1
        FROM (
            (SELECT CAST('<a/>' AS xml) AS payload) AS o
            CROSS APPLY (
                SELECT o.payload.value('(/a)[1]', 'int') AS v
            ) AS z
        )
        CROSS JOIN (SELECT 1 AS id) AS tail
        """,
    ):
        valid = parse_one(valid_sql, read="tsql")
        assert (
            tool.sql_server_catalog_scope_problems(
                valid, connector, schema_catalog=CATALOG
            )
            == []
        )
