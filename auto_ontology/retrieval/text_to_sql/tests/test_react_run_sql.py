# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pandas as pd
import pytest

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
    "sql, problem",
    [
        (
            "WITH clients AS (SELECT c.id FROM sales.clients c) SELECT id FROM clients",
            "Unknown table: sales.clients AS c",
        ),
        (
            "WITH orders AS (SELECT o.ammount FROM sales.orders o) SELECT * FROM orders",
            "Unknown column: o.ammount (did you mean: amount?)",
        ),
        (
            "WITH orders AS (SELECT orders.ammount FROM sales.orders) "
            "SELECT * FROM orders",
            "Unknown column: orders.ammount (did you mean: amount?)",
        ),
        (
            "WITH orders AS (SELECT 1 AS n) SELECT o.ammount FROM sales.orders o, orders",
            "Unknown column: o.ammount (did you mean: amount?)",
        ),
        (
            "SELECT * FROM (SELECT o.ammount FROM sales.orders o) orders",
            "Unknown column: o.ammount (did you mean: amount?)",
        ),
    ],
)
def test_a_qualified_table_sharing_a_cte_or_subquery_name_is_checked(
    sql: str, problem: str
) -> None:
    assert _problems(sql) == [problem]


# In Postgres, each reads the real ``customers``, where the CTE or subquery of that
# name is unknown.
_REAL_CUSTOMERS = [
    "SELECT c.{} FROM (WITH customers AS (SELECT 1 AS n) SELECT n FROM customers) x, "
    "customers c",
    "SELECT c.{} FROM (SELECT 1 AS n) AS customers, customers c",
    "WITH customers AS (SELECT c.{} FROM customers c) SELECT * FROM customers",
    "WITH customers AS (SELECT c.{} FROM customers c UNION SELECT 'x') "
    "SELECT * FROM customers",
]


@pytest.mark.parametrize("sql", _REAL_CUSTOMERS)
def test_a_table_is_checked_where_its_namesake_is_unknown(sql: str) -> None:
    right, wrong = sql.format("status"), sql.format("stattus")
    assert tool.check_sql(right, "postgres", CATALOG).problems == []
    assert tool.check_sql(wrong, "postgres", CATALOG).problems == [
        "Unknown column: c.stattus (did you mean: status?)"
    ]


@pytest.mark.parametrize(
    "sql",
    [
        *_REAL_CUSTOMERS,
        # In Postgres, a CTE reads itself only with RECURSIVE.
        "WITH customers AS (SELECT 'x' AS {0} UNION SELECT {0} FROM customers) "
        "SELECT * FROM customers",
    ],
)
def test_run_sql_refuses_an_unseen_table_despite_its_namesake(
    monkeypatch: pytest.MonkeyPatch, sql: str
) -> None:
    connector = SQLiteConnector(SHOP_SCRIPT)
    connector.dialect = "postgres"
    monkeypatch.setattr(tool, "catalog_for", lambda *_: CATALOG)

    text = tool.run_sql(ToolContext(connectors=[connector]), sql.format("status"))

    assert text.splitlines() == [
        "Not run. Fix these first:",
        "- Not in view: customers. Retrieve it (its exact name works) before using it.",
    ]


@pytest.mark.parametrize(
    ("dialect", "sql"),
    [
        # In a later CTE, a WITH further in and a UNION, and in any case.
        (
            "postgres",
            "WITH A AS (SELECT 1 AS n), b AS (SELECT n FROM a) "
            "SELECT (WITH c AS (SELECT n FROM b) SELECT MAX(b.n) FROM b CROSS JOIN c) "
            "UNION SELECT n FROM A",
        ),
        # RECURSIVE lets a CTE read a later one, and SQLite doesn't ask for it.
        (
            "postgres",
            "WITH RECURSIVE a AS (SELECT n FROM b), b AS (SELECT 1 AS n) "
            "SELECT n FROM a",
        ),
        (
            "sqlite",
            "WITH a AS (SELECT n FROM b), b AS (SELECT 1 AS n) SELECT n FROM a",
        ),
        # The whole UNION can be in parentheses.
        (
            "postgres",
            "WITH RECURSIVE a AS ((SELECT 1 AS n UNION ALL "
            "(SELECT n + 1 FROM a WHERE n < 5))) SELECT n FROM a",
        ),
        # SQL Server has no RECURSIVE.
        (
            "tsql",
            "WITH a AS (SELECT 1 AS n UNION ALL SELECT n + 1 FROM a WHERE n < 5) "
            "SELECT n FROM a",
        ),
        # DuckDB's ``recurring.t`` is all the rows of ``t`` so far.
        (
            "duckdb",
            "WITH RECURSIVE t(n) USING KEY (n) AS (SELECT 1 UNION ALL SELECT t.n + 1 "
            "FROM t JOIN recurring.t AS r ON r.n = t.n WHERE t.n < 3) SELECT n FROM t",
        ),
        (
            "databricks",
            "SELECT /*+ BROADCAST(a) */ o.amount FROM sales.orders o "
            "JOIN sales.customers a ON a.customer_id = o.cust_ref",
        ),
        (
            "databricks",
            "SELECT /*+ BROADCAST(a) */ o.amount FROM sales.orders o "
            "CROSS JOIN (SELECT 1 AS n) a",
        ),
        ("postgres", "SELECT a.n FROM generate_series(1, 3) AS a(n)"),
        # Trino can declare functions in WITH, and ClickHouse can name values there.
        (
            "trino",
            "WITH FUNCTION twice(x integer) RETURNS integer RETURN x * 2 "
            "WITH a AS (SELECT 1 AS n) SELECT twice(n) FROM a",
        ),
        # Trino refuses this one, but a model can write it.
        (
            "trino",
            "WITH RECURSIVE FUNCTION f() RETURNS integer RETURN "
            "(SELECT 1 FROM orders) SELECT order_id FROM orders",
        ),
        (
            "clickhouse",
            "WITH (SELECT MIN(amount), MAX(amount) FROM orders) AS (low, high) "
            "SELECT order_id FROM orders WHERE amount BETWEEN low AND high",
        ),
    ],
)
def test_what_is_no_real_table_is_not_reported(dialect: str, sql: str) -> None:
    assert tool.check_sql(sql, dialect, CATALOG).problems == []


@pytest.mark.parametrize(
    ("dialect", "sql"),
    [
        (
            "postgres",
            "WITH a AS (SELECT 1 AS n UNION ALL SELECT n + 1 FROM a WHERE n < 5) "
            "SELECT n FROM a",
        ),
        (
            "postgres",
            "WITH b AS (SELECT n FROM a), a AS (SELECT 1 AS n) SELECT n FROM b",
        ),
        ("snowflake", 'WITH "a" AS (SELECT 1 AS n) SELECT n FROM a'),
        ("sqlite", "SELECT 1 FROM (SELECT 1 AS n) AS a, a"),
    ],
)
def test_an_unknown_table_is_reported_despite_its_namesake(
    dialect: str, sql: str
) -> None:
    assert tool.check_sql(sql, dialect, CATALOG).problems == [
        "Unknown table: a (a CTE or subquery has this name, but cannot be read there)"
    ]


# Every dialect that a connector picks by itself.
_DIALECTS = {
    *("bigquery", "clickhouse", "databricks", "doris", "dremio", "duckdb", "exasol"),
    *("fabric", "hive", "mysql", "oracle", "postgres", "presto", "redshift"),
    *("singlestore", "snowflake", "spark", "sqlite", "starrocks", "teradata"),
    *("trino", "tsql"),
}


def _unseen(sql: str, dialect: str) -> list[str]:
    """What a query reads that no ``retrieve`` showed, once its names are known."""
    check = tool.check_sql(sql, dialect, CATALOG)
    assert check.problems == []
    return tool.tables_not_shown(
        check.statement, ToolContext(connectors=[]), CATALOG, dialect
    )


@pytest.mark.parametrize(
    ("sql", "reads_the_cte"),
    [
        # A CTE built from the table that has its name.
        (
            "WITH customers AS (SELECT status FROM customers) "
            "SELECT status FROM customers",
            set(),
        ),
        # A CTE that reads itself, without RECURSIVE.
        (
            "WITH customers AS (SELECT 'x' AS status UNION ALL "
            "SELECT status FROM customers) SELECT status FROM customers",
            {"fabric", "oracle", "snowflake", "sqlite", "tsql"},
        ),
        # A CTE that reads a later one.
        (
            "WITH a AS (SELECT status FROM customers), "
            "customers AS (SELECT 'x' AS status) SELECT status FROM a",
            {"clickhouse", "hive", "sqlite", "teradata"},
        ),
        (
            "WITH RECURSIVE a AS (SELECT status FROM customers), "
            "customers AS (SELECT 'x' AS status) SELECT status FROM a",
            {
                "bigquery",
                "clickhouse",
                "hive",
                "mysql",
                "postgres",
                "sqlite",
                "teradata",
            },
        ),
        # In MariaDB, the branch that reads the CTE can come first.
        (
            "WITH RECURSIVE customers AS (SELECT status FROM customers UNION ALL "
            "SELECT 'x' AS status) SELECT status FROM customers",
            {"mysql"},
        ),
        # In DuckDB, only the last branch of a UNION can read its CTE.
        (
            "WITH RECURSIVE customers AS (SELECT 'x' AS status UNION ALL SELECT status "
            "FROM customers UNION ALL SELECT 'y') SELECT status FROM customers",
            _DIALECTS - {"duckdb"},
        ),
        (
            "WITH RECURSIVE customers AS (SELECT 'x' AS status EXCEPT DISTINCT "
            "SELECT status FROM customers) SELECT status FROM customers",
            _DIALECTS - {"duckdb"},
        ),
        (
            "WITH RECURSIVE customers AS (SELECT 'x' AS status UNION ALL BY NAME "
            "SELECT status FROM customers) SELECT status FROM customers",
            _DIALECTS - {"duckdb"},
        ),
        # Only DuckDB reads itself by this name; elsewhere it is a schema's table.
        (
            "WITH RECURSIVE customers AS (SELECT 'x' AS status UNION ALL "
            "SELECT status FROM recurring.customers) SELECT status FROM customers",
            {"duckdb"},
        ),
        (
            "WITH RECURSIVE customers AS (SELECT 'x' AS status UNION ALL SELECT 'y') "
            "SELECT status FROM recurring.customers",
            set(),
        ),
    ],
)
def test_an_unseen_table_is_refused_where_the_database_reads_it(
    sql: str, reads_the_cte: set[str]
) -> None:
    assert {d for d in _DIALECTS if _unseen(sql, d)} == _DIALECTS - reads_the_cte


def test_the_name_of_a_value_does_not_hide_a_table() -> None:
    sql = "WITH 5 AS customers SELECT status FROM customers"
    assert _unseen(sql, "clickhouse") == [
        "Not in view: customers. Retrieve it (its exact name works) before using it."
    ]


@pytest.mark.parametrize(
    ("dialect", "same"),
    [
        *[("postgres", False), ("snowflake", False), ("oracle", False)],
        *[("duckdb", True), ("teradata", True), ("dremio", True)],
    ],
)
def test_quotes_keep_the_case_of_a_name_in_some_databases(
    dialect: str, same: bool
) -> None:
    sql = 'WITH "Customers" AS (SELECT 1 AS n) SELECT c.status FROM customers c'

    assert (_unseen(sql, dialect) == []) is same


@pytest.mark.parametrize("dialect", sorted(_DIALECTS))
def test_only_clickhouse_always_tells_names_apart_by_case(dialect: str) -> None:
    sql = "WITH Customers AS (SELECT 1 AS n) SELECT c.status FROM customers c"

    assert (_unseen(sql, dialect) == []) is (dialect != "clickhouse")


@pytest.mark.parametrize("cte", ["orders", "spend"])
@pytest.mark.parametrize(
    "sql",
    [
        # The CTE takes over the alias its table had inside it.
        "WITH {cte} AS (SELECT SUM(o.amount) AS spent FROM sales.orders o) "
        "SELECT o.spent FROM {cte} o",
        # Two CTEs give different tables the same alias.
        "WITH {cte} AS (SELECT t.amount FROM sales.orders t), "
        "active AS (SELECT t.status FROM sales.customers t) "
        "SELECT {cte}.amount FROM {cte} CROSS JOIN active",
        # ``c`` is the outer table in one subquery and a table of its own in the next.
        "WITH {cte} AS (SELECT order_id AS n FROM sales.orders) "
        "SELECT c.status FROM sales.customers c WHERE EXISTS "
        "(SELECT 1 FROM {cte} WHERE {cte}.n = c.customer_id) AND EXISTS "
        "(SELECT 1 FROM sales.orders c WHERE c.amount > 0)",
        # The CTE is joined in parentheses.
        "WITH {cte} AS (SELECT o.order_id AS n FROM sales.orders o) "
        "SELECT {cte}.n FROM ({cte} CROSS JOIN sales.customers)",
    ],
)
def test_a_qualifier_is_looked_up_in_its_own_select(sql: str, cte: str) -> None:
    assert _problems(sql.format(cte=cte)) == []


@pytest.mark.parametrize(
    "dialect, source",
    [
        ("postgres", "(sales.customers c CROSS JOIN sales.orders o)"),
        ("postgres", "(sales.orders o CROSS JOIN (SELECT 'active' AS status) c)"),
        ("postgres", "(sales.orders o CROSS JOIN sales.customers) AS c"),
        (
            "postgres",
            "sales.orders x JOIN sales.orders o JOIN sales.customers c "
            "ON c.customer_id = o.cust_ref ON o.order_id = x.order_id",
        ),
        ("clickhouse", "sales.customers AS c FINAL"),
        ("spark", "sales.orders o LATERAL VIEW explode(array('active')) c AS status"),
    ],
)
def test_an_alias_hides_the_same_one_outside_its_select(
    dialect: str, source: str
) -> None:
    sql = (
        "SELECT 1 FROM sales.orders c WHERE EXISTS "
        f"(SELECT 1 FROM {source} WHERE c.status = 'active')"
    )
    assert tool.check_sql(sql, dialect, CATALOG).problems == []


def test_a_subquery_hides_its_tables() -> None:
    """So ``c`` is the orders outside it, not the customers in it."""
    sql = (
        "SELECT 1 FROM sales.orders c WHERE EXISTS (SELECT 1 FROM (SELECT o.amount "
        "FROM sales.orders o CROSS JOIN sales.customers c) WHERE c.{} IS NULL)"
    )
    right, wrong = sql.format("amount"), sql.format("status")
    assert tool.check_sql(right, "postgres", CATALOG).problems == []
    assert tool.check_sql(wrong, "postgres", CATALOG).problems == [
        "Unknown column: c.status"
    ]


@pytest.mark.parametrize(
    "join",
    [
        "sales.customers c JOIN sales.orders o ON o.cust_ref = c.customer_id",
        "sales.customers c CROSS JOIN LATERAL (SELECT c.customer_id) o",
    ],
)
def test_an_aliased_join_can_name_its_own_tables(join: str) -> None:
    sql = f"SELECT 1 FROM ({join}) AS x CROSS JOIN sales.orders c"
    assert tool.check_sql(sql, "postgres", CATALOG).problems == []


@pytest.mark.parametrize(
    "inner",
    [
        "SELECT 1 FROM sales.customers c CROSS JOIN (SELECT {column}) x",
        "SELECT 1 FROM sales.customers c CROSS JOIN (SELECT 1 UNION SELECT {column}) x",
        "SELECT 1 FROM sales.customers c CROSS JOIN LATERAL (SELECT {column}) x",
    ],
)
@pytest.mark.parametrize(
    "column, problems",
    [
        ("c.amount", []),
        ("c.status", []),
        ("c.region", ["Unknown column: c.region"]),
    ],
)
def test_a_query_in_from_may_name_the_sources_beside_it(
    inner: str, column: str, problems: list[str]
) -> None:
    """Which ``c`` it means depends on the database and on LATERAL."""
    sql = f"SELECT 1 FROM sales.orders c WHERE EXISTS ({inner.format(column=column)})"
    assert _problems(sql) == problems


@pytest.mark.parametrize(
    "sql, problem",
    [
        (
            "SELECT o.ammount FROM (orders o CROSS JOIN customers)",
            "Unknown column: o.ammount (did you mean: amount?)",
        ),
        # The table's name, though the query gives it an alias.
        (
            "SELECT orders.ammount FROM orders o",
            "Unknown column: orders.ammount (did you mean: amount?)",
        ),
    ],
)
def test_an_unknown_qualified_column_is_found_in_its_source(
    sql: str, problem: str
) -> None:
    assert _problems(sql) == [problem]


@pytest.mark.parametrize(
    "ctes",
    ["x AS (SELECT {})", "x AS (WITH y AS (SELECT {}) SELECT 1 FROM y)"],
)
def test_a_cte_cannot_name_the_sources_of_its_query(ctes: str) -> None:
    """It can name those of the queries around that one."""
    sql = (
        f"SELECT 1 FROM orders c WHERE EXISTS (WITH {ctes} "
        "SELECT 1 FROM x CROSS JOIN customers c)"
    )
    assert _problems(sql.format("c.amount")) == []
    assert _problems(sql.format("c.status")) == ["Unknown column: c.status"]


@pytest.mark.parametrize(
    "sql",
    [
        # The nearest ``c`` has no such column, but the next one has.
        "SELECT 1 FROM orders c WHERE EXISTS "
        "(SELECT 1 FROM customers c WHERE EXISTS (SELECT c.amount))",
        "WITH c AS (SELECT SUM(amount) AS spent FROM orders) SELECT 1 FROM c "
        "WHERE EXISTS (SELECT 1 FROM customers c WHERE c.spent > 0)",
        "SELECT 1 FROM orders c WHERE EXISTS (SELECT 1 FROM customers x "
        "JOIN customers y ON y.customer_id = c.cust_ref JOIN customers c ON true)",
        # SQLite also finds the tables of a join that has an alias.
        "SELECT 1 FROM orders c WHERE EXISTS (SELECT 1 FROM "
        "(customers c CROSS JOIN orders o) AS x WHERE c.status IS NOT NULL)",
        # After a UNION, ORDER BY can name what its branches read.
        "SELECT 1 FROM customers c WHERE c.customer_id IN (SELECT c.cust_ref "
        "FROM orders c UNION SELECT c.order_id FROM orders c ORDER BY c.cust_ref)",
    ],
)
def test_a_column_the_database_finds_is_not_reported(
    monkeypatch: pytest.MonkeyPatch, sql: str
) -> None:
    ctx = ToolContext(connectors=[SQLiteConnector(SHOP_SCRIPT)])
    show_shop_tables(ctx)
    monkeypatch.setattr(tool, "catalog_for", lambda *_: CATALOG)

    assert "rows" in tool.run_sql(ctx, sql).splitlines()[0]


@pytest.mark.parametrize(
    "sql",
    [
        "WITH d AS (SELECT c.status FROM sales.customers c) "
        "SELECT c.tag FROM d CROSS JOIN UNNEST([STRUCT('a' AS tag)]) AS c",
        "SELECT 1 FROM sales.customers c WHERE EXISTS "
        "(SELECT 1 FROM UNNEST([STRUCT('a' AS tag)]) AS c WHERE c.tag = 'a')",
    ],
)
def test_an_unnested_value_hides_a_table_with_its_alias(sql: str) -> None:
    assert tool.check_sql(sql, "bigquery", CATALOG).problems == []


@pytest.mark.parametrize(
    ("dialect", "source"),
    [
        ("bigquery", "UNNEST(SPLIT({})) AS c"),
        ("postgres", "LATERAL (SELECT {} AS tag) AS c"),
        ("snowflake", "LATERAL FLATTEN(input => {}) AS c"),
        ("databricks", "sales.orders LATERAL VIEW explode({}) c AS tag"),
    ],
)
def test_an_alias_is_unknown_in_what_it_names(dialect: str, source: str) -> None:
    """There, ``c`` is still the table outside."""
    sql = f"SELECT 1 FROM sales.customers c WHERE EXISTS (SELECT 1 FROM {source})"
    assert tool.check_sql(sql.format("c.status"), dialect, CATALOG).problems == []
    assert tool.check_sql(sql.format("c.email"), dialect, CATALOG).problems == [
        "Unknown column: c.email"
    ]


def test_a_function_declared_in_with_has_names_of_its_own() -> None:
    sql = (
        "WITH FUNCTION twice(x integer) RETURNS integer RETURN x * 2 "
        "SELECT twice({}) FROM sales.orders"
    )
    right, wrong = sql.format("amount"), sql.format("ammount")
    assert tool.check_sql(right, "trino", CATALOG).problems == []
    assert tool.check_sql(wrong, "trino", CATALOG).problems == [
        "Unknown column: ammount (did you mean: amount?)"
    ]


def test_a_pivot_can_use_the_alias_of_its_table() -> None:
    sql = (
        "SELECT 1 FROM sales.customers c WHERE EXISTS (SELECT 1 FROM "
        "sales.orders c PIVOT(SUM(c.amount) FOR c.cust_ref IN (1)))"
    )
    assert tool.check_sql(sql, "databricks", CATALOG).problems == []


def test_a_pivot_sharing_a_cte_name_is_not_checked() -> None:
    """SQLGlot keeps ``c`` on the pivot, so no source of the SELECT has the name."""
    sql = (
        "WITH c AS (SELECT 1 AS n), d AS (SELECT c.status FROM sales.customers c) "
        "SELECT c.total FROM d CROSS JOIN sales.orders "
        "PIVOT(SUM(amount) FOR cust_ref IN (1)) AS c (order_id, discount, total)"
    )
    assert tool.check_sql(sql, "snowflake", CATALOG).problems == []


def test_a_database_qualified_table_sharing_a_cte_name_is_checked() -> None:
    """``shop..orders`` leaves out only the schema: it is still a real table."""
    sql = "WITH orders AS (SELECT 1 AS n) SELECT o.ammount FROM shop..orders o, orders"
    problems = tool.check_sql(sql, "snowflake", CATALOG).problems
    assert problems == ["Unknown column: o.ammount (did you mean: amount?)"]


@pytest.mark.parametrize("cte", ["orders", "spend"])
def test_a_reused_alias_does_not_hide_an_unknown_column(cte: str) -> None:
    problems = _problems(
        f"WITH {cte} AS (SELECT o.ammount AS spent FROM sales.orders o) "
        f"SELECT o.spent FROM {cte} o"
    )
    assert problems == ["Unknown column: o.ammount (did you mean: amount?)"]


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


def test_run_sql_goes_by_the_rules_of_its_database(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In SQLite, a CTE can read a later one, so this does not read the table."""
    monkeypatch.setattr(tool, "catalog_for", lambda *_: CATALOG)
    ctx = ToolContext(connectors=[SQLiteConnector(SHOP_SCRIPT)])

    text = tool.run_sql(
        ctx,
        "WITH a AS (SELECT status FROM customers), "
        "customers AS (SELECT 'x' AS status) SELECT status FROM a",
    )
    assert text.splitlines() == ["1 rows", "status", "x"]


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


_TWO_SCHEMAS = tool.SchemaCatalog(
    {
        "sales": _StubSchema(
            {"orders": ["order_id", "amount"], "customers": ["customer_id"]}
        ),
        "archive": _StubSchema({"orders": ["order_id", "archived_at"]}),
    }
)


@pytest.mark.parametrize(
    "column, problems",
    [
        ("sales.orders.amount", []),
        ("archive.orders.archived_at", []),
        (
            "sales.orders.ammount",
            ["Unknown column: orders.ammount (did you mean: amount?)"],
        ),
        # Only the other schema's table has these.
        ("archive.orders.amount", ["Unknown column: orders.amount"]),
        ("sales.orders.archived_at", ["Unknown column: orders.archived_at"]),
        # Without a qualifier, it can be in either.
        ("amount", []),
        ("archived_at", []),
        ("ammount", ["Unknown column: ammount (did you mean: amount?)"]),
    ],
)
def test_same_named_tables_joined_without_aliases(
    column: str, problems: list[str]
) -> None:
    sql = (
        f"SELECT {column} FROM sales.orders JOIN archive.orders "
        "ON archive.orders.order_id = sales.orders.order_id"
    )
    assert tool.check_sql(sql, "postgres", _TWO_SCHEMAS).problems == problems


def test_a_column_can_be_in_an_unknown_table_beside_its_namesake() -> None:
    sql = "SELECT refunded_at FROM returns.orders CROSS JOIN sales.orders"
    assert tool.check_sql(sql, "postgres", _TWO_SCHEMAS).problems == [
        "Unknown table: returns.orders"
    ]


def test_a_schema_qualified_column_prefers_the_table_with_its_schema() -> None:
    """``orders`` alone may be either schema's, so it has the columns of both."""
    sql = "SELECT archive.orders.amount FROM orders CROSS JOIN archive.orders"
    problems = tool.check_sql(sql, "postgres", _TWO_SCHEMAS).problems
    assert problems == ["Unknown column: orders.amount"]


def test_a_schema_qualified_column_does_not_mean_an_alias() -> None:
    """In the subquery ``orders`` is the customers, but ``sales.orders`` is not."""
    sql = (
        "SELECT 1 FROM sales.orders WHERE EXISTS "
        "(SELECT 1 FROM sales.customers orders WHERE sales.orders.status = 'x')"
    )
    problems = tool.check_sql(sql, "postgres", CATALOG).problems
    assert problems == ["Unknown column: orders.status"]


@pytest.mark.parametrize(
    "sql",
    [
        # The outer query's table, named where the other schema's is nearer.
        "SELECT 1 FROM sales.orders WHERE EXISTS (SELECT 1 FROM archive.orders "
        "WHERE archive.orders.order_id = sales.orders.order_id "
        "AND sales.orders.amount > 0)",
        # The same, where another table has its name as an alias.
        "SELECT 1 FROM sales.orders WHERE EXISTS (SELECT 1 FROM sales.customers orders "
        "WHERE orders.customer_id = sales.orders.order_id)",
        # FROM leaves out the schema that the column names.
        "WITH old AS (SELECT archived_at FROM archive.orders) "
        "SELECT sales.orders.amount FROM orders CROSS JOIN old",
    ],
)
def test_a_schema_qualified_column_reads_that_schemas_table(sql: str) -> None:
    assert tool.check_sql(sql, "postgres", _TWO_SCHEMAS).problems == []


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
            ("sales", "orders"),
            "WITH orders AS (SELECT amount FROM archive.orders) "
            "SELECT amount FROM orders",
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
