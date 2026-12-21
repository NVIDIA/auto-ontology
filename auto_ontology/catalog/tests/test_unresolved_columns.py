# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for find_unresolved_columns."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from auto_ontology.catalog.parsers.unresolved_columns import find_unresolved_columns


def _schemas() -> dict:
    rows = [
        ("orders", "id"),
        ("orders", "customer_id"),
        ("orders", "amount"),
        ("customers", "id"),
        ("customers", "name"),
    ]
    df = pd.DataFrame(rows, columns=["table_name", "column_name"])
    return {"sales": SimpleNamespace(columns_df=df)}


@pytest.mark.parametrize(
    ("sql", "expected"),
    [
        (
            "SELECT SUM(CASE WHEN missing >= 20 THEN amount END) AS bulk "
            "FROM sales.orders",
            ["missing"],
        ),
        ("SELECT o.missing FROM sales.orders AS o", ["o.missing"]),
        (
            "SELECT name, missing FROM orders o JOIN customers c "
            "ON o.customer_id = c.id",
            ["missing"],
        ),
        ("WITH t AS (SELECT customer_id FROM orders) SELECT total FROM t", ["total"]),
        (
            "WITH t AS (SELECT missing FROM orders) SELECT missing FROM t",
            ["missing"],
        ),
        ("SELECT d.nope FROM (SELECT SUM(amount) AS tot FROM orders) AS d", ["d.nope"]),
        (
            "SELECT d.missing FROM (SELECT missing FROM orders) AS d",
            ["missing"],
        ),
        ("SELECT id FROM orders UNION ALL SELECT nope FROM customers", ["nope"]),
        ("SELECT id FROM customers WHERE id IN (SELECT nope FROM orders)", ["nope"]),
        (
            "SELECT id FROM customers c WHERE EXISTS "
            "(SELECT 1 FROM orders o WHERE o.customer_id = zzz)",
            ["zzz"],
        ),
        ("SELECT missing AS missing FROM orders", ["missing"]),
        ("SELECT amount AS total FROM orders WHERE total > 1", ["total"]),
        ("SELECT amount AS missing, missing FROM orders", ["missing"]),
        (
            "SELECT orders.foo FROM orders JOIN other ON orders.id = other.id",
            ["orders.foo"],
        ),
        (
            "SELECT sales.orders.missing FROM sales.orders",
            ["orders.missing"],
        ),
    ],
    ids=[
        "bare",
        "qualified",
        "join",
        "cte-output",
        "cte-does-not-see-enclosing-output",
        "derived-output",
        "derived-does-not-see-enclosing-output",
        "union-branch",
        "in-subquery",
        "correlated-subquery",
        "self-alias",
        "alias-in-where",
        "alias-name-collision",
        "qualified-beside-unknown-table",
        "schema-qualified-column",
    ],
)
def test_reports_columns_the_catalog_rules_out(sql: str, expected: list[str]) -> None:
    assert find_unresolved_columns(sql, "postgres", _schemas()) == expected


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT SUM(CASE WHEN customer_id >= 20 THEN amount END) AS bulk "
        "FROM sales.orders",
        "SELECT SUM(amount) AS total FROM orders GROUP BY customer_id ORDER BY total",
        "SELECT customer_id, SUM(amount) AS total FROM orders "
        "GROUP BY customer_id HAVING total > 1",
        "WITH t AS (SELECT customer_id, SUM(amount) AS tot FROM orders GROUP BY 1) "
        "SELECT tot FROM t",
        "WITH t(a) AS (SELECT amount FROM orders) SELECT a FROM t",
        "SELECT d.a FROM (SELECT amount FROM orders) AS d(a)",
        "WITH t AS (SELECT * FROM orders) SELECT anything FROM t",
        "SELECT foo FROM orders JOIN other ON orders.id = other.id",
        "SELECT amount FROM elsewhere.orders",
        "SELECT id FROM customers c WHERE EXISTS "
        "(SELECT 1 FROM orders o WHERE o.customer_id = c.id AND name <> '')",
        "SELECT c.name, x.m FROM customers c CROSS JOIN LATERAL "
        "(SELECT MAX(amount) AS m FROM orders o WHERE o.customer_id = c.id) AS x",
        "SELECT amount, g FROM orders, generate_series(1, 3) AS g",
        "SELECT amount, ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY amount) "
        "AS rn FROM orders",
        "SELECT amount FROM orders JOIN customers USING (id)",
        'SELECT "Amount" FROM orders',
        "SELECT o.*, COUNT(*) FILTER (WHERE amount > 1) FROM orders AS o GROUP BY 1",
    ],
    ids=[
        "valid",
        "order-by-alias",
        "having-alias",
        "cte",
        "cte-column-aliases",
        "derived-column-aliases",
        "star-source",
        "unknown-table",
        "unknown-schema",
        "correlated-outer-column",
        "lateral",
        "table-function",
        "window",
        "using",
        "case-insensitive",
        "star-and-filter",
    ],
)
def test_stays_silent_when_nothing_is_proven_missing(sql: str) -> None:
    assert find_unresolved_columns(sql, "postgres", _schemas()) == []


@pytest.mark.parametrize(
    ("dialect", "sql"),
    [
        ("sqlite", "SELECT amount AS total FROM orders WHERE total > 1"),
        (
            "sqlite",
            "SELECT o.amount AS total FROM orders o JOIN customers c ON total = c.id",
        ),
        ("duckdb", "SELECT amount + 1 AS total FROM orders WHERE total > 1"),
    ],
    ids=["sqlite-where-alias", "sqlite-join-on-alias", "duckdb-where-alias"],
)
def test_dialect_specific_output_alias_visibility(dialect: str, sql: str) -> None:
    assert find_unresolved_columns(sql, dialect, _schemas()) == []


@pytest.mark.parametrize(
    ("dialect", "expected"),
    [
        ("duckdb", []),
        ("snowflake", []),
        ("redshift", []),
        ("databricks", []),
        ("starrocks", []),
        ("postgres", ["a"]),
    ],
)
def test_lateral_column_alias_visibility(dialect: str, expected: list[str]) -> None:
    sql = "SELECT amount AS a, a + 1 AS b FROM orders"
    assert find_unresolved_columns(sql, dialect, _schemas()) == expected


@pytest.mark.parametrize("dialect", ["duckdb", "snowflake", "redshift", "databricks"])
def test_lateral_column_alias_must_be_defined_earlier(dialect: str) -> None:
    sql = "SELECT a + 1 AS b, amount AS a FROM orders"
    assert find_unresolved_columns(sql, dialect, _schemas()) == ["a"]


@pytest.mark.parametrize(
    ("sql", "expected"),
    [
        ("SELECT a + 1 AS b, amount AS a FROM orders", []),
        ("SELECT a AS a FROM orders", ["a"]),
        ("SELECT amount AS a, orders.a FROM orders", ["orders.a"]),
        ("SELECT amount AS a FROM orders WHERE a > 0", ["a"]),
    ],
)
def test_starrocks_select_alias_visibility(sql: str, expected: list[str]) -> None:
    assert find_unresolved_columns(sql, "starrocks", _schemas()) == expected


@pytest.mark.parametrize(
    ("dialect", "name"),
    [
        ("sqlite", "rowid"),
        ("sqlite", "oid"),
        ("sqlite", "_rowid_"),
        ("postgres", "ctid"),
        ("postgres", "xmin"),
        ("postgres", "xmax"),
        ("postgres", "cmin"),
        ("postgres", "cmax"),
        ("postgres", "tableoid"),
        ("oracle", "rowid"),
        ("oracle", "rownum"),
    ],
)
def test_dialect_pseudo_columns_are_not_reported(dialect: str, name: str) -> None:
    references = [name]
    if not (dialect == "oracle" and name == "rownum"):
        references.append(f"orders.{name}")
    sql = f"SELECT {', '.join(references)} FROM orders"
    assert find_unresolved_columns(sql, dialect, _schemas()) == []


@pytest.mark.parametrize(
    ("dialect", "name"),
    [("sqlite", "rowid"), ("postgres", "ctid"), ("oracle", "rowid")],
)
def test_source_pseudo_columns_do_not_escape_derived_tables(
    dialect: str, name: str
) -> None:
    derived = f"SELECT {name}, d.{name} FROM (SELECT amount FROM orders) AS d"
    cte = f"WITH t AS (SELECT amount FROM orders) SELECT {name}, t.{name} FROM t"
    assert find_unresolved_columns(derived, dialect, _schemas()) == [
        name,
        f"d.{name}",
    ]
    assert find_unresolved_columns(cte, dialect, _schemas()) == [name, f"t.{name}"]


def test_oracle_rownum_belongs_to_each_query_block() -> None:
    sql = "SELECT rownum FROM (SELECT amount FROM orders) d"
    assert find_unresolved_columns(sql, "oracle", _schemas()) == []


def test_alias_name_inside_aggregate_is_an_input_column() -> None:
    sql = "SELECT amount AS missing FROM orders GROUP BY amount HAVING SUM(missing) > 1"
    assert find_unresolved_columns(sql, "duckdb", _schemas()) == ["missing"]


def test_an_empty_catalog_verifies_nothing() -> None:
    assert find_unresolved_columns("SELECT missing FROM orders", "postgres", {}) == []
