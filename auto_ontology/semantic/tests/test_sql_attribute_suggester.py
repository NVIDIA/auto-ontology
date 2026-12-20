# SPDX-FileCopyrightText: Copyright (c) 2026, xiaochen.zhou
# SPDX-License-Identifier: Apache-2.0

"""A mined filter must select the same rows as the source predicate."""

from collections.abc import Iterator

import duckdb
import pytest

from auto_ontology.semantic.sql_attribute_suggester import _extract_expressions


@pytest.fixture
def db() -> Iterator[duckdb.DuckDBPyConnection]:
    with duckdb.connect(":memory:") as conn:
        conn.execute("""
            CREATE TABLE orders AS SELECT * FROM (VALUES
                (1, 'PAID', 10, DATE '2026-01-01'),
                (2, 'VOID', 40, NULL),
                (3, 'PAID', 200, DATE '2026-01-03')
            ) AS t(id, status, amount, paid_at)
        """)
        yield conn


@pytest.mark.parametrize(
    "predicate",
    [
        "paid_at IS NOT NULL",
        "status NOT IN ('VOID')",
        "amount NOT BETWEEN 1 AND 50",
        "NOT (status = 'VOID')",
        "NOT (NOT (status = 'VOID'))",
        "status IN ('VOID')",
    ],
)
def test_where_predicate_keeps_its_meaning(
    db: duckdb.DuckDBPyConnection, predicate: str
) -> None:
    query = "SELECT id FROM orders WHERE {} ORDER BY id"
    source = query.format(predicate)
    (candidate,) = _extract_expressions(source)
    expected = db.execute(source).fetchall()
    assert db.execute(query.format(candidate)).fetchall() == expected


def test_join_filter_keeps_its_negation(db: duckdb.DuckDBPyConnection) -> None:
    db.execute("CREATE TABLE customers AS SELECT id FROM orders")
    query = "SELECT o.id FROM orders o JOIN customers c ON o.id = c.id AND ({}) ORDER BY o.id"
    source = query.format("o.status NOT IN ('VOID')")
    expected = db.execute(source).fetchall()
    candidates = _extract_expressions(source)
    # Both the full ON clause and its standalone filter must exclude void orders.
    assert len(candidates) == 2
    for candidate in candidates:
        assert db.execute(query.format(candidate)).fetchall() == expected


def test_incomplete_negation_keeps_the_preceding_comparison() -> None:
    sql = "SELECT id FROM orders WHERE amount > 1 AND NOT"
    assert _extract_expressions(sql) == ["amount > 1"]
