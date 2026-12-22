# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from auto_ontology.connectors.sqlite import SQLiteDatabase
from auto_ontology.retrieval.text_to_sql.agents import sql_execution


def test_duplicate_result_columns_are_deduplicated_before_serialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = pd.DataFrame([[1, 2, 3]], columns=["ID", "ID", "ID__2"])
    monkeypatch.setattr(
        sql_execution, "execute_chat_sql", lambda _connector, _sql: frame
    )

    response = sql_execution._run_sql(
        "SELECT first_id, second_id, third_id",
        SimpleNamespace(dialect="postgres"),
    )

    assert response.error is None
    assert json.loads(response.result[0]) == [{"ID": 1, "ID__3": 2, "ID__2": 3}]
    assert list(frame.columns) == ["ID", "ID", "ID__2"]


def test_unique_result_columns_remain_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = pd.DataFrame([[1, "Ada"]], columns=["ID", "Name"])
    monkeypatch.setattr(
        sql_execution, "execute_chat_sql", lambda _connector, _sql: frame
    )

    response = sql_execution._run_sql(
        "SELECT id, name",
        SimpleNamespace(dialect="postgres"),
    )

    assert response.error is None
    assert json.loads(response.result[0]) == [{"ID": 1, "Name": "Ada"}]


def test_integers_beyond_browser_precision_keep_exact_digits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A JSON number is a double in the browser: 9007199254740993 would round
    # to 9007199254740992 in the table and the CSV export. Integers a double
    # cannot hold exactly travel as text; safe integers stay numbers.
    frame = pd.DataFrame(
        [[9007199254740993, -9007199254740993, 9007199254740991, 9007199254740994.0]],
        columns=["id", "neg_id", "safe_id", "whole_float"],
    )
    monkeypatch.setattr(
        sql_execution, "execute_chat_sql", lambda _connector, _sql: frame
    )

    response = sql_execution._run_sql(
        "SELECT id, neg_id, safe_id",
        SimpleNamespace(dialect="clickhouse"),
    )

    assert response.error is None
    assert json.loads(response.result[0]) == [
        {
            "id": "9007199254740993",
            "neg_id": "-9007199254740993",
            "safe_id": 9007199254740991,
            # A whole float is already a double; it stays a number.
            "whole_float": 9007199254740994.0,
        }
    ]


def test_small_and_long_floats_survive_serialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # pandas writes 10 decimals by default, which turns 3.2e-11 into 0.0.
    frame = pd.DataFrame([[3.2e-11, 0.000012345678912]], columns=["rate", "share"])
    monkeypatch.setattr(
        sql_execution, "execute_chat_sql", lambda _connector, _sql: frame
    )

    response = sql_execution._run_sql(
        "SELECT rate, share",
        SimpleNamespace(dialect="postgres"),
    )

    assert response.error is None
    assert json.loads(response.result[0]) == [
        {"rate": 3.2e-11, "share": 0.000012345678912}
    ]


def test_ordinary_floats_are_written_without_trailing_digits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = pd.DataFrame([[1234567.1234, 123456.7, 19.99]], columns=["a", "b", "c"])
    monkeypatch.setattr(
        sql_execution, "execute_chat_sql", lambda _connector, _sql: frame
    )

    response = sql_execution._run_sql(
        "SELECT a, b, c",
        SimpleNamespace(dialect="postgres"),
    )

    assert response.result[0] == '[{"a":1234567.1234,"b":123456.7,"c":19.99}]'


def test_a_float_near_the_double_limit_stays_valid_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # pandas rounds it past the largest double; reading that back gives inf,
    # which json.dumps would write as the non-JSON token Infinity.
    frame = pd.DataFrame([[1.7976931348623157e308]], columns=["big"])
    monkeypatch.setattr(
        sql_execution, "execute_chat_sql", lambda _connector, _sql: frame
    )

    response = sql_execution._run_sql(
        "SELECT big",
        SimpleNamespace(dialect="postgres"),
    )

    assert "Infinity" not in response.result[0]


def test_sqlite_connector_preserves_duplicate_column_values_through_run_sql(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "shop.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE customers (id INT, name TEXT);
        CREATE TABLE orders (id INT, customer_id INT, name TEXT);
        INSERT INTO customers VALUES (1, 'Ada');
        INSERT INTO orders VALUES (100, 1, 'first order');
        """
    )
    conn.close()

    connector = SQLiteDatabase(f"sqlite:///{db_path}")
    try:
        sql = (
            "SELECT c.id, o.id, c.name, o.name "
            "FROM customers c JOIN orders o ON o.customer_id = c.id"
        )
        frame = connector.execute(sql)
        assert list(frame.columns) == ["id", "id", "name", "name"]
        assert frame.values.tolist() == [[1, 100, "Ada", "first order"]]

        response = sql_execution._run_sql(sql, connector)
        assert response.error is None
        assert json.loads(response.result[0]) == [
            {"id": 1, "id__2": 100, "name": "Ada", "name__2": "first order"}
        ]
    finally:
        connector.close()


@pytest.mark.parametrize(
    ("sql", "expected"),
    [
        ("SELECT a FROM PUBLIC.t", "SELECT a FROM t"),
        ("SELECT public.t.a FROM public.t", "SELECT t.a FROM t"),
        # A literal is data: rewriting it changed which rows came back.
        (
            "SELECT name FROM venues WHERE kind = 'Public. Library'",
            "SELECT name FROM venues WHERE kind = 'Public. Library'",
        ),
        (
            "SELECT * FROM public.users WHERE email LIKE '%@public.example.org'",
            "SELECT * FROM users WHERE email LIKE '%@public.example.org'",
        ),
        # Only the qualifier is removed; the rest is not regenerated, which
        # would turn the cast into DATE(...) and change the value returned.
        (
            "SELECT CAST('2024-01-02' AS DATE) AS d FROM public.t",
            "SELECT CAST('2024-01-02' AS DATE) AS d FROM t",
        ),
        ('SELECT * FROM "public" . t -- public.t', "SELECT * FROM t -- public.t"),
        # A dot inside a comment between qualifier and separator is not the separator.
        (
            "SELECT * FROM public /* note.v1 */ . t",
            "SELECT * FROM /* note.v1 */ t",
        ),
        # Cutting the quoted qualifier must not fuse FROM to the table name.
        ('SELECT * FROM"public".t', "SELECT * FROM t"),
    ],
)
def test_sqlite_strips_the_public_schema_but_not_literals(
    sql: str, expected: str
) -> None:
    assert sql_execution._sanitize_sql_for_dialect(sql, "sqlite") == expected


def test_sqlite_sql_that_does_not_parse_is_not_rewritten(tmp_path: Path) -> None:
    # Valid sqlite that sqlglot rejects. Cutting "Public. " out of the literal
    # as text would match Downtown instead of Central; leaving the statement
    # alone makes sqlite report the unknown schema instead.
    db_path = tmp_path / "venues.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE venues (name TEXT, kind TEXT);
        CREATE TABLE other (name TEXT);
        INSERT INTO venues VALUES ('Central', 'Public. Library');
        INSERT INTO venues VALUES ('Downtown', ' Library');
        INSERT INTO other VALUES ('Nowhere');
        """
    )
    conn.close()
    sql = (
        "SELECT v.name FROM public.venues v LEFT RIGHT JOIN other o "
        "ON v.name=o.name WHERE v.kind='Public. Library'"
    )
    assert sql_execution._sanitize_sql_for_dialect(sql, "sqlite") == sql

    connector = SQLiteDatabase(str(db_path))
    try:
        response = sql_execution._run_sql(sql, connector)
    finally:
        connector.close()
    assert response.error is not None
    assert "Downtown" not in json.dumps(response.result)


def test_other_dialects_keep_the_public_schema() -> None:
    sql = "SELECT a FROM public.t"
    assert sql_execution._sanitize_sql_for_dialect(sql, "postgres") == sql
