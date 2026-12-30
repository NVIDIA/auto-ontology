# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The probe executor's read-only check, in the connector's dialect."""

from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest
from sqlglot import exp

from auto_ontology.retrieval.text_to_sql.db_probe import (
    ProbeExecutor,
    is_read_only_select,
)

_DIALECTS = ["postgres", "mysql", "sqlite", "oracle", "tsql", "bigquery"]


def test_probe_parser_uses_value_free_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology.retrieval.text_to_sql.db_probe import executor

    parse = executor.sqlglot.parse
    seen: list[int | None] = []

    def observe(*args: Any, **kwargs: Any) -> list[exp.Expression | None]:
        seen.append(kwargs.get("error_message_context"))
        return parse(*args, **kwargs)

    monkeypatch.setattr(executor.sqlglot, "parse", observe)
    assert is_read_only_select("SELECT 1", "postgres")
    assert seen == [0]


@pytest.mark.parametrize("dialect", _DIALECTS)
@pytest.mark.parametrize(
    "sql",
    [
        # Probes are built from the submitted query's own filter values.
        "SELECT 1 FROM orders WHERE status = 'Update pending'",
        "SELECT 1 FROM t WHERE note = 'a;b'",
        "SELECT category FROM products WHERE category IN ('drop shipping')",
        "SELECT REPLACE(name, 'a', 'b') AS v FROM t",
        "SELECT 1 FROM t -- delete later",
    ],
)
def test_keywords_in_values_and_functions_do_not_reject_a_probe(
    sql: str, dialect: str
) -> None:
    assert is_read_only_select(sql, dialect)


@pytest.mark.parametrize(
    ("dialect", "sql"),
    [
        ("postgres", 'SELECT "Delete Flag", "a;b" FROM t'),
        ("mysql", "SELECT `Delete Flag` FROM t"),
        ("tsql", "SELECT TOP 5 [Delete Flag] FROM t"),
        ("bigquery", "SELECT `drop` FROM t"),
    ],
)
def test_a_quoted_name_is_not_read_as_a_keyword(dialect: str, sql: str) -> None:
    assert is_read_only_select(sql, dialect)


@pytest.mark.parametrize("dialect", _DIALECTS)
@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 1; DROP TABLE t",
        "DELETE FROM t",
        "UPDATE t SET a = 1",
        "WITH d AS (DELETE FROM t RETURNING *) SELECT * FROM d",
        # A quote inside a comment must not hide the statement after it.
        "SELECT 1 -- '\n; DELETE FROM t; --'",
        "SELECT 1 /* ' */ ; DROP TABLE t",
        # Engines disagree on whether block comments nest.
        "SELECT 1 /* /* */ ; DELETE FROM t; -- */",
        "",
        "not sql at all (",
    ],
)
def test_a_writing_or_multi_statement_probe_is_rejected(sql: str, dialect: str) -> None:
    assert not is_read_only_select(sql, dialect)


@pytest.mark.parametrize(
    ("dialect", "sql"),
    [
        ("postgres", "SELECT * INTO x FROM t"),
        ("tsql", "SELECT TOP 5 * INTO new_t FROM t"),
        ("postgres", "SELECT * FROM t FOR UPDATE"),
        ("mysql", "SELECT 1 INTO OUTFILE '/tmp/probe.txt'"),
        ("tsql", "EXEC sp_who"),
        ("sqlite", "PRAGMA table_info(t)"),
        ("sqlite", "ATTACH 'x.db' AS x"),
        ("duckdb", "COPY t TO '/tmp/x.csv'"),
        # MySQL runs the contents of /*! ... */, which the parser drops.
        ("mysql", "SELECT 1 LIMIT 1 /*! INTO OUTFILE '/tmp/probe.txt' */"),
        ("mysql", "SELECT 1 /*!50000 INTO OUTFILE '/tmp/probe.txt' */"),
        # Under NO_BACKSLASH_ESCAPES, MySQL ends the literal at the second
        # quote, so INTO OUTFILE is code and the LIMIT is inside a comment.
        ("mysql", "SELECT 'x\\' INTO OUTFILE '/tmp/probe.txt' -- ' LIMIT 1"),
        ("postgres", "SELECT E'\\'' ; DELETE FROM t --'"),
        ("mysql", "SELECT _binary'x' ; DROP TABLE t"),
        ("bigquery", 'SELECT """x""" ; DELETE FROM t'),
        ("oracle", "SELECT q'[a']' || 'x'; DELETE FROM t --' FROM dual"),
    ],
)
def test_a_write_the_engine_would_run_is_rejected(dialect: str, sql: str) -> None:
    assert not is_read_only_select(sql, dialect)


@pytest.mark.parametrize("dialect", ["mysql", "postgres", "snowflake", "sqlite"])
@pytest.mark.parametrize(
    "sql",
    [
        # Each literal ends at the same quote whether or not \ is an escape.
        "SELECT 1 FROM t WHERE name LIKE '%a\\_b%' AND status = 'Update pending'",
        "SELECT 1 FROM t WHERE code = '\\d+' AND status = 'Update pending'",
        "SELECT 1 FROM t WHERE path = 'a\\\\' AND status = 'Update pending'",
    ],
)
def test_a_backslash_that_cannot_end_a_literal_is_allowed(
    sql: str, dialect: str
) -> None:
    assert is_read_only_select(sql, dialect)


@pytest.mark.parametrize(
    ("dialect", "sql"),
    [
        ("mysql", "SELECT _utf8mb4'Update pending' AS v"),
        ("bigquery", 'SELECT r\'\\d+\' AS v, """it\'s""" AS w'),
    ],
)
def test_dialect_string_syntax_is_allowed(dialect: str, sql: str) -> None:
    assert is_read_only_select(sql, dialect)


@pytest.mark.parametrize("dialect", [None, "", 42])
def test_a_missing_or_non_string_dialect_reads_as_no_dialect(dialect: object) -> None:
    assert is_read_only_select("SELECT 1 FROM t", dialect)
    assert not is_read_only_select("DELETE FROM t", dialect)


def test_an_unknown_dialect_is_rejected_without_raising() -> None:
    assert not is_read_only_select("SELECT 1", "no-such-dialect")

    executed: list[str] = []
    connector = SimpleNamespace(
        dialect="no-such-dialect",
        execute=lambda sql, *a, **k: executed.append(sql) or pd.DataFrame(),
    )
    entry = ProbeExecutor(connector).run("SELECT 1")

    assert entry["error"] == "rejected: not a single read-only SELECT"
    assert executed == []


def test_a_rejected_probe_is_not_logged(caplog: pytest.LogCaptureFixture) -> None:
    connector = SimpleNamespace(dialect="postgres", execute=lambda *a, **k: None)
    ProbeExecutor(connector).run("DELETE FROM t WHERE email = 'ada@example.com'")

    assert "ada@example.com" not in caplog.text
