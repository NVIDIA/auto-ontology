# SPDX-FileCopyrightText: Copyright (c) 2026 Jeremy Daly
# SPDX-License-Identifier: Apache-2.0

"""The probe executor's row cap, written in the connector's dialect."""

from types import SimpleNamespace

import pandas as pd
import pytest
from sqlglot.errors import SqlglotError

from auto_ontology.retrieval.text_to_sql.db_probe import ProbeExecutor
from auto_ontology.retrieval.text_to_sql.db_probe.executor import _ensure_limit


@pytest.mark.parametrize("dialect", [None, "postgres", "mysql", "duckdb"])
def test_limit_dialects_get_limit_appended(dialect: str | None) -> None:
    assert _ensure_limit("SELECT a FROM t;", 6, dialect) == "SELECT a FROM t LIMIT 6"


def test_an_existing_limit_is_kept() -> None:
    assert _ensure_limit("SELECT a FROM t LIMIT 2", 6, "postgres").endswith("LIMIT 2")


def test_oracle_gets_fetch_first() -> None:
    assert _ensure_limit("SELECT a FROM t", 6, "oracle") == (
        "SELECT a FROM t FETCH FIRST 6 ROWS ONLY"
    )


@pytest.mark.parametrize(
    ("dialect", "sql"),
    [
        ("oracle", "SELECT a FROM t FETCH FIRST 3 ROWS ONLY"),
        ("oracle", "SELECT a FROM t OFFSET 1 ROWS FETCH NEXT 3 ROWS ONLY"),
        ("tsql", "SELECT TOP 3 a FROM t"),
    ],
)
def test_an_existing_cap_in_the_dialect_is_kept(dialect: str, sql: str) -> None:
    # A second cap appended after FETCH FIRST is a syntax error on Oracle.
    assert _ensure_limit(sql, 6, dialect) == sql


def test_an_oracle_probe_reaches_the_connector_with_one_cap() -> None:
    seen: list[str] = []

    def execute(sql: str, *args: object, **kwargs: object) -> pd.DataFrame:
        seen.append(sql)
        return pd.DataFrame({"a": [1]})

    connector = SimpleNamespace(
        dialect="oracle", execute=execute, supports_statement_timeout=True
    )
    entry = ProbeExecutor(connector, max_rows=6).run(
        "SELECT a FROM t FETCH FIRST 6 ROWS ONLY"
    )

    assert entry["ok"], entry
    assert seen == ["SELECT a FROM t FETCH FIRST 6 ROWS ONLY"]


@pytest.mark.parametrize(
    ("dialect", "expected"),
    [
        ("oracle", 'SELECT "LIMIT", amount FROM credit_terms FETCH FIRST 6 ROWS ONLY'),
        ("postgres", 'SELECT "LIMIT", amount FROM credit_terms LIMIT 6'),
    ],
)
def test_a_column_named_limit_does_not_skip_the_cap(
    dialect: str, expected: str
) -> None:
    assert _ensure_limit('SELECT "LIMIT", amount FROM credit_terms', 6, dialect) == (
        expected
    )


@pytest.mark.parametrize(
    ("dialect", "sql", "expected"),
    [
        (
            "oracle",
            "SELECT a FROM t FETCH FIRST 100000 ROWS ONLY",
            "SELECT a FROM t FETCH FIRST 6 ROWS ONLY",
        ),
        ("postgres", "SELECT a FROM t LIMIT 100000", "SELECT a FROM t LIMIT 6"),
        ("tsql", "SELECT TOP 100000 a FROM t", "SELECT TOP 6 a FROM t"),
        (
            "postgres",
            "SELECT a FROM t UNION SELECT b FROM u LIMIT 100000",
            "SELECT a FROM t UNION SELECT b FROM u LIMIT 6",
        ),
    ],
)
def test_a_cap_larger_than_max_rows_is_shrunk(
    dialect: str, sql: str, expected: str
) -> None:
    assert _ensure_limit(sql, 6, dialect) == expected


@pytest.mark.parametrize(
    ("dialect", "sql"),
    [
        ("oracle", "SELECT a FROM t ORDER BY a FETCH FIRST 1 PERCENT ROWS ONLY"),
        ("oracle", "SELECT a FROM t ORDER BY a FETCH FIRST 3 ROWS WITH TIES"),
        ("oracle", "SELECT a FROM t FETCH FIRST :n ROWS ONLY"),
        ("tsql", "SELECT TOP 1 PERCENT a FROM t"),
    ],
)
def test_a_cap_that_is_not_a_row_count_is_replaced(dialect: str, sql: str) -> None:
    capped = _ensure_limit(sql, 6, dialect)

    assert capped != sql
    assert "PERCENT" not in capped and "TIES" not in capped and ":n" not in capped
    assert "6" in capped


def test_shrinking_a_cap_keeps_the_offset_and_order() -> None:
    assert (
        _ensure_limit(
            "SELECT a FROM t ORDER BY a OFFSET 10 ROWS FETCH NEXT 500 ROWS ONLY",
            6,
            "oracle",
        )
        == "SELECT a FROM t ORDER BY a OFFSET 10 ROWS FETCH FIRST 6 ROWS ONLY"
    )


def test_a_cap_inside_a_subquery_does_not_count() -> None:
    assert _ensure_limit(
        "SELECT * FROM (SELECT a FROM t FETCH FIRST 3 ROWS ONLY) s JOIN u ON 1 = 1",
        6,
        "oracle",
    ).endswith("FETCH FIRST 6 ROWS ONLY")


_MODEL = (
    "SELECT y, s FROM sales MODEL DIMENSION BY (y) MEASURES (amount s) "
    "RULES (s[2001] = s[2000] * 1.1)"
)


def test_unparseable_oracle_sql_is_wrapped_in_rownum() -> None:
    assert _ensure_limit(_MODEL, 6, "oracle") == (
        f"SELECT * FROM (\n{_MODEL}\n) WHERE ROWNUM <= 6"
    )


def test_the_rownum_wrap_survives_a_trailing_comment() -> None:
    capped = _ensure_limit(f"{_MODEL} -- yearly growth", 6, "oracle")

    assert capped.endswith("\n) WHERE ROWNUM <= 6")


@pytest.mark.parametrize("dialect", ["postgres", "tsql"])
def test_only_oracle_falls_back_when_sqlglot_cannot_parse(dialect: str) -> None:
    # Elsewhere the parse error reaches ProbeExecutor.run as a probe error.
    with pytest.raises(SqlglotError):
        _ensure_limit("SELECT a FROM t WHERE (", 6, dialect)


@pytest.mark.parametrize(
    ("sql", "expected"),
    [
        (
            "SELECT a FROM t1 UNION SELECT a FROM t2",
            "SELECT TOP 6 * FROM (SELECT a FROM t1 UNION SELECT a FROM t2) AS _probe",
        ),
        (
            "SELECT a FROM t1 INTERSECT SELECT a FROM t2",
            "SELECT TOP 6 * FROM (SELECT a FROM t1 INTERSECT SELECT a FROM t2) AS _probe",
        ),
        (
            "WITH c AS (SELECT 1 AS a) SELECT a FROM c UNION SELECT 2 AS a",
            "WITH c AS (SELECT 1 AS a) SELECT TOP 6 * FROM "
            "(SELECT a FROM c UNION SELECT 2 AS a) AS _probe",
        ),
        (
            "SELECT a FROM t1 UNION SELECT a FROM t2 ORDER BY a",
            "SELECT a FROM t1 UNION SELECT a FROM t2 ORDER BY a "
            "OFFSET 0 ROWS FETCH NEXT 6 ROWS ONLY",
        ),
        (
            "SELECT a FROM t1 INTERSECT SELECT a FROM t2 ORDER BY a",
            "SELECT a FROM t1 INTERSECT SELECT a FROM t2 ORDER BY a "
            "OFFSET 0 ROWS FETCH NEXT 6 ROWS ONLY",
        ),
        (
            "SELECT a FROM t1 EXCEPT SELECT a FROM t2 ORDER BY a",
            "SELECT a FROM t1 EXCEPT SELECT a FROM t2 ORDER BY a "
            "OFFSET 0 ROWS FETCH NEXT 6 ROWS ONLY",
        ),
        (
            "SELECT a FROM t1 UNION SELECT a FROM t2 ORDER BY a OFFSET 10 ROWS",
            "SELECT a FROM t1 UNION SELECT a FROM t2 ORDER BY a "
            "OFFSET 10 ROWS FETCH NEXT 6 ROWS ONLY",
        ),
        (
            "SELECT a FROM t1 UNION SELECT a FROM t2 ORDER BY a "
            "OFFSET 10 ROWS FETCH NEXT 3 ROWS ONLY",
            "SELECT a FROM t1 UNION SELECT a FROM t2 ORDER BY a "
            "OFFSET 10 ROWS FETCH NEXT 3 ROWS ONLY",
        ),
        (
            "SELECT a FROM t1 UNION SELECT a FROM t2 ORDER BY a "
            "OFFSET 10 ROWS FETCH NEXT 50 ROWS ONLY",
            "SELECT a FROM t1 UNION SELECT a FROM t2 ORDER BY a "
            "OFFSET 10 ROWS FETCH NEXT 6 ROWS ONLY",
        ),
        (
            "SELECT 1 AS a UNION SELECT 2 AS a ORDER BY a OPTION(RECOMPILE)",
            "SELECT 1 AS a UNION SELECT 2 AS a ORDER BY a "
            "OFFSET 0 ROWS FETCH NEXT 6 ROWS ONLY OPTION(RECOMPILE)",
        ),
        (
            "SELECT 1 AS a UNION SELECT 2 AS a OPTION(RECOMPILE, MAXDOP 1)",
            "SELECT TOP 6 * FROM (SELECT 1 AS a UNION SELECT 2 AS a) AS _probe "
            "OPTION(RECOMPILE, MAXDOP 1)",
        ),
        (
            "SELECT 1 AS a UNION SELECT 2 AS a ORDER BY a "
            "OFFSET 5 ROWS FETCH NEXT 3 ROWS ONLY OPTION(RECOMPILE)",
            "SELECT 1 AS a UNION SELECT 2 AS a ORDER BY a "
            "OFFSET 5 ROWS FETCH NEXT 3 ROWS ONLY OPTION(RECOMPILE)",
        ),
    ],
)
def test_tsql_set_operations_get_valid_row_caps(sql: str, expected: str) -> None:
    assert _ensure_limit(sql, 6, "tsql") == expected
