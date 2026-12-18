# SPDX-FileCopyrightText: Copyright (c) 2026 Mingdong Tan
# SPDX-License-Identifier: Apache-2.0

"""Offline tests for the Redshift connector.

CI has no Redshift, so these pin what the subclass sends and how it reads the
answers, with ``execute`` or the pool replaced by test doubles. What runs on
both engines (the key queries) is covered against real Postgres in
``test_postgres.py``.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from urllib.parse import parse_qs, urlparse

import pandas as pd
import psycopg
import pytest

from auto_ontology.catalog.constants import TableTypes
from auto_ontology.connectors.base import StatementTimeout
from auto_ontology.connectors.connection_string_factory import build_connection_string
from auto_ontology.connectors.postgres import PostgresDatabase
from auto_ontology.connectors.redshift import (
    QUERY_HISTORY_LIMIT,
    RedshiftDatabase,
    to_libpq_url,
)
from auto_ontology.connectors.registry import CONNECTOR_REGISTRY
from auto_ontology.retrieval.text_to_sql.prompts import format_dialect_rules


def _flat(sql: str) -> str:
    return " ".join(sql.split())


class _Recorder:
    """A Redshift connector whose ``execute`` answers from a script."""

    def __init__(self, *answers: pd.DataFrame) -> None:
        self.connector = RedshiftDatabase.__new__(RedshiftDatabase)
        self.sent: list[tuple[str, Any, Any]] = []
        self._answers = list(answers)
        self.connector.execute = self._execute  # type: ignore[method-assign]

    def _execute(self, sql: str, parameters: Any = None, **kwargs: Any) -> pd.DataFrame:
        self.sent.append((_flat(sql), parameters, kwargs))
        return self._answers.pop(0) if self._answers else pd.DataFrame()


# ----------------------------------------------------------------------------
# Registration and connection string
# ----------------------------------------------------------------------------


def test_redshift_scheme_is_registered() -> None:
    assert CONNECTOR_REGISTRY["redshift"] is RedshiftDatabase
    assert issubclass(RedshiftDatabase, PostgresDatabase)
    # postgres:// keeps meaning the Postgres connector.
    assert CONNECTOR_REGISTRY["postgresql"] is PostgresDatabase


def test_redshift_reports_redshift_dialect() -> None:
    assert RedshiftDatabase.dialect.fget(None) == "redshift"  # type: ignore[attr-defined]


def test_redshift_requests_utf8_client_encoding() -> None:
    url = to_libpq_url("redshift://svc:p%40ss@cluster.example:5439/dev?sslmode=require")
    parsed = urlparse(url)

    assert parsed.scheme == "postgresql"
    assert parsed.netloc == "svc:p%40ss@cluster.example:5439"
    assert parsed.path == "/dev"
    assert parse_qs(parsed.query) == {
        "sslmode": ["require"],
        "client_encoding": ["UTF8"],
    }


def test_redshift_keeps_an_explicit_client_encoding() -> None:
    url = to_libpq_url("redshift://u:p@h:5439/dev?client_encoding=LATIN1")

    assert parse_qs(urlparse(url).query) == {"client_encoding": ["LATIN1"]}


def test_redshift_rejects_another_scheme() -> None:
    with pytest.raises(ValueError, match="Not a Redshift connection string"):
        to_libpq_url("postgresql://u:p@h:5432/db")


def test_redshift_connection_string_from_the_form() -> None:
    result = build_connection_string(
        {
            "type": "redshift",
            "host": "cluster.example/",
            "user": "svc",
            "password": "p@ss/word",
            "database": "dev",
        }
    )

    assert result == "redshift://svc:p%40ss%2Fword@cluster.example:5439/dev"


def test_redshift_connection_string_keeps_a_given_port() -> None:
    result = build_connection_string(
        {
            "type": "redshift",
            "host": "h",
            "port": "5440",
            "user": "u",
            "password": "p",
            "database": "dev",
        }
    )

    assert result == "redshift://u:p@h:5440/dev"


# ----------------------------------------------------------------------------
# Catalog
# ----------------------------------------------------------------------------


def test_redshift_tables_skip_relispartition() -> None:
    recorder = _Recorder(pd.DataFrame())

    recorder.connector.get_tables()

    sql = recorder.sent[0][0]
    assert "RELISPARTITION" not in sql.upper()
    assert "HAS_TABLE_PRIVILEGE(C.OID, 'SELECT')" in sql.upper()
    assert f"WHEN 'v' THEN '{TableTypes.VIEW}'" in sql


def _attribute_rows(*rows: tuple[str, str, str, str, bool]) -> pd.DataFrame:
    return pd.DataFrame(
        rows,
        columns=[
            "table_schema",
            "table_name",
            "column_name",
            "data_type",
            "is_nullable",
        ],
    )


def _no_late_binding_views() -> pd.DataFrame:
    return pd.DataFrame(columns=["table_schema", "table_name"])


def test_redshift_ordinal_position_without_window() -> None:
    # attnum 1, 3, 4 (2 was dropped) arrive in attnum order; ordinals are 1..3.
    recorder = _Recorder(
        _attribute_rows(
            ("s", "t", "a", "integer", False),
            ("s", "t", "c", "text", True),
            ("s", "t", "d", "date", True),
            ("s", "u", "x", "bigint", True),
        ),
        _no_late_binding_views(),
    )

    frame = recorder.connector.get_columns(timeout_s=30)

    sql = recorder.sent[0][0].upper()
    assert "OVER (" not in sql and "OVER(" not in sql
    assert "RELISPARTITION" not in sql
    assert "ORDER BY N.NSPNAME, C.RELNAME, A.ATTNUM" in sql
    assert recorder.sent[0][2] == {"timeout_s": 30}
    assert list(frame["ordinal_position"]) == [1, 2, 3, 1]
    assert list(frame.columns) == [
        "table_schema",
        "table_name",
        "column_name",
        "data_type",
        "is_nullable",
        "ordinal_position",
    ]


def test_redshift_late_binding_view_columns() -> None:
    recorder = _Recorder(
        _attribute_rows(("s", "t", "a", "integer", False)),
        pd.DataFrame(
            [("s", "lbv"), ("s", "gone")], columns=["table_schema", "table_name"]
        ),
        pd.DataFrame(
            [
                ("s", "lbv", "id", "bigint", None, 1),
                ("s", "lbv", "code", "character varying", "NO", 2),
            ],
            columns=[
                "table_schema",
                "table_name",
                "column_name",
                "data_type",
                "is_nullable",
                "ordinal_position",
            ],
        ),
    )

    frame = recorder.connector.get_columns()

    views_sql, lookup = recorder.sent[1], recorder.sent[2]
    assert "relkind = 'v'" in views_sql[0]
    assert "NOT EXISTS" in views_sql[0]
    # Only the views missing columns are looked up, by schema and full name.
    assert "FROM svv_columns" in lookup[0]
    assert lookup[1] == [["s"], ["s.lbv", "s.gone"]]

    lbv = frame[frame["table_name"] == "lbv"]
    assert list(lbv["column_name"]) == ["id", "code"]
    assert list(lbv["ordinal_position"]) == [1, 2]
    # Unknown nullability is read as nullable; 'NO' as not null.
    assert list(lbv["is_nullable"]) == [True, False]
    # A view svv_columns cannot resolve either keeps no columns, without error.
    assert "gone" not in set(frame["table_name"])
    assert list(frame[frame["table_name"] == "t"]["column_name"]) == ["a"]


def test_redshift_skips_svv_columns_without_late_binding_views() -> None:
    recorder = _Recorder(
        _attribute_rows(("s", "t", "a", "integer", False)), _no_late_binding_views()
    )

    recorder.connector.get_columns()

    assert len(recorder.sent) == 2
    assert all("svv_columns" not in sql for sql, _, _ in recorder.sent)


def test_redshift_query_history_reads_sys_query_history() -> None:
    recorder = _Recorder(pd.DataFrame(columns=["end_time", "query_text"]))

    recorder.connector.get_queries(hours=6)

    sql, parameters, _ = recorder.sent[0]
    assert "FROM sys_query_history" in sql
    assert "pg_stat_activity" not in sql
    assert "query_type = 'SELECT'" in sql and "status = 'success'" in sql
    assert "ORDER BY end_time DESC" in sql
    assert f"LIMIT {QUERY_HISTORY_LIMIT}" in sql
    assert parameters == [6]


def test_redshift_query_history_failure_is_empty() -> None:
    connector = RedshiftDatabase.__new__(RedshiftDatabase)

    def _fail(*args: Any, **kwargs: Any) -> pd.DataFrame:
        raise psycopg.errors.InsufficientPrivilege("permission denied")

    connector.execute = _fail  # type: ignore[method-assign]

    frame = connector.get_queries()

    assert frame.empty
    assert list(frame.columns) == ["end_time", "query_text"]


# ----------------------------------------------------------------------------
# Statement timeout
# ----------------------------------------------------------------------------


class _Cursor:
    description = [("v", 23)]

    def __init__(self, conn: "_Connection") -> None:
        self._conn = conn

    def __enter__(self) -> "_Cursor":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def execute(self, sql: str, params: Any = None) -> None:
        if self._conn.fail_with is not None:
            raise self._conn.fail_with
        self._conn.log.append(("query", sql))

    def fetchall(self) -> list[tuple[int]]:
        return [(1,)]


class _Connection:
    def __init__(self, fail_with: Exception | None = None) -> None:
        self.log: list[Any] = []
        self.fail_with = fail_with

    @contextmanager
    def transaction(self) -> Iterator[None]:
        yield

    def execute(self, sql: str, params: Any = None) -> None:
        self.log.append((sql, params))

    def cursor(self, **kwargs: Any) -> _Cursor:
        return _Cursor(self)


class _Pool:
    def __init__(self, conn: _Connection) -> None:
        self.conn = conn

    @contextmanager
    def connection(self) -> Iterator[_Connection]:
        yield self.conn


def _with_pool(cls: type[PostgresDatabase], conn: _Connection) -> PostgresDatabase:
    database = cls.__new__(cls)
    database._pool = _Pool(conn)  # noqa: SLF001 - test double for the pool
    return database


def test_redshift_statement_timeout_is_plain_integer() -> None:
    conn = _Connection()

    _with_pool(RedshiftDatabase, conn).execute("SELECT 1", timeout_s=1.5)

    assert conn.log[0] == (
        "SELECT set_config('statement_timeout', %s, true)",
        ("1500",),
    )


def test_postgres_statement_timeout_keeps_its_unit() -> None:
    conn = _Connection()

    _with_pool(PostgresDatabase, conn).execute("SELECT 1", timeout_s=1.5)

    assert conn.log[0] == (
        "SELECT set_config('statement_timeout', %s, true)",
        ("1500ms",),
    )


def test_redshift_cancel_is_statement_timeout() -> None:
    cancelled = psycopg.errors.QueryCanceled("Query cancelled on user's request")
    database = _with_pool(RedshiftDatabase, _Connection(fail_with=cancelled))

    with pytest.raises(StatementTimeout):
        database.execute("SELECT 1", timeout_s=1)


def test_redshift_cancel_without_our_timeout_is_not_relabelled() -> None:
    cancelled = psycopg.errors.QueryCanceled("Query cancelled on user's request")
    database = _with_pool(RedshiftDatabase, _Connection(fail_with=cancelled))

    # read_only opens the transaction without a timeout of ours.
    with pytest.raises(psycopg.errors.QueryCanceled):
        database.execute("SELECT 1", read_only=True)


def test_postgres_does_not_treat_a_user_cancel_as_a_timeout() -> None:
    cancelled = psycopg.errors.QueryCanceled("Query cancelled on user's request")
    database = _with_pool(PostgresDatabase, _Connection(fail_with=cancelled))

    with pytest.raises(psycopg.errors.QueryCanceled):
        database.execute("SELECT 1", timeout_s=1)


# ----------------------------------------------------------------------------
# Prompt rules
# ----------------------------------------------------------------------------


def test_redshift_dialect_rules() -> None:
    rules = format_dialect_rules("redshift")

    assert rules.startswith("**Amazon Redshift-specific")
    for must in (
        "LISTAGG",
        "CASE WHEN",
        "DISTINCT ON",
        "JSON_EXTRACT_PATH_TEXT",
        "DATEADD",
    ):
        assert must in rules
    assert rules != format_dialect_rules("postgres")
