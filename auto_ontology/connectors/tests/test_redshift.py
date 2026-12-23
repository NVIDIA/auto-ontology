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
from auto_ontology.catalog.extract import create_dataframe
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
        self.connector._database_name = "dev"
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

    assert parse_qs(urlparse(url).query) == {
        "client_encoding": ["LATIN1"],
        "sslmode": ["require"],
    }


def test_redshift_defaults_to_encrypted_connections() -> None:
    url = to_libpq_url("redshift://u:p@h:5439/dev")

    assert parse_qs(urlparse(url).query)["sslmode"] == ["require"]


def test_redshift_keeps_an_explicit_ssl_mode() -> None:
    url = to_libpq_url(
        "redshift://u:p@h:5439/dev?sslmode=verify-full&sslrootcert=system"
    )

    query = parse_qs(urlparse(url).query)
    assert query["sslmode"] == ["verify-full"]
    assert query["sslrootcert"] == ["system"]


def test_redshift_passes_the_query_string_through_unchanged() -> None:
    # A percent-encoded space must stay %20: libpq does not read '+' as a space.
    url = to_libpq_url(
        "redshift://u:p@h:5439/dev?sslmode=verify-full&sslrootcert=%2Fcerts%2Fmy%20ca.pem"
    )

    assert url == (
        "postgresql://u:p@h:5439/dev"
        "?sslmode=verify-full&sslrootcert=%2Fcerts%2Fmy%20ca.pem&client_encoding=UTF8"
    )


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

    assert result == (
        "redshift://svc:p%40ss%2Fword@cluster.example:5439/dev?sslmode=require"
    )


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

    assert result == "redshift://u:p@h:5440/dev?sslmode=require"


def test_redshift_connection_string_verifies_when_asked() -> None:
    result = build_connection_string(
        {
            "type": "redshift",
            "host": "h",
            "user": "u",
            "password": "p",
            "database": "dev",
            "ssl_mode": "verify-full",
        }
    )

    assert result == "redshift://u:p@h:5439/dev?sslmode=verify-full&sslrootcert=system"


def test_redshift_connection_string_rejects_an_unknown_ssl_mode() -> None:
    with pytest.raises(ValueError, match="SSL mode"):
        build_connection_string(
            {
                "type": "redshift",
                "host": "h",
                "user": "u",
                "password": "p",
                "database": "dev",
                "ssl_mode": "disable",
            }
        )


@pytest.mark.parametrize(
    ("host", "port"),
    [
        ("cluster:5439/dev?sslmode=disable&application_name=", ""),
        ("cluster#frag", ""),
        ("user@cluster", ""),
        ("clu ster", ""),
        ("cluster", "5439?sslmode=disable&x="),
        ("cluster", "0"),
        ("cluster", "70000"),
    ],
)
def test_redshift_connection_string_rejects_url_delimiters(
    host: str, port: str
) -> None:
    # A '/', '?' or '#' in host or port would push the appended sslmode into
    # another parameter and let the URL turn TLS off.
    with pytest.raises(ValueError, match="Redshift (host|port)"):
        build_connection_string(
            {
                "type": "redshift",
                "host": host,
                "port": port,
                "user": "u",
                "password": "p",
                "database": "dev",
            }
        )


def test_redshift_connection_string_brackets_an_ipv6_host() -> None:
    result = build_connection_string(
        {
            "type": "redshift",
            "host": "::1",
            "user": "u",
            "password": "p",
            "database": "dev",
        }
    )

    assert result == "redshift://u:p@[::1]:5439/dev?sslmode=require"


def test_redshift_connection_string_keeps_a_bracketed_ipv6_host() -> None:
    result = build_connection_string(
        {
            "type": "redshift",
            "host": "[::1]",
            "user": "u",
            "password": "p",
            "database": "dev",
        }
    )

    assert result == "redshift://u:p@[::1]:5439/dev?sslmode=require"


@pytest.mark.parametrize("host", ["[abc", "[::1]x", "[not-an-ip]", "[::1"])
def test_redshift_connection_string_rejects_a_malformed_bracketed_host(
    host: str,
) -> None:
    with pytest.raises(ValueError, match="Redshift host"):
        build_connection_string(
            {
                "type": "redshift",
                "host": host,
                "user": "u",
                "password": "p",
                "database": "dev",
            }
        )


def test_redshift_connection_string_does_not_offer_verify_ca() -> None:
    # libpq rejects sslrootcert=system with verify-ca.
    with pytest.raises(ValueError, match="SSL mode"):
        build_connection_string(
            {
                "type": "redshift",
                "host": "h",
                "user": "u",
                "password": "p",
                "database": "dev",
                "ssl_mode": "verify-ca",
            }
        )


# ----------------------------------------------------------------------------
# Catalog
# ----------------------------------------------------------------------------


def test_redshift_tables_skip_relispartition() -> None:
    recorder = _Recorder(pd.DataFrame(), _no_late_binding_views())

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


def _svv_rows(*rows: tuple[str, str, str, str, Any, int]) -> pd.DataFrame:
    return pd.DataFrame(
        rows,
        columns=[
            "table_schema",
            "table_name",
            "column_name",
            "data_type",
            "is_nullable",
            "ordinal_position",
        ],
    )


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
        "description",
    ]


def test_redshift_reads_comments_as_descriptions() -> None:
    # COMMENT ON, as PostgresDatabase reads it, but joined from pg_description
    # rather than col_description per row.
    tables = pd.DataFrame(
        [("s", "t", TableTypes.BASE_TABLE, "Orders")],
        columns=["table_schema", "table_name", "table_type", "description"],
    )
    columns = pd.DataFrame(
        [("s", "t", "a", "integer", False, "Order id")],
        columns=[
            "table_schema",
            "table_name",
            "column_name",
            "data_type",
            "is_nullable",
            "description",
        ],
    )
    recorder = _Recorder(tables, _no_late_binding_views(), columns)

    listed = recorder.connector.get_tables()
    described = recorder.connector.get_columns()

    tables_sql, columns_sql = recorder.sent[0][0], recorder.sent[2][0]
    for sql in (tables_sql, columns_sql):
        assert "LEFT JOIN pg_description d" in sql
        assert "d.classoid = 'pg_class'::regclass" in sql
        assert "col_description(" not in sql and "obj_description(" not in sql
    assert "d.objsubid = 0" in tables_sql
    assert "d.objsubid = a.attnum" in columns_sql
    assert list(listed["description"]) == ["Orders"]
    assert list(described["description"]) == ["Order id"]


def test_redshift_late_binding_view_columns_carry_remarks() -> None:
    recorder = _Recorder(
        _attribute_rows(("s", "t", "a", "integer", False)),
        _views(("s", "lbv")),
        _svv_rows(("s", "lbv", "id", "bigint", None, 1)).assign(
            description=["Customer id"]
        ),
    )

    frame = recorder.connector.get_columns()

    assert "s.remarks AS description" in recorder.sent[2][0]
    lbv = frame[frame["table_name"] == "lbv"]
    assert list(lbv["description"]) == ["Customer id"]


def _views(*keys: tuple[str, str]) -> pd.DataFrame:
    return pd.DataFrame(list(keys), columns=["table_schema", "table_name"])


def test_redshift_late_binding_view_columns() -> None:
    recorder = _Recorder(
        _attribute_rows(("s", "t", "a", "integer", False)),
        _views(("s", "lbv")),
        _svv_rows(
            ("s", "lbv", "id", "bigint", None, 1),
            ("s", "lbv", "code", "character varying", "NO", 2),
            # Not readable by this user: svv_columns still lists it.
            ("s", "secret", "x", "integer", None, 1),
        ),
    )

    frame = recorder.connector.get_columns()

    readable_sql, lookup_sql = recorder.sent[1][0], recorder.sent[2][0]
    # The privilege check runs in a catalog-only statement...
    assert "has_table_privilege(c.oid, 'SELECT')" in readable_sql
    assert "svv_columns" not in readable_sql
    # ...and the svv_columns statement has no leader-node-only function and no
    # parameter; it joins on schema and name as separate values.
    assert "FROM svv_columns s JOIN (" in lookup_sql
    assert "has_table_privilege" not in lookup_sql
    assert "v.table_schema = s.table_schema AND v.table_name = s.table_name" in (
        lookup_sql
    )
    assert "ANY(" not in lookup_sql.upper()
    assert recorder.sent[2][1] is None

    lbv = frame[frame["table_name"] == "lbv"]
    assert list(lbv["column_name"]) == ["id", "code"]
    assert list(lbv["ordinal_position"]) == [1, 2]
    # Unknown nullability is read as nullable; 'NO' as not null.
    assert list(lbv["is_nullable"]) == [True, False]
    assert "secret" not in set(frame["table_name"])
    assert list(frame[frame["table_name"] == "t"]["column_name"]) == ["a"]


def test_redshift_tables_leave_out_unresolved_late_binding_views() -> None:
    tables = pd.DataFrame(
        [
            ("s", "t", TableTypes.BASE_TABLE),
            ("s", "lbv", TableTypes.VIEW),
            ("s", "gone", TableTypes.VIEW),
        ],
        columns=["table_schema", "table_name", "table_type"],
    )
    recorder = _Recorder(
        tables,
        _views(("s", "lbv"), ("s", "gone")),
        _svv_rows(("s", "lbv", "id", "bigint", None, 1)),
        _attribute_rows(("s", "t", "a", "integer", False)),
    )

    listed = recorder.connector.get_tables()
    described = recorder.connector.get_columns()

    # "gone" has no columns anywhere, so it is not listed; listing it would
    # make create_dataframe refuse the whole connection.
    assert list(listed["table_name"]) == ["t", "lbv"]
    assert set(described["table_name"]) == {"t", "lbv"}
    # svv_columns is read once per extraction and reused by get_columns.
    assert sum("FROM svv_columns" in sql for sql, _, _ in recorder.sent) == 1


def test_redshift_get_columns_alone_reads_svv_columns_afresh() -> None:
    # A per-table refresh, or a long-lived connector, calls get_columns without
    # get_tables: each call reads svv_columns again rather than reusing what an
    # earlier extraction found.
    recorder = _Recorder(
        _attribute_rows(("s", "t", "a", "integer", False)),
        _views(("s", "lbv")),
        _svv_rows(("s", "lbv", "id", "bigint", None, 1)),
        _attribute_rows(("s", "t", "a", "integer", False)),
        _views(("s", "lbv")),
        _svv_rows(
            ("s", "lbv", "id", "bigint", None, 1),
            ("s", "lbv", "added", "date", None, 2),
        ),
    )

    first = recorder.connector.get_columns()
    second = recorder.connector.get_columns()

    assert sum("FROM svv_columns" in sql for sql, _, _ in recorder.sent) == 2
    assert list(first[first["table_name"] == "lbv"]["column_name"]) == ["id"]
    assert list(second[second["table_name"] == "lbv"]["column_name"]) == [
        "id",
        "added",
    ]


class _Connector(RedshiftDatabase):
    """A Redshift connector that answers each statement by what it reads."""

    def __init__(self) -> None:  # no pool
        self._database_name = "dev"

    def execute(self, sql: str, parameters: Any = None, **kwargs: Any) -> pd.DataFrame:
        flat = _flat(sql)
        if "FROM svv_columns" in flat:
            return _svv_rows(("s", "lbv", "id", "bigint", None, 1))
        if "relkind = 'v'" in flat and "NOT EXISTS" in flat:
            return _views(("s", "lbv"), ("s", "gone"))
        if "FROM pg_attribute" in flat:
            return _attribute_rows(("s", "t", "a", "integer", False))
        if "information_schema.views" in flat:
            return pd.DataFrame(
                [("s", "lbv", "select 1"), ("s", "gone", "select 2")],
                columns=["table_schema", "table_name", "view_definition"],
            )
        if "FROM pg_class" in flat:
            return pd.DataFrame(
                [
                    ("s", "t", TableTypes.BASE_TABLE),
                    ("s", "lbv", TableTypes.VIEW),
                    ("s", "gone", TableTypes.VIEW),
                ],
                columns=["table_schema", "table_name", "table_type"],
            )
        if "FROM sys_query_history" in flat:
            return pd.DataFrame(columns=["end_time", "query_text"])
        if "pg_constraint" in flat:
            return pd.DataFrame()
        raise AssertionError(f"unexpected statement: {flat[:120]}")


def test_redshift_extraction_survives_an_unresolved_late_binding_view() -> None:
    # A healthy table and a resolvable view next to a view svv_columns cannot
    # resolve: the extraction goes through, without the unresolved view in
    # any frame, instead of create_dataframe refusing the connection.
    tables, columns, views, *_ = create_dataframe(_Connector())

    assert list(tables["table_name"]) == ["t", "lbv"]
    assert set(columns["table_name"]) == {"t", "lbv"}
    assert list(views["table_name"]) == ["lbv"]


def test_redshift_skips_svv_columns_without_late_binding_views() -> None:
    recorder = _Recorder(
        _attribute_rows(("s", "t", "a", "integer", False)), _no_late_binding_views()
    )

    frame = recorder.connector.get_columns()

    assert list(frame["table_name"]) == ["t"]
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
    # Only the connected database's statements.
    assert "database_name = %s" in sql
    assert parameters == ["dev", 6]


def _history_failing_with(error: Exception) -> RedshiftDatabase:
    connector = RedshiftDatabase.__new__(RedshiftDatabase)
    connector._database_name = "dev"

    def _fail(*args: Any, **kwargs: Any) -> pd.DataFrame:
        raise error

    connector.execute = _fail  # type: ignore[method-assign]
    return connector


@pytest.mark.parametrize(
    "error",
    [
        psycopg.errors.InsufficientPrivilege("permission denied"),
        psycopg.errors.UndefinedTable('relation "sys_query_history" does not exist'),
    ],
)
def test_redshift_query_history_unreadable_is_empty_with_a_warning(
    error: Exception, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("WARNING", logger="auto_ontology.connectors.redshift"):
        frame = _history_failing_with(error).get_queries()

    assert frame.empty
    assert list(frame.columns) == ["end_time", "query_text"]
    assert "query history not read" in caplog.text


@pytest.mark.parametrize(
    "error",
    [
        psycopg.OperationalError("connection to server was lost"),
        psycopg.errors.QueryCanceled("Query cancelled on user's request"),
    ],
)
def test_redshift_query_history_other_failures_are_raised(error: Exception) -> None:
    # Not "no history": an ingest that lost its connection must say so.
    with pytest.raises(type(error)):
        _history_failing_with(error).get_queries()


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


@pytest.mark.parametrize(
    "message",
    [
        # As the clusters tested word it.
        "Query cancelled on user's request",
        # As the AWS documentation for statement_timeout words it.
        "Query (150) canceled on user's request",
        "Query (150) cancelled on user's request",
        "Query canceled on user's request",
    ],
)
def test_redshift_cancel_is_statement_timeout(message: str) -> None:
    cancelled = psycopg.errors.QueryCanceled(message)
    database = _with_pool(RedshiftDatabase, _Connection(fail_with=cancelled))

    with pytest.raises(StatementTimeout):
        database.execute("SELECT 1", timeout_s=1)


@pytest.mark.parametrize(
    "message",
    ["Query cancelled on user's request", "Query (150) canceled on user's request"],
)
def test_redshift_cancel_without_our_timeout_is_not_relabelled(message: str) -> None:
    cancelled = psycopg.errors.QueryCanceled(message)
    database = _with_pool(RedshiftDatabase, _Connection(fail_with=cancelled))

    # read_only opens the transaction without a timeout of ours.
    with pytest.raises(psycopg.errors.QueryCanceled):
        database.execute("SELECT 1", read_only=True)


@pytest.mark.parametrize(
    "message",
    ["Query cancelled on user's request", "Query (150) canceled on user's request"],
)
def test_postgres_does_not_treat_a_user_cancel_as_a_timeout(message: str) -> None:
    cancelled = psycopg.errors.QueryCanceled(message)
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
        "SUM(CASE WHEN cond THEN amount END)",
        "DECIMAL(23,4)",
        "DISTINCT ON",
        "JSON_EXTRACT_PATH_TEXT",
        "DATEADD",
    ):
        assert must in rules
    assert rules != format_dialect_rules("postgres")
