# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Driver errors are classified by whether a different query could fix them."""

from __future__ import annotations

import time

import pytest

from auto_ontology.connectors.db_errors import (
    is_infrastructure_error,
    is_lost_during_query,
    is_resource_exhausted,
    is_session_lost,
    is_timeout_error,
)

# Verbatim shapes seen from Thrift-based engines. The handle error arrives
# wrapped in the driver's response repr, so matching has to survive that.
_SESSION_ERRORS = [
    "Invalid SessionHandle: 1f9c2c1e-0000-4c1e-9f00-2b0d5a7c9e11",
    "TExecuteStatementResp(status=TStatus(statusCode=3, "
    "errorMessage='Invalid SessionHandle: abc123'))",
    "Invalid session handle",
    "org.apache.kyuubi.KyuubiSQLException: Session does not exist",
    "The session is closed",
]

_CONNECTIVITY_ERRORS = [
    "[Errno 61] Connection refused",
    "Connection reset by peer",
    "TTransportException: Could not connect to hive.pdx-aws.data.nvidia.com:10000",
    "No connector available to execute SQL.",
    "Temporary failure in name resolution",
    "couldn't get a connection after 30.00 sec",
    "server closed the connection unexpectedly\n\tThis probably means the server "
    "terminated abnormally",
    "consuming input failed: server closed the connection unexpectedly",
    "the connection is closed",
    "terminating connection due to administrator command",
    "2003 (HY000): Can't connect to MySQL server on '127.0.0.1:3306' (61)",
    "2002 (HY000): Can't connect to local MySQL server through socket "
    "'/tmp/mysql.sock' (2)",
    "2005 (HY000): Unknown MySQL server host 'db.invalid' (8)",
    "2006 (HY000): MySQL server has gone away",
    "2013 (HY000): Lost connection to MySQL server during query",
    "2013 (HY000): Lost connection to server during query",
    "2055 (HY000): Lost connection to MySQL server at 'db:3306', system error: 32",
    "query failed: 2006 (HY000): Server has gone away",
    "('HY000', \"[HY000] [MySQL][ODBC 8.0(w) Driver]Can't connect to MySQL server "
    "on 'db:3306' (61) (2003) (SQLDriverConnect)\")",
]

# These are the whole point of the distinction: each one is plausibly fixed by
# generating different SQL, so they must stay eligible for reconstruction.
_SQL_ERRORS = [
    "Table or view not found: nvdp.nvdp_telemetry_bot.tbl_Nope",
    "cannot resolve 'activity_typ' given input columns: [activity_type, ts]",
    "[PARSE_SYNTAX_ERROR] Syntax error at or near 'GROUP'",
    "AMBIGUOUS_REFERENCE: Reference 'id' is ambiguous",
    "Cannot cast STRING to TIMESTAMP",
    "PERMISSION_DENIED: User does not have SELECT on table raw.events",
    # MySQL quotes the identifier it does not know, whatever it says.
    "1054 (42S22): Unknown column 'lost connection total' in 'field list'",
    "1054 (42S22): Unknown column 'lost connection to server during query' in "
    "'field list'",
    "1054 (42S22): Unknown column 'server has gone away' in 'where clause'",
    "1054 (42S22): Unknown column 'region: lost connection to server' in 'field list'",
    "1054 (42S22): Unknown column 'zone) server has gone away' in 'field list'",
    "1054 (42S22): Unknown column '[MySQL][ODBC x]lost connection to server' in "
    "'field list'",
    "('42S22', \"[42S22] [MySQL][ODBC 8.0(w) Driver][mysqld-8.0.36]Unknown column "
    "'[MySQL][ODBC x]lost connection to server' in 'field list' (1054)\")",
    "1054 (42S22): Unknown column 'a] lost connection to server during query' in "
    "'field list'",
]


@pytest.mark.parametrize("message", _SESSION_ERRORS)
def test_session_loss_is_recognised(message: str) -> None:
    assert is_session_lost(message)
    assert is_infrastructure_error(message)


@pytest.mark.parametrize("message", _CONNECTIVITY_ERRORS)
def test_connectivity_failures_are_infrastructure_but_not_session_loss(
    message: str,
) -> None:
    """Only a lost session is worth reopening; the rest are surfaced as-is."""
    assert is_infrastructure_error(message)
    assert not is_session_lost(message)


@pytest.mark.parametrize("message", _SQL_ERRORS)
def test_sql_errors_stay_reconstructable(message: str) -> None:
    assert not is_lost_during_query(message)
    assert not is_infrastructure_error(message)
    assert not is_session_lost(message)


def test_accepts_an_exception_as_well_as_a_string() -> None:
    """Connectors hold the exception; the graph only keeps ``str(exc)``."""
    error = RuntimeError("Invalid SessionHandle: deadbeef")

    assert is_session_lost(error)
    assert is_infrastructure_error(error)


# ----------------------------------------------------------------------
# Markers echoed back inside the caller's own statement
# ----------------------------------------------------------------------


def test_a_marker_in_the_echoed_statement_is_not_a_diagnosis() -> None:
    """Spark pastes the statement it rejected after ``== SQL ==``.

    A filter on the literal 'connection reset' would otherwise be read as a
    verdict on the connection, abandoning a query a rewrite could have fixed.
    """
    statement = "SELECT * FROM logs WHERE error_msg = 'connection reset'"
    error = (
        "org.apache.spark.sql.catalyst.parser.ParseException: "
        "[PARSE_SYNTAX_ERROR] Syntax error at or near 'FORM'\n"
        f"== SQL ==\n{statement}"
    )

    assert not is_infrastructure_error(error, statement)
    assert not is_infrastructure_error(error), "the delimiter alone should be enough"


def test_a_marker_in_an_inline_echo_is_not_a_diagnosis() -> None:
    """Kyuubi often inlines the statement instead of using the delimiter."""
    statement = "SELECT id FROM t WHERE msg = 'Invalid SessionHandle'"
    error = f"Error operating ExecuteStatement: cannot resolve 'msg' in {statement}"

    assert not is_session_lost(error, statement)
    assert not is_infrastructure_error(error, statement)


def test_a_real_diagnosis_survives_an_echoed_statement() -> None:
    """Stripping the echo must not hide what the server said on its own behalf."""
    statement = "SELECT activity_type FROM nvdp.nvdp_telemetry_bot.tbl_CodeActivity"
    error = f"Invalid SessionHandle: deadbeef (while running: {statement})"

    assert is_session_lost(error, statement)
    assert is_infrastructure_error(error, statement)


def test_a_marker_in_a_re_rendered_plan_is_not_a_diagnosis() -> None:
    """Spark answers an analysis failure with the plan, not the SQL.

    There is no ``== SQL ==`` delimiter and the literal loses its quotes, so
    nothing in the message matches the statement verbatim -- but the phrase is
    still the caller's own text, and the query is still worth rewriting.
    """
    statement = "SELECT * FROM logs WHERE msg = 'connection reset'"
    error = (
        "org.apache.spark.sql.AnalysisException: cannot resolve 'activity_typ' "
        "given input columns: [msg, ts]; line 1 pos 7;\n"
        "'Project [*]\n"
        "+- 'Filter (msg = connection reset)\n"
        "   +- 'UnresolvedRelation [logs]"
    )

    assert not is_infrastructure_error(error, statement)
    assert not is_session_lost(error, statement)


def test_a_re_indented_echo_still_strips() -> None:
    """Engines re-wrap the statement they echo; collapsed forms still match."""
    statement = "SELECT id\n  FROM t\n WHERE msg = 'broken pipe'"
    error = (
        "ParseException: Syntax error at or near 'FORM'\n"
        "== SQL ==\n"
        "SELECT id FROM t WHERE msg = 'broken pipe'"
    )

    assert not is_infrastructure_error(error, statement)


def test_a_real_diagnosis_survives_a_re_rendered_plan() -> None:
    """Stripping literals must not swallow the server's own verdict."""
    statement = "SELECT * FROM logs WHERE msg = 'connection reset'"
    error = f"Invalid SessionHandle: deadbeef (while running: {statement})"

    assert is_session_lost(error, statement)
    assert is_infrastructure_error(error, statement)


def test_stripping_a_literal_cannot_splice_a_marker_into_existence() -> None:
    """Fragments are replaced with a space, never deleted outright."""
    statement = "SELECT 'ion ref' FROM t"
    error = "cannot resolve 'connect'ion ref'used'"

    assert not is_infrastructure_error(error, statement)


def test_pool_timeout_exception_is_infrastructure() -> None:
    """psycopg_pool's own exception type is recognised, not just its message."""
    from psycopg_pool import PoolTimeout

    assert is_infrastructure_error(PoolTimeout("no free connection"))


def _resource_errors() -> list[Exception]:
    """What each driver raises, built from its own exception classes."""
    import duckdb
    import mysql.connector.errors as mysql_errors
    import psycopg.errors
    from trino.exceptions import TrinoQueryError

    return [
        TrinoQueryError(
            {
                "errorName": "EXCEEDED_LOCAL_MEMORY_LIMIT",
                "errorType": "INSUFFICIENT_RESOURCES",
                "message": "Query exceeded per-node memory limit of 1GB",
            }
        ),
        psycopg.errors.OutOfMemory("out of memory"),
        psycopg.errors.DiskFull("could not write to file: No space left on device"),
        mysql_errors.DatabaseError("The table '/tmp/#sql1' is full", errno=1114),
        duckdb.OutOfMemoryException("failed to allocate data of size 1 GiB"),
        RuntimeError(
            "Code: 241. DB::Exception: Query memory limit exceeded. "
            "(MEMORY_LIMIT_EXCEEDED) (version 25.1)"
        ),
        RuntimeError("400 Resources exceeded during query execution: too much memory"),
        RuntimeError("ORA-01652: unable to extend temp segment by 128"),
    ]


def test_running_out_of_memory_or_disk_is_recognised() -> None:
    """A cheaper query can still work, so the source is not treated as down."""
    for error in _resource_errors():
        assert is_resource_exhausted(error), error
        assert not is_infrastructure_error(error), error


def test_other_failures_are_not_exhausted_resources() -> None:
    import mysql.connector.errors as mysql_errors
    from trino.exceptions import TrinoUserError

    errors = [
        *map(RuntimeError, _SQL_ERRORS + _CONNECTIVITY_ERRORS),
        TrinoUserError({"errorName": "TYPE_MISMATCH", "errorType": "USER_ERROR"}),
        mysql_errors.ProgrammingError(
            "Unknown column 'resources exceeded during query execution'", errno=1054
        ),
        OSError(1114, "not MySQL's 1114"),
    ]
    for error in errors:
        assert not is_resource_exhausted(error), error

    statement = "SELECT 1 FROM t WHERE e = '(MEMORY_LIMIT_EXCEEDED)'"
    assert not is_resource_exhausted(RuntimeError(f"bad: {statement}"), statement)


# ----------------------------------------------------------------------
# Timeouts, whose marker is a word that names contain
# ----------------------------------------------------------------------

_TIMEOUT_NAMES_SQL = (
    'SELECT "request_timeout_ms" FROM "public"."session_timeouts" '
    'WHERE "timeout" IN (SELECT "id" FROM "public"."time")'
)


@pytest.mark.parametrize(
    "message",
    [
        "canceling statement due to statement timeout",
        "HTTPSConnectionPool(host='h', port=443): Read timed out.",
        "java.net.SocketTimeoutException: no response",
        "[HYT00] [Microsoft][ODBC Driver 18 for SQL Server]Query timeout expired",
        # pyodbc puts its whole message in quotes.
        "('HYT00', '[HYT00] [Microsoft][ODBC Driver 18 for SQL Server]Query timeout "
        "expired (0) (SQLExecDirectW)')",
        "Couldn't finish: the query timed out and can't be resumed",
        "Timed out while casting the value 'abc'",
        "Code: 159. DB::Exception: (TIMEOUT_EXCEEDED)",
    ],
)
def test_a_timeout_is_recognised_whatever_the_statement_names(message: str) -> None:
    assert is_timeout_error(message)
    assert is_timeout_error(RuntimeError(message), _TIMEOUT_NAMES_SQL)


@pytest.mark.parametrize(
    "message",
    [
        'column "request_timeout_ms" does not exist',
        "permission denied for table session_timeouts",
        "Invalid column name 'timeout'.",
        'ORA-00904: "REQUEST_TIMEOUT_MS": invalid identifier',
        f"operator does not exist: integer = text\nLINE 1: {_TIMEOUT_NAMES_SQL}",
        'operator does not exist\nLINE 1: ...(SELECT "request_timeout_...\n   ^',
        'operator does not exist\nLINE 1: ..._timeout_ms" FROM "public"."sess...\n   ^',
        'operator does not exist\nLINE 1: ...(SELECT "session"."timeout...\n   ^',
        "You have an error in your SQL syntax near 'IN (SELECT `request_timeout_' "
        "at line 1",
        "You have an error in your SQL syntax near 'FROM public.session_timeout' at "
        "line 1",
    ],
)
def test_a_name_containing_timeout_is_not_a_timeout(message: str) -> None:
    assert not is_timeout_error(message, _TIMEOUT_NAMES_SQL)


@pytest.mark.parametrize(
    "message",
    [
        "Code: 159. DB::Exception: (TIMEOUT_EXCEEDED)",
        "[STATEMENT_TIMEOUT] The statement was cancelled",
        "java.net.SocketTimeoutException: no response",
    ],
)
def test_a_diagnosis_inside_a_longer_name_is_still_a_timeout(message: str) -> None:
    statement = (
        'SELECT "statement_timeout_id" FROM "timeout_exceeded_events" '
        'WHERE "id" IN (SELECT "id" FROM "sockettimeoutexceptions")'
    )

    assert is_timeout_error(message, statement)
    assert not is_timeout_error(
        "permission denied for table timeout_exceeded_events", statement
    )


@pytest.mark.parametrize(
    "statement",
    [
        "SELECT timeout FROM events",
        "SELECT timeout\n  FROM events",
        "SELECT [timeout] FROM [events]",
    ],
)
def test_an_echoed_statement_that_names_timeout_plainly_is_not_a_timeout(
    statement: str,
) -> None:
    """The echo is dropped whole, and only the echo: the server's word stays."""
    error = f'column "missing" does not exist\nLINE 1: {statement}'
    timeout = f"canceling statement due to statement timeout: {statement}"

    assert not is_timeout_error(error, statement)
    assert is_timeout_error(timeout, statement)


@pytest.mark.parametrize("statement", [None, 'SELECT "status_ref" FROM "orders"'])
@pytest.mark.parametrize(
    "value", ["TIMEOUT", "request timeout expired", "it's timed out"]
)
@pytest.mark.parametrize(
    "message",
    [
        "Conversion failed when converting the varchar value '{}' to data type int.",
        "('22018', \"[22018] [Microsoft][ODBC Driver 18 for SQL Server][SQL Server]"
        "Conversion failed when converting the varchar value '{}' to data type int. "
        '(245) (SQLExecDirectW)")',
        'invalid input syntax for type double precision: "{}"\nLINE 1: SELECT 1',
        "Conversion Error: Could not convert string '{}' to INT32",
        'Conversion Error: invalid timestamp field format: "{}", expected format is '
        "(YYYY-MM-DD HH:MM:SS)",
        'Conversion Error: time field value out of range: "{}", expected format is '
        "([YYYY-MM-DD ]HH:MM:SS[.MS])",
        "Code: 6. DB::Exception: Cannot parse string '{}' as Int32",
        "Truncated incorrect DOUBLE value: '{}'",
        "Cannot cast '{}' to BIGINT",
    ],
    ids=[
        "sqlserver",
        "sqlserver-pyodbc",
        "postgres",
        "duckdb",
        "duckdb-timestamp",
        "duckdb-time",
        "clickhouse",
        "mysql",
        "trino",
    ],
)
def test_a_quoted_value_is_not_a_timeout(
    message: str, value: str, statement: str | None
) -> None:
    assert not is_timeout_error(message.format(value), statement)


def test_a_very_long_word_is_classified_quickly() -> None:
    word = "x" * 30_000
    started = time.monotonic()

    assert not is_timeout_error(word)
    assert is_timeout_error(f"{word}timeout")
    # Quoted values that never end.
    assert not is_timeout_error("value 'x " * 10_000)
    assert time.monotonic() - started < 2


@pytest.mark.parametrize(
    "message",
    [
        "[STATEMENT_TIMEOUT] The statement was cancelled",
        "Code: 159. DB::Exception: (TIMEOUT_EXCEEDED)",
    ],
)
def test_a_bracketed_code_is_a_timeout_when_the_statement_names_it(
    message: str,
) -> None:
    statement = 'SELECT "statement_timeout", "timeout_exceeded" FROM "settings"'

    assert is_timeout_error(message, statement)
    assert not is_timeout_error('column "statement_timeout" does not exist', statement)


def test_other_errors_are_not_timeouts() -> None:
    assert not is_timeout_error("operator does not exist: integer = text")
