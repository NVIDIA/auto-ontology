# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Chat SQL logging reports the statement and the credential behind it."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest
from pytest import LogCaptureFixture

from auto_ontology.connectors.databricks import AUTH_SSO_FEDERATION, AUTH_STORED_TOKEN
from auto_ontology.infra import deadline
from auto_ontology.infra.feature_flags import DEFAULT_SQL_QUERY_TIMEOUT_SECONDS
from auto_ontology.retrieval.text_to_sql import chat_sql
from auto_ontology.retrieval.text_to_sql.chat_sql import (
    _MAX_LOGGED_SQL_CHARS,
    ReadOnlyViolation,
    assert_read_only_sql,
    execute_chat_sql,
    log_chat_sql,
    truncate_sql,
)

_LOGGER = "auto_ontology.retrieval.text_to_sql.chat_sql"


@pytest.fixture
def configured_timeout(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Stub the settings read; append to the list to change the stored value."""
    stored = [DEFAULT_SQL_QUERY_TIMEOUT_SECONDS]
    monkeypatch.setattr(chat_sql, "get_sql_query_timeout_seconds", lambda: stored[-1])
    return stored


def test_logs_sso_federated_credential(caplog: LogCaptureFixture) -> None:
    connector = SimpleNamespace(database_name="kdc_ca1", auth_mode=AUTH_SSO_FEDERATION)

    with caplog.at_level(logging.INFO, logger=_LOGGER):
        log_chat_sql(connector, "SELECT 1")

    assert f"[kdc_ca1] Executing chat SQL as {AUTH_SSO_FEDERATION}:\nSELECT 1" in [
        r.getMessage() for r in caplog.records
    ]


def test_logs_stored_token_credential(caplog: LogCaptureFixture) -> None:
    connector = SimpleNamespace(database_name="kdc_ca1", auth_mode=AUTH_STORED_TOKEN)

    with caplog.at_level(logging.INFO, logger=_LOGGER):
        log_chat_sql(connector, "SELECT 1")

    assert f"[kdc_ca1] Executing chat SQL as {AUTH_STORED_TOKEN}:\nSELECT 1" in [
        r.getMessage() for r in caplog.records
    ]


def test_omits_credential_for_connectors_without_auth_mode(
    caplog: LogCaptureFixture,
) -> None:
    """Postgres et al. have one fixed credential — don't imply otherwise."""
    connector = SimpleNamespace(database_name="mydb")

    with caplog.at_level(logging.INFO, logger=_LOGGER):
        log_chat_sql(connector, "SELECT 1")

    messages = [r.getMessage() for r in caplog.records]
    assert "[mydb] Executing chat SQL:\nSELECT 1" in messages
    assert not any("as the" in m for m in messages)


def test_probe_queries_are_labelled(caplog: LogCaptureFixture) -> None:
    connector = SimpleNamespace(database_name="kdc_ca1", auth_mode=AUTH_STORED_TOKEN)

    with caplog.at_level(logging.INFO, logger=_LOGGER):
        log_chat_sql(connector, "SELECT 1", kind="probe SQL")

    assert any("Executing probe SQL as" in r.getMessage() for r in caplog.records)


def test_unknown_database_name_does_not_crash(caplog: LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger=_LOGGER):
        log_chat_sql(SimpleNamespace(), "SELECT 1")

    assert "[unknown] Executing chat SQL:\nSELECT 1" in [
        r.getMessage() for r in caplog.records
    ]


def test_long_sql_is_truncated() -> None:
    assert truncate_sql("SELECT 1") == "SELECT 1"

    truncated = truncate_sql("x" * (_MAX_LOGGED_SQL_CHARS + 50))
    assert truncated.startswith("x" * 100)
    assert "[50 more chars]" in truncated


class _Recorder:
    """Connector stub recording how ``execute`` was called."""

    database_name = "kdc_ca1"

    def __init__(
        self, supports_timeout: bool, supports_read_only: bool = False
    ) -> None:
        self.supports_statement_timeout = supports_timeout
        self.supports_read_only = supports_read_only
        self.calls: list[tuple[str, dict]] = []

    def execute(self, sql: str, **kwargs: object) -> str:
        self.calls.append((sql, kwargs))
        return "df"


def test_chat_sql_is_capped_at_30_seconds(configured_timeout: list[int]) -> None:
    connector = _Recorder(supports_timeout=True)

    assert execute_chat_sql(connector, "SELECT 1") == "df"
    assert connector.calls == [
        ("SELECT 1", {"timeout_s": DEFAULT_SQL_QUERY_TIMEOUT_SECONDS})
    ]
    assert DEFAULT_SQL_QUERY_TIMEOUT_SECONDS == 30


def test_chat_sql_uses_the_configured_timeout(configured_timeout: list[int]) -> None:
    """Read per statement, so a change in Settings > Management applies to the next one."""
    connector = _Recorder(supports_timeout=True)

    configured_timeout.append(90)
    execute_chat_sql(connector, "SELECT 1")
    configured_timeout.append(5)
    execute_chat_sql(connector, "SELECT 2")

    assert [kwargs for _, kwargs in connector.calls] == [
        {"timeout_s": 90},
        {"timeout_s": 5},
    ]


def test_without_settings_the_default_is_30_seconds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No frontend means no ``configurations`` table; the read must fall back."""

    def _boom(*args: object, **kwargs: object) -> None:
        raise RuntimeError("relation does not exist")

    monkeypatch.setattr(
        "auto_ontology.infra.feature_flags._read_configuration_row", _boom
    )
    connector = _Recorder(supports_timeout=True)

    execute_chat_sql(connector, "SELECT 1")

    assert connector.calls == [("SELECT 1", {"timeout_s": 30})]


def test_connectors_without_timeout_support_are_called_unchanged() -> None:
    """A connector without a cap must not get an argument it would reject."""
    connector = _Recorder(supports_timeout=False)

    execute_chat_sql(connector, "SELECT 1")

    assert connector.calls == [("SELECT 1", {})]


def test_probe_sql_is_also_capped(configured_timeout: list[int]) -> None:
    connector = _Recorder(supports_timeout=True)

    execute_chat_sql(connector, "SELECT 1", kind="probe SQL")

    assert connector.calls[0][1] == {"timeout_s": DEFAULT_SQL_QUERY_TIMEOUT_SECONDS}


def test_an_explicit_timeout_overrides_the_configured_one(
    configured_timeout: list[int],
) -> None:
    connector = _Recorder(supports_timeout=True)

    execute_chat_sql(connector, "SELECT 1", timeout_s=7)

    assert connector.calls == [("SELECT 1", {"timeout_s": 7})]


@pytest.mark.parametrize(
    ("configured", "own", "left", "cap"),
    [
        (30, None, 4.5, 4.5),
        (30, None, 100.0, 30),
        (30, 7, 4.5, 4.5),
        (30, 7, 100.0, 7),
        (5, 7, 100.0, 5),
        (30, None, 0.002, 0.002),
    ],
)
def test_under_a_deadline_the_smallest_limit_wins(
    configured_timeout: list[int],
    monkeypatch: pytest.MonkeyPatch,
    configured: int,
    own: float | None,
    left: float,
    cap: float,
) -> None:
    configured_timeout.append(configured)
    monkeypatch.setattr(deadline, "remaining", lambda: left)
    connector = _Recorder(supports_timeout=True)

    execute_chat_sql(connector, "SELECT 1", timeout_s=own)

    assert connector.calls == [("SELECT 1", {"timeout_s": cap})]


@pytest.mark.parametrize("supports_timeout", [True, False])
def test_no_statement_starts_after_the_deadline(
    configured_timeout: list[int], supports_timeout: bool
) -> None:
    connector = _Recorder(supports_timeout=supports_timeout)
    deadline.start(0)
    try:
        with pytest.raises(deadline.DeadlineExceeded):
            execute_chat_sql(connector, "SELECT 1", timeout_s=7)
    finally:
        deadline.start(None)

    assert connector.calls == []


def test_time_spent_reading_the_setting_counts_against_the_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The setting comes from a database that may itself be slow to answer."""
    now = [100.0]
    monkeypatch.setattr(deadline, "time", SimpleNamespace(monotonic=lambda: now[0]))

    def slow_setting() -> int:
        now[0] += 3
        return 30

    monkeypatch.setattr(chat_sql, "get_sql_query_timeout_seconds", slow_setting)
    connector = _Recorder(supports_timeout=True)
    deadline.start(8)
    try:
        execute_chat_sql(connector, "SELECT 1")
    finally:
        deadline.start(None)

    assert connector.calls == [("SELECT 1", {"timeout_s": 5.0})]


def test_chat_sql_runs_read_only_where_the_connector_supports_it(
    configured_timeout: list[int],
) -> None:
    connector = _Recorder(supports_timeout=True, supports_read_only=True)

    execute_chat_sql(connector, "SELECT 1", timeout_s=7)

    assert connector.calls == [("SELECT 1", {"read_only": True, "timeout_s": 7})]


def test_read_only_does_not_depend_on_timeout_support() -> None:
    connector = _Recorder(supports_timeout=False, supports_read_only=True)

    execute_chat_sql(connector, "SELECT 1")

    assert connector.calls == [("SELECT 1", {"read_only": True})]


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM orders WHERE id = 1",
        "UPDATE orders SET amount = 0",
        "INSERT INTO orders SELECT * FROM orders",
        "SELECT 1; DROP TABLE orders",
        "SELECT * INTO backup FROM orders",
        "WITH d AS (DELETE FROM orders RETURNING *) SELECT * FROM d",
        "CREATE TABLE x AS SELECT 1",
        "TRUNCATE TABLE orders",
        "",
    ],
)
def test_write_statements_are_refused_before_execution(sql: str) -> None:
    connector = _Recorder(supports_timeout=False)

    with pytest.raises(ReadOnlyViolation):
        execute_chat_sql(connector, sql)

    assert connector.calls == []


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 1",
        "select update_count, into_flag FROM t",
        "WITH a AS (SELECT 1 AS x) SELECT * FROM a;",
        "SELECT 1 UNION ALL SELECT 2",
        "(SELECT 1)",
    ],
)
def test_read_only_queries_pass_the_gate(sql: str) -> None:
    assert_read_only_sql(sql, "postgres")


def test_unparseable_sql_falls_back_to_a_conservative_check() -> None:
    assert_read_only_sql("SELECT ((( FROM", "postgres")
    with pytest.raises(ReadOnlyViolation):
        assert_read_only_sql("DELETE FROM ((( x", "postgres")


@pytest.mark.parametrize(
    "sql",
    [
        "WITH c AS (SELECT ((( FROM x) DELETE FROM orders",
        "SELECT ((( FROM x; DROP TABLE y",
        "/* hi */ UPDATE orders SET a = 1 -- SELECT",
    ],
)
def test_fallback_refuses_writes_that_sqlglot_cannot_parse(sql: str) -> None:
    with pytest.raises(ReadOnlyViolation):
        assert_read_only_sql(sql, "postgres")


def test_fallback_ignores_comments_and_literals() -> None:
    assert_read_only_sql("/* hint */ SELECT ((( FROM x WHERE n = 'a;delete'", "oracle")


def test_select_for_update_is_refused() -> None:
    with pytest.raises(ReadOnlyViolation):
        assert_read_only_sql("SELECT * FROM orders FOR UPDATE", "oracle")


def test_a_refused_write_is_logged_as_a_warning(caplog: LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO), pytest.raises(ReadOnlyViolation):
        execute_chat_sql(_Recorder(supports_timeout=False), "DELETE FROM orders")

    assert "Refused" in caplog.text
    assert "Executing" not in caplog.text


@pytest.mark.parametrize(
    ("sql", "dialect"),
    [
        ("SELECT 1\nDELETE FROM orders", "tsql"),
        ("SELECT 1 DROP TABLE orders", "tsql"),
        ("SELECT 1 /*!50000 INTO OUTFILE '/tmp/x' */", "mysql"),
    ],
)
def test_batches_sqlglot_merges_and_executable_comments_are_refused(
    sql: str, dialect: str
) -> None:
    with pytest.raises(ReadOnlyViolation):
        assert_read_only_sql(sql, dialect)


def test_write_keywords_used_as_functions_or_names_pass() -> None:
    assert_read_only_sql(
        "SELECT insert('a', 1, 1, 'b'), replace(x, 'a', 'b') FROM t", "mysql"
    )
    assert_read_only_sql('SELECT update_count, "delete" FROM t', "postgres")


def test_aliases_and_quoted_markers_are_not_mistaken_for_writes() -> None:
    assert_read_only_sql("SELECT 1 AS update", "postgres")
    assert_read_only_sql("SELECT t.delete FROM t", "postgres")
    assert_read_only_sql("SELECT '/*!' AS marker", "postgres")


def test_a_quote_in_an_ordinary_comment_cannot_hide_an_executable_comment() -> None:
    sql = "SELECT 1 /* ' */ /*!50000 INTO OUTFILE '/tmp/x' */"
    with pytest.raises(ReadOnlyViolation):
        assert_read_only_sql(sql, "mysql")


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT copy FROM dbo.t",
        "SELECT a FROM t UNION SELECT a FROM u OPTION (MERGE UNION)",
        "SELECT a FROM t JOIN u ON t.a = u.a OPTION (MERGE JOIN)",
    ],
)
def test_copy_columns_and_merge_hints_pass(sql: str) -> None:
    assert_read_only_sql(sql, "tsql")


def test_dashes_without_a_space_cannot_hide_an_executable_comment() -> None:
    with pytest.raises(ReadOnlyViolation):
        assert_read_only_sql("SELECT 1--1 /*!50000 INTO OUTFILE '/tmp/x' */", "mysql")


def test_executable_comments_are_only_a_concern_on_mysql_family_servers() -> None:
    assert_read_only_sql("SELECT '/*!' AS marker", "postgres")
    with pytest.raises(ReadOnlyViolation):
        assert_read_only_sql("SELECT '/*!' AS marker", None)


def test_command_named_columns_pass() -> None:
    assert_read_only_sql("SELECT vacuum FROM dbo.t", "tsql")


def test_mariadb_executable_comments_are_refused() -> None:
    with pytest.raises(ReadOnlyViolation):
        assert_read_only_sql("SELECT 1 /*M! INTO OUTFILE '/tmp/x' */", "mysql")


def test_replace_named_columns_and_tables_pass() -> None:
    assert_read_only_sql("SELECT replace FROM t", "postgres")
    assert_read_only_sql("SELECT a FROM replace", "postgres")
