# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import logging
from unittest.mock import patch

import pytest
from pytest import MonkeyPatch

from auto_ontology.connectors.registry import (
    PostgresDatabase,
    create_connector,
    get_connectors,
    invalidate_connectors_cache,
    parse_connection_strings,
    redact_connection_string,
)


@pytest.mark.parametrize(
    "connection_string, expected",
    [
        (
            "postgresql://test-secret:test-secret@db.example/test",
            "postgresql://test-secret:***@db.example/test",
        ),
        (
            "postgresql://my-test-secret:test-secret@db.example/test",
            "postgresql://my-test-secret:***@db.example/test",
        ),
        (
            "postgresql://user:p%40ss%3Aword@[::1]:5432/test",
            "postgresql://user:***@[::1]:5432/test",
        ),
        ("postgresql://user@db.example/test", "postgresql://user@db.example/test"),
        ("postgresql://user:@db.example/test", "postgresql://user:@db.example/test"),
        ("postgresql://:secret@db.example/test", "postgresql://:***@db.example/test"),
        (
            "postgresql://user:p/ss@db.example/test",
            "postgresql://user:***@db.example/test",
        ),
        (
            "postgresql://user:p?ss@db.example/test",
            "postgresql://user:***@db.example/test",
        ),
        (
            "postgresql://user:p#ss@db.example/test",
            "postgresql://user:***@db.example/test",
        ),
        (
            "postgresql://user:p@ss@db.example/test",
            "postgresql://user:***@db.example/test",
        ),
        (
            "postgresql://user:p/s?a=1#b@db.example:5432/test?token=SECRET#frag",
            "postgresql://user:***@db.example:5432/test?token=***#frag",
        ),
        (
            "postgresql://user:p?token=foo@db.example/test",
            "postgresql://user:***@db.example/test",
        ),
        (
            "postgresql://user:p@a/b@db.example/test",
            "postgresql://user:***@db.example/test",
        ),
        (
            "postgresql://user:p@a?k=v@db.example/test",
            "postgresql://user:***@db.example/test",
        ),
        (
            "postgresql://user:p@a#b@db.example/test",
            "postgresql://user:***@db.example/test",
        ),
        (
            "postgresql://user:p[ss@db.example/test",
            "postgresql://user:***@db.example/test",
        ),
        (
            "postgresql://user:secret\u2100pw@db.example/test",
            "postgresql://user:***@db.example/test",
        ),
        (
            "postgresql://user:secret@/mydb?host=/var/run/postgresql",
            "postgresql://user:***@/mydb?host=/var/run/postgresql",
        ),
        (
            "snowflake://alice@corp.com:secret@acct/db",
            "snowflake://alice@corp.com:***@acct/db",
        ),
        (
            "snowflake://user:p?w@acct?%70rivate_key=PEM&warehouse=WH",
            "snowflake://user:***@acct?%70rivate_key=***&warehouse=WH",
        ),
        (
            "postgresql://u:secret@db.example/t?email=bob@example.com&token=SECRET",
            "postgresql://u:***@db.example/t?email=bob@example.com&token=***",
        ),
        (
            "postgresql://u:secret@db.example/t?token=SECRET&email=bob@example.com",
            "postgresql://u:***@db.example/t?token=***&email=bob@example.com",
        ),
        (
            "snowflake://u@acct:443?private_key=PEM&email=bob@example.com",
            "snowflake://u@acct:443?private_key=***&email=bob@example.com",
        ),
        (
            "bigquery://proj?credentials=KEY&sa=bot@proj.iam.gserviceaccount.com",
            "bigquery://proj?credentials=***&sa=bot@proj.iam.gserviceaccount.com",
        ),
        (
            "bigquery://proj?%63redentials=KEY#frag",
            "bigquery://proj?%63redentials=***#frag",
        ),
        (
            "sqlite:///tmp/a:b/user@host.db",
            "sqlite:///tmp/a:b/user@host.db",
        ),
    ],
)
def test_redact_masks_the_password_segment(
    connection_string: str, expected: str
) -> None:
    assert redact_connection_string(connection_string) == expected


@pytest.mark.parametrize(
    "connection_string, secret",
    [
        ("snowflake://u@acct?private_key=PEMBODY&warehouse=WH", "PEMBODY"),
        ("snowflake://u@acct?private_key_passphrase=PHRASE", "PHRASE"),
        ("kyuubi://u@h:10000/db?truststore_password=TSPW", "TSPW"),
        ("trino://u@h/hive?access_token=TOK", "TOK"),
        ("postgresql://u@h/db?password=PW", "PW"),
    ],
)
def test_redact_masks_secrets_in_the_query_string(
    connection_string: str, secret: str
) -> None:
    redacted = redact_connection_string(connection_string)
    assert secret not in redacted
    assert "***" in redacted


def test_redact_keeps_non_secret_query_params() -> None:
    redacted = redact_connection_string(
        "snowflake://u:pw@acct?warehouse=WH&database=DB&private_key=K"
    )
    assert redacted == "snowflake://u:***@acct?warehouse=WH&database=DB&private_key=***"


def test_connector_failure_logs_the_redacted_password(
    caplog: pytest.LogCaptureFixture,
) -> None:
    connection_string = "postgresql://test-secret:test-secret@db.example/test"
    with patch.object(
        PostgresDatabase,
        "__init__",
        side_effect=RuntimeError("test connection failure"),
    ):
        with (
            caplog.at_level(logging.ERROR),
            pytest.raises(RuntimeError, match="test connection failure"),
        ):
            create_connector(connection_string)

    assert "postgresql://test-secret:***@db.example/test" in caplog.text
    assert connection_string not in caplog.text


@pytest.mark.parametrize(
    "connection_string, secret",
    [
        ("postgresql://user:s3cr3t/pw@db.example/test", "s3cr3t/pw"),
        ("postgresql://user:s3cr3t?pw@db.example/test", "s3cr3t?pw"),
        ("postgresql://user:s3cr3t#pw@db.example/test", "s3cr3t#pw"),
    ],
)
def test_connector_failure_redacts_unencoded_delimiter_passwords(
    connection_string: str,
    secret: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with patch.object(
        PostgresDatabase,
        "__init__",
        side_effect=RuntimeError("connection refused"),
    ):
        with (
            caplog.at_level(logging.ERROR),
            pytest.raises(RuntimeError, match="connection refused"),
        ):
            create_connector(connection_string)

    assert "postgresql://user:***@db.example/test" in caplog.text
    assert secret not in caplog.text


@pytest.mark.parametrize(
    "connection_string",
    [
        "postgresql://user:top-secret\u2100pw@db.example/test",
        "postgresql://user:p[top-secret]/pw@db.example/test",
    ],
)
def test_create_connector_masks_urlparse_value_error_netloc(
    connection_string: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caller_logger = logging.getLogger("test.caller")
    with caplog.at_level(logging.WARNING):
        with pytest.raises(ValueError) as exc_info:
            create_connector(connection_string)

        exc = exc_info.value
        assert exc.__cause__ is None
        assert exc.__suppress_context__ is True
        assert "postgresql://user:***@db.example/test" in str(exc)
        assert "top-secret" not in str(exc)

        # Callers that log the re-raised exception (e.g. resolve_database_names,
        # _dialect_by_database_name) must not receive or log raw credentials.
        try:
            raise exc
        except ValueError as err:
            caller_logger.exception("failed to open connector")
            caller_logger.warning("could not connect (%s)", err)

    assert "postgresql://user:***@db.example/test" in caplog.text
    assert "top-secret" not in caplog.text


def test_create_connector_masks_port_parse_value_error_from_password(
    caplog: pytest.LogCaptureFixture,
) -> None:
    connection_string = "postgresql://user:top-secret/pw@db.example/test"
    with patch.object(
        PostgresDatabase,
        "__init__",
        side_effect=ValueError(
            "Port could not be cast to integer value as 'top-secret'"
        ),
    ):
        with caplog.at_level(logging.ERROR), pytest.raises(ValueError) as exc_info:
            create_connector(connection_string)

    exc = exc_info.value
    assert exc.__cause__ is None
    assert exc.__suppress_context__ is True
    assert "postgresql://user:***@db.example/test" in str(exc)
    assert "top-secret" not in str(exc)
    assert "top-secret" not in caplog.text


def test_parse_connection_strings_accepts_commas_and_newlines() -> None:
    raw = """
        postgresql://localhost/first
        clickhouse://localhost/second,

        snowflake://account?database=third
    """

    assert parse_connection_strings(raw) == [
        "postgresql://localhost/first",
        "clickhouse://localhost/second",
        "snowflake://account?database=third",
    ]


def test_parse_connection_strings_keeps_comma_separated_schemas_inside_uri() -> None:
    raw = (
        "postgresql://user:pass@localhost:5432/pagila?schemas=public,analytics,"
        "clickhouse://localhost/second"
    )

    assert parse_connection_strings(raw) == [
        "postgresql://user:pass@localhost:5432/pagila?schemas=public,analytics",
        "clickhouse://localhost/second",
    ]


def test_get_connectors_loads_multi_schema_postgres_from_env(
    monkeypatch: MonkeyPatch,
) -> None:
    class _FakePool:
        check_connection = staticmethod(lambda conn: None)

        def __init__(self, dsn: str, **kwargs: object) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr("auto_ontology.connectors.postgres.ConnectionPool", _FakePool)
    monkeypatch.setattr(
        PostgresDatabase,
        "execute",
        lambda self, sql, parameters=None, **kw: __import__("pandas").DataFrame(
            [["pagila"]]
        ),
    )
    monkeypatch.setattr("auto_ontology.dal.connections.list_connections", lambda: [])
    monkeypatch.setenv(
        "CONNECTION_STRINGS",
        "postgresql://user:pass@localhost:5432/pagila?schemas=public,analytics",
    )
    invalidate_connectors_cache()
    try:
        connectors = get_connectors()
        assert len(connectors) == 1
        assert isinstance(connectors[0], PostgresDatabase)
        assert connectors[0]._schemas == ["public", "analytics"]
    finally:
        invalidate_connectors_cache()
