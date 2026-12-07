# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import logging
import re
from unittest.mock import patch

import pytest

from auto_ontology.connectors.connection_string_factory import build_connection_string
from auto_ontology.connectors.registry import (
    PostgresDatabase,
    _redact,
    create_connector,
    parse_connection_strings,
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
    ],
)
def test_redact_masks_the_password_segment(
    connection_string: str, expected: str
) -> None:
    assert _redact(connection_string) == expected


@pytest.mark.parametrize(
    "connection, secrets",
    [
        (
            {
                "type": "snowflake",
                "account": "acct",
                "warehouse": "WH",
                "user": "svc",
                "database": "DB",
                "private_key": "test-private-key",
                "private_key_passphrase": "test-passphrase",
            },
            ["private_key", "private_key_passphrase"],
        ),
        (
            {
                "type": "kyuubi",
                "host": "kyuubi.example",
                "user": "u",
                "password": "test-secret",
                "database": "db",
                "truststore": "/etc/truststore.jks",
                "truststore_password": "test-truststore-password",
            },
            ["truststore_password"],
        ),
    ],
)
def test_redact_masks_secrets_in_the_query_string(
    connection: dict[str, str], secrets: list[str]
) -> None:
    connection_string = build_connection_string(connection)
    redacted = _redact(connection_string)

    for name in secrets:
        value = re.search(rf"[?&]{name}=([^&]+)", connection_string).group(1)
        assert f"{name}=***" in redacted
        assert value not in redacted


def test_redact_masks_a_libpq_password_in_the_query_string() -> None:
    connection_string = (
        "postgresql://user@db.example/test?password=test-secret"
        "&sslpassword=test-ssl-secret&sslmode=require"
    )

    assert _redact(connection_string) == (
        "postgresql://user@db.example/test?password=***&sslpassword=***&sslmode=require"
    )


@pytest.mark.parametrize(
    "connection_string",
    [
        "postgresql://user:demo&password=tail@db.example/test",
        "postgresql://user:demo&password=tail@db.example/test?sslmode=require",
        "postgresql://user:demo\t&password=tail@db.example/test",
    ],
)
def test_redact_masks_a_password_that_looks_like_a_query_param(
    connection_string: str,
) -> None:
    # A hand-written URL may carry "&" and "=" unencoded in the password. The
    # query masking must not reach into the userinfo and cut the "@" away.
    redacted = _redact(connection_string)

    assert redacted.startswith("postgresql://user:***@db.example/test")
    assert "demo" not in redacted
    assert "tail" not in redacted


@pytest.mark.parametrize(
    "connection_string",
    [
        "postgresql://user&password=tail@db.example/test",
        "postgresql://user&password=tail:demo@db.example/test",
    ],
)
def test_redact_masks_a_query_like_secret_outside_the_password_slot(
    connection_string: str,
) -> None:
    redacted = _redact(connection_string)

    assert "tail" not in redacted
    assert "demo" not in redacted


@pytest.mark.parametrize(
    "connection_string",
    [
        "postgresql://user:demo&password=ta]il@db.example/test",
        "postgresql://user:demo@[bad/db",
    ],
)
def test_redact_does_not_raise_on_a_url_urlparse_rejects(
    connection_string: str,
) -> None:
    # It runs inside the handler that logs the real connector error, so an
    # exception here would replace that error. Nothing past the scheme can be
    # located reliably, so none of it is logged.
    assert _redact(connection_string) == "postgresql://<unparseable>"


def test_redact_masks_credentials_after_whitespace_the_parser_drops() -> None:
    # urlparse, and so the BigQuery connector, drops tabs and newlines, so
    # "&\tcredentials=" still carries the key.
    redacted = _redact("bigquery://project?location=US&\tcredentials=test-secret")

    assert "test-secret" not in redacted


def test_unparseable_connection_string_is_not_logged_with_the_parser_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # urlparse rejects this netloc and quotes it, password included, in the
    # ValueError it raises.
    connection_string = "postgresql://user:test-secret@host\uff0fbad/db"
    with (
        caplog.at_level(logging.ERROR),
        pytest.raises(ValueError),
    ):
        create_connector(connection_string)

    assert "postgresql://<unparseable>" in caplog.text
    assert "test-secret" not in caplog.text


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
