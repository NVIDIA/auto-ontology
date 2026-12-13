# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import logging
from unittest.mock import patch

import pytest

from auto_ontology.connectors.registry import (
    PostgresDatabase,
    create_connector,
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
    # located reliably, so none of it is shown.
    assert redact_connection_string(connection_string) == "postgresql://<unparseable>"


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
