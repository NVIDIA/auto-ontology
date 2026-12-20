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


def test_get_connectors_skips_a_connection_that_fails_to_load(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """One bad verify_ssl must not block the other configured connections."""
    from auto_ontology.connectors import registry

    monkeypatch.setattr("auto_ontology.dal.connections.list_connections", lambda: [])
    monkeypatch.setenv(
        "CONNECTION_STRINGS",
        "clickhouse://ch.example.com:8443/bad?verify_ssl=ture,"
        "clickhouse://ch2.example.com:8443/good?verify_ssl=true",
    )
    monkeypatch.setattr(registry, "_connectors", None)
    try:
        with caplog.at_level(logging.WARNING):
            connectors = registry.get_connectors()
        cached = registry._connectors
    finally:
        monkeypatch.setattr(registry, "_connectors", None)

    assert [connector.database_name for connector in connectors] == ["good"]
    assert cached is not None
    assert [connector.database_name for connector in cached] == ["good"]
    assert "Skipping misconfigured connection" in caplog.text
    assert "verify_ssl" in caplog.text


def test_get_connectors_retries_when_every_connection_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An all-bad load is not cached, so fixing the config heals on retry."""
    from auto_ontology.connectors import registry

    monkeypatch.setattr("auto_ontology.dal.connections.list_connections", lambda: [])
    monkeypatch.setenv(
        "CONNECTION_STRINGS",
        "clickhouse://ch.example.com:8443/bad?verify_ssl=ture",
    )
    monkeypatch.setattr(registry, "_connectors", None)
    assert registry.get_connectors() == []
    assert registry._connectors is None


def test_get_connectors_does_not_cache_a_transient_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A non-config failure still raises uncached, so the next call retries."""
    from auto_ontology.connectors import registry

    monkeypatch.setattr("auto_ontology.dal.connections.list_connections", lambda: [])
    monkeypatch.setenv(
        "CONNECTION_STRINGS", "clickhouse://ch.example.com:8443/good?verify_ssl=true"
    )
    monkeypatch.setattr(registry, "_connectors", None)
    with patch.object(
        registry.ClickHouseDatabase,
        "__init__",
        side_effect=OSError("connection refused"),
    ):
        with pytest.raises(OSError, match="connection refused"):
            registry.get_connectors()
    assert registry._connectors is None
