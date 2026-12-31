# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import logging
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from pytest import MonkeyPatch

from auto_ontology.connectors import registry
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


def _saved_postgres(database: str, **changes: object) -> dict[str, object]:
    return {
        "type": "postgres",
        "host": "db",
        "user": "u",
        "password": "pw",
        "database": database,
        **changes,
    }


def _loaded_database_names(monkeypatch: MonkeyPatch, saved: list[object]) -> list[str]:
    """Load *saved* with no real connector opened; the environment holds ``env``."""
    monkeypatch.setattr("auto_ontology.dal.connections.list_connections", lambda: saved)
    monkeypatch.setattr(
        registry,
        "create_connector",
        lambda connection_string, **_: SimpleNamespace(
            database_name=connection_string.rpartition("/")[2], close=lambda: None
        ),
    )
    monkeypatch.setenv("CONNECTION_STRINGS", "postgresql://u:pw@db:5432/env")
    invalidate_connectors_cache()
    try:
        return [connector.database_name for connector in get_connectors()]
    finally:
        invalidate_connectors_cache()


@pytest.mark.parametrize(
    "malformed",
    [["SECRET"], "SECRET", None, 7],
    ids=["list", "string", "null", "number"],
)
def test_a_saved_connection_that_is_not_an_object_leaves_the_store_unused(
    malformed: object, monkeypatch: MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The environment is used instead, as when the store cannot be read."""
    saved = [_saved_postgres("first"), malformed, _saved_postgres("last")]

    with caplog.at_level(logging.ERROR):
        assert _loaded_database_names(monkeypatch, saved) == ["env"]

    # ``caplog.text`` includes the traceback.
    assert "Failed to load connection strings from the catalog" in caplog.text
    assert f"stored as {type(malformed).__name__}, not as an object" in caplog.text
    assert "SECRET" not in caplog.text
