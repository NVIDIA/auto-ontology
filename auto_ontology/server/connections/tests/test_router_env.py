# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from auto_ontology.server.connections.router import is_env_source, list_env_connections


def test_env_connections_are_listed_without_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "CONNECTION_STRINGS",
        "postgresql://user:hunter2@db:5432/sales,\n"
        "snowflake://u@acct?warehouse=WH&%70rivate_key=PEMBODY,\n"
        "sqlite:///tmp/local.db",
    )

    body = list_env_connections()

    assert body == {
        "data": [
            "postgresql://user:***",
            "snowflake://u:***",
            "sqlite://***",
        ],
        "count": 3,
    }
    assert is_env_source() is True


def test_no_env_connections_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CONNECTION_STRINGS", raising=False)

    assert list_env_connections() == {"data": [], "count": 0}
    assert is_env_source() is False


@pytest.mark.parametrize(
    ("raw", "shown"),
    [
        # A full-width ``/``, which the error quotes with the user info.
        ("athena://AKIA:SEC\uff0fRET@us-east-1/c", "***"),
        # An unclosed bracket.
        ("postgresql://u:SEC[RET@h/db", "***"),
    ],
)
def test_a_malformed_env_connection_is_listed_without_its_secret(
    raw: str, shown: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CONNECTION_STRINGS", raw)

    assert list_env_connections() == {"data": [shown], "count": 1}


@pytest.mark.parametrize(
    ("raw", "shown"),
    [
        ("athena://AKIA:a%2Fb@us-east-1/c?workgroup=w", "athena://AKIA:***"),
        ("postgres://u:pw@h/db?email=me@example.com", "postgres://u:***"),
        ("postgres://me@example.com:pw@h/db", "postgres://me@example.com:***"),
        ("bigquery://project?credentials=KEY", "bigquery://***"),
        ("kyuubi://u@h:10000/db", "kyuubi://u:***"),
        ("sqlite:relative.db", "sqlite://***"),
        ("duckdb:///data/x.duckdb", "duckdb://***"),
        ("mssql://u:pw@h/db", "mssql://u:***"),
    ],
)
def test_a_valid_env_connection_keeps_its_scheme_and_user(
    raw: str, shown: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CONNECTION_STRINGS", raw)

    assert list_env_connections()["data"] == [shown]
