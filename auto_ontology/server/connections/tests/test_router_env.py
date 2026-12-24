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
