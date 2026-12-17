# SPDX-FileCopyrightText: Copyright (c) 2026, dante01yoon.
# SPDX-License-Identifier: Apache-2.0

import logging
from collections.abc import Callable
from typing import Any

import pytest

from auto_ontology.connectors import (
    clickhouse,
    databricks,
    heavydb,
    kyuubi,
    mysql,
    snowflake,
    trino,
)
from auto_ontology.connectors.registry import create_connector

_SECRET = "test-secret"

_PARSERS: list[Callable[[str], Any]] = [
    clickhouse._parse_connection_string,
    databricks._parse_connection_string,
    heavydb._parse_connection_string,
    kyuubi._parse_connection_string,
    mysql._parse_connection_string,
    snowflake._parse_connection_string,
    trino._parse_connection_string,
]


@pytest.mark.parametrize(
    "parse", _PARSERS, ids=[p.__module__.rsplit(".", 1)[-1] for p in _PARSERS]
)
def test_a_url_of_another_type_is_not_echoed(parse: Callable[[str], Any]) -> None:
    with pytest.raises(ValueError) as excinfo:
        parse(f"other://user:{_SECRET}@db.example/test")

    assert _SECRET not in str(excinfo.value)


@pytest.mark.parametrize(
    "connection_string",
    [
        f"clickhouse://user:{_SECRET}@:8123/db",
        f"kyuubi://user:{_SECRET}@:10000/db",
        f"snowflake://user:{_SECRET}@/db",
        f"trino://user:{_SECRET}@:8080/hive",
    ],
)
def test_a_url_without_a_host_is_not_logged_or_raised(
    connection_string: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.ERROR), pytest.raises(ValueError) as excinfo:
        create_connector(connection_string)

    assert _SECRET not in str(excinfo.value)
    assert _SECRET not in caplog.text
