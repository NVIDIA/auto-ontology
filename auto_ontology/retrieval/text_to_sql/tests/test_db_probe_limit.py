# SPDX-FileCopyrightText: Copyright (c) 2026 Jeremy Daly
# SPDX-License-Identifier: Apache-2.0

"""The probe executor's row cap, written in the connector's dialect."""

from types import SimpleNamespace

import pandas as pd
import pytest

from auto_ontology.retrieval.text_to_sql.db_probe import ProbeExecutor
from auto_ontology.retrieval.text_to_sql.db_probe.executor import _ensure_limit


@pytest.mark.parametrize("dialect", [None, "postgres", "mysql", "duckdb"])
def test_limit_dialects_get_limit_appended(dialect: str | None) -> None:
    assert _ensure_limit("SELECT a FROM t;", 6, dialect) == "SELECT a FROM t LIMIT 6"


def test_an_existing_limit_is_kept() -> None:
    assert _ensure_limit("SELECT a FROM t LIMIT 2", 6, "postgres").endswith("LIMIT 2")


def test_oracle_gets_fetch_first() -> None:
    assert _ensure_limit("SELECT a FROM t", 6, "oracle") == (
        "SELECT a FROM t FETCH FIRST 6 ROWS ONLY"
    )


@pytest.mark.parametrize(
    ("dialect", "sql"),
    [
        ("oracle", "SELECT a FROM t FETCH FIRST 3 ROWS ONLY"),
        ("oracle", "SELECT a FROM t OFFSET 1 ROWS FETCH NEXT 3 ROWS ONLY"),
        ("tsql", "SELECT TOP 3 a FROM t"),
    ],
)
def test_an_existing_cap_in_the_dialect_is_kept(dialect: str, sql: str) -> None:
    # A second cap appended after FETCH FIRST is a syntax error on Oracle.
    assert _ensure_limit(sql, 6, dialect) == sql


def test_an_oracle_probe_reaches_the_connector_with_one_cap() -> None:
    seen: list[str] = []

    def execute(sql: str, *args: object, **kwargs: object) -> pd.DataFrame:
        seen.append(sql)
        return pd.DataFrame({"a": [1]})

    connector = SimpleNamespace(
        dialect="oracle", execute=execute, supports_statement_timeout=True
    )
    entry = ProbeExecutor(connector, max_rows=6).run(
        "SELECT a FROM t FETCH FIRST 6 ROWS ONLY"
    )

    assert entry["ok"], entry
    assert seen == ["SELECT a FROM t FETCH FIRST 6 ROWS ONLY"]
