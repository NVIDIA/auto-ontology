# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from unittest.mock import MagicMock

import pandas as pd
import pytest

from auto_ontology.retrieval.text_to_sql.db_probe import executor as executor_module
from auto_ontology.retrieval.text_to_sql.db_probe.executor import ProbeExecutor


def test_tsql_probe_rewrites_explicit_limit_to_top() -> None:
    connector = MagicMock(dialect="tsql", database_name="db")
    connector.execute.return_value = pd.DataFrame()

    result = ProbeExecutor(connector, max_rows=7).run(
        "SELECT DISTINCT [id] FROM [dbo].[orders] LIMIT 3"
    )

    assert result["ok"] is True
    sql = connector.execute.call_args.args[0]
    assert sql.startswith("SELECT DISTINCT TOP 3 ")
    assert "LIMIT" not in sql


def test_tsql_probe_adds_top_when_limit_is_missing() -> None:
    connector = MagicMock(dialect="tsql", database_name="db")
    connector.execute.return_value = pd.DataFrame()

    ProbeExecutor(connector, max_rows=7).run("SELECT [id] FROM [dbo].[orders]")

    sql = connector.execute.call_args.args[0]
    assert sql.startswith("SELECT TOP 7 ")
    assert "LIMIT" not in sql


def test_tsql_probe_clamps_existing_top_to_max_rows() -> None:
    connector = MagicMock(dialect="tsql", database_name="db")
    connector.execute.return_value = pd.DataFrame()

    result = ProbeExecutor(connector, max_rows=7).run(
        "SELECT TOP 1000000 [id] FROM [dbo].[orders]"
    )

    assert result["ok"] is True
    assert connector.execute.call_args.args[0].startswith("SELECT TOP 7 ")


def test_tsql_probe_clamps_fetch_next_to_max_rows() -> None:
    connector = MagicMock(dialect="tsql", database_name="db")
    connector.execute.return_value = pd.DataFrame()

    result = ProbeExecutor(connector, max_rows=7).run(
        "SELECT [id] FROM [dbo].[orders] ORDER BY [id] "
        "OFFSET 0 ROWS FETCH NEXT 100000 ROWS ONLY"
    )

    assert result["ok"] is True
    assert "FETCH NEXT 7 ROWS ONLY" in connector.execute.call_args.args[0]


def test_probe_that_cannot_be_capped_consumes_a_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector = MagicMock(dialect="tsql", database_name="db")
    executor = ProbeExecutor(connector, max_calls=1)
    monkeypatch.setattr(
        executor_module,
        "_ensure_limit",
        MagicMock(side_effect=ValueError("cannot cap this query")),
    )

    result = executor.run("SELECT [id] FROM [dbo].[orders]")

    assert result["ok"] is False
    assert "cannot cap this query" in result["error"]
    assert executor.calls == 1
    assert executor.budget_left == 0
    connector.execute.assert_not_called()


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT TOP 20 PERCENT [id] FROM [dbo].[orders]",
        "SELECT TOP 20 WITH TIES [id] FROM [dbo].[orders] ORDER BY [id]",
    ],
    ids=["percent", "with-ties"],
)
def test_tsql_probe_replaces_non_hard_row_caps(sql: str) -> None:
    connector = MagicMock(dialect="tsql", database_name="db")
    connector.execute.return_value = pd.DataFrame()

    result = ProbeExecutor(connector, max_rows=7).run(sql)

    assert result["ok"] is True
    bounded_sql = connector.execute.call_args.args[0]
    assert bounded_sql.startswith("SELECT TOP 7 ")
    assert "PERCENT" not in bounded_sql
    assert "WITH TIES" not in bounded_sql


def test_tsql_probe_rejects_sqlglot_parse_failure_instead_of_running_uncapped() -> None:
    connector = MagicMock(dialect="tsql", database_name="db")

    result = ProbeExecutor(connector, max_rows=7).run(
        "SELECT [id] FROM [dbo].[orders] OPTION (USE HINT ('DISABLE_PARAMETER_SNIFFING'))"
    )

    assert result["ok"] is False
    assert "could not apply SQL Server row cap" in result["error"]
    connector.execute.assert_not_called()


@pytest.mark.parametrize(
    "rendered",
    [
        "SELECT x AS [top] FROM t",
        "SELECT 'fetch' AS x FROM t",
        "SELECT * FROM (SELECT TOP 1 x FROM t) a",
        "SELECT x FROM t UNION ALL SELECT TOP 1 x FROM u",
        "SELECT TOP 100 PERCENT x FROM t",
        "SELECT TOP 1 WITH TIES x FROM t ORDER BY x",
        "SELECT TOP 8 x FROM t",
    ],
)
@pytest.mark.parametrize("query", ["SELECT x FROM t", "SELECT TOP 3 x FROM t"])
def test_uncapped_render_never_reaches_the_connector(
    monkeypatch: pytest.MonkeyPatch, rendered: str, query: str
) -> None:
    connector = MagicMock(dialect="tsql", database_name="db")
    monkeypatch.setattr(
        executor_module.exp.Select, "sql", lambda *args, **kwargs: rendered
    )
    result = ProbeExecutor(connector, max_rows=7).run(query)
    assert result["ok"] is False
    connector.execute.assert_not_called()
