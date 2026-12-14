# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import time

import pytest
import sqlglot
from langchain_core.messages import AIMessage

from auto_ontology.retrieval.text_to_sql.react import empty_result, loop, replayable
from auto_ontology.retrieval.text_to_sql.react import run_sql as run_sql_module
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
from auto_ontology.retrieval.text_to_sql.tests.react_fakes import (
    FakeCatalog,
    ScriptedModel,
    SQLiteConnector,
    call,
)

SCRIPT = """
CREATE TABLE sites (site_id INTEGER, code TEXT);
CREATE TABLE sales_orders (order_id INTEGER, site_id INTEGER, status TEXT, amount REAL);
INSERT INTO sites VALUES (1, 'S0001'), (2, 'S0002');
INSERT INTO sales_orders VALUES
  (10, 1, 'OPEN', 20), (11, 1, 'SHIPPED', 50), (12, 2, 'OPEN', 100);
"""
CATALOG = {
    "sites": ["site_id", "code"],
    "sales_orders": ["order_id", "site_id", "status", "amount"],
}
PROBE = "SELECT amount FROM sales_orders WHERE status = 'BACKORDERED'"
SOURCE_SQL = (
    "WITH matching AS (SELECT amount FROM sales_orders WHERE status = 'BACKORDERED') "
    "SELECT SUM(amount) AS total_amount FROM matching"
)


@pytest.fixture(autouse=True)
def enable_empty_result_check(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_EMPTY_RESULT_CHECK", "true")


@pytest.fixture
def ctx(monkeypatch: pytest.MonkeyPatch) -> ToolContext:
    catalog = FakeCatalog(CATALOG)
    monkeypatch.setattr(run_sql_module, "catalog_for", lambda *_: catalog)
    monkeypatch.setattr(empty_result, "catalog_for", lambda *_: catalog)
    context = ToolContext(connectors=[SQLiteConnector(SCRIPT)])
    context.connectors[0].supports_statement_timeout = True
    for name in CATALOG:
        context.show_table(None, name)
    return context


def _probe(ctx: ToolContext, sql: str = PROBE) -> str:
    return run_sql_module.run_sql(ctx, sql)


def test_unknown_scope_api_does_not_hide_a_valid_empty_result(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(replayable, "build_scope", lambda _: object())

    assert _probe(ctx).startswith("0 rows.")
    assert not ctx.saw_empty_source_probe


@pytest.mark.parametrize(
    "snapshot",
    [
        "SELECT CAST(NULL AS INTEGER) AS total_amount",
        "WITH value AS (SELECT NULL AS total_amount) SELECT total_amount FROM value",
        "WITH unused AS (SELECT amount FROM sales_orders) SELECT NULL AS total_amount",
        "SELECT NULL AS total_amount FROM sites LIMIT 1",
    ],
)
def test_an_empty_source_probe_keeps_the_final_aggregate_replayable(
    ctx: ToolContext, snapshot: str
) -> None:
    model = ScriptedModel(
        [
            AIMessage(content="", tool_calls=[call("run_sql", "1", sql=PROBE)]),
            AIMessage(content="", tool_calls=[call("submit", "2", sql=snapshot)]),
            AIMessage(content="", tool_calls=[call("submit", "3", sql=SOURCE_SQL)]),
            AIMessage(content="", tool_calls=[call("submit", "4", sql=SOURCE_SQL)]),
        ]
    )

    result = loop.run_episode(model, ctx, "What is the total amount of backorders?")

    observations = [t["content"] for t in result.trajectory if t["role"] == "tool"]
    assert observations[0].startswith("0 rows.")
    assert observations[1].startswith("Not accepted yet. An earlier query read")
    assert observations[2].startswith("Not accepted yet. The query's aggregates")
    assert observations[3] == "Accepted."
    assert result.submission is not None
    assert result.submission.sql == SOURCE_SQL
    assert not result.submission.snapshot
    assert json.loads(result.submission.db_response.result[0]) == [
        {"total_amount": None}
    ]

    updated_snapshot = SQLiteConnector(
        SCRIPT + "INSERT INTO sales_orders VALUES (13, 1, 'BACKORDERED', 0);"
    )
    replay = updated_snapshot.execute(result.submission.sql)
    assert replay["total_amount"].tolist() == [0]


@pytest.mark.parametrize(
    "snapshot",
    ["SELECT 0 AS backorders", "SELECT NULL AS total_amount WHERE 1 = 0"],
)
def test_a_zero_or_an_empty_constant_is_sent_back_too(
    ctx: ToolContext, snapshot: str
) -> None:
    _probe(ctx)

    observation, result = loop.submit(ctx, snapshot)

    assert observation.startswith("Not accepted yet. An earlier query read")
    assert result is None


def test_a_snapshot_sent_back_keeps_its_result_for_the_repeat(
    ctx: ToolContext,
) -> None:
    _probe(ctx)
    snapshot = "SELECT 0 AS backorders"
    assert loop.submit(ctx, snapshot)[1] is None
    ctx.can_run_queries = lambda: False

    observation, result = loop.submit(ctx, snapshot)

    assert observation == replayable.ACCEPTED_AS_OBSERVATION
    assert result is not None
    assert result.snapshot
    assert json.loads(result.db_response.result[0]) == [{"backorders": 0}]


def test_a_probe_that_counts_zero_rows_found_nothing(ctx: ToolContext) -> None:
    count = "SELECT COUNT(*) AS n FROM sales_orders WHERE status = 'BACKORDERED'"
    assert _probe(ctx, count).startswith("1 row")

    observation, _ = loop.submit(ctx, "SELECT 0 AS backorders")

    assert observation.startswith("Not accepted yet. An earlier query read")


def test_the_same_constant_again_is_accepted_as_an_observation(
    ctx: ToolContext,
) -> None:
    _probe(ctx)
    snapshot = "SELECT CAST(NULL AS INTEGER) AS total_amount"
    loop.submit(ctx, snapshot)

    observation, result = loop.submit(ctx, snapshot)

    assert observation == replayable.ACCEPTED_AS_OBSERVATION
    assert result is not None
    assert result.snapshot


def test_the_last_answer_attempt_is_accepted_as_an_observation(
    ctx: ToolContext,
) -> None:
    _probe(ctx)
    ctx.last_answer_attempt = True

    observation, result = loop.submit(ctx, "SELECT NULL AS total_amount")

    assert observation == replayable.ACCEPTED_AS_OBSERVATION
    assert result is not None
    assert result.snapshot


def test_a_constant_that_states_something_is_accepted_after_an_empty_probe(
    ctx: ToolContext,
) -> None:
    _probe(ctx)

    observation, result = loop.submit(ctx, "SELECT 2 + 2 AS answer")

    assert observation == "Accepted."
    assert result is not None
    assert not result.snapshot
    assert json.loads(result.db_response.result[0]) == [{"answer": 4}]


def test_a_null_read_from_another_table_is_not_a_snapshot(ctx: ToolContext) -> None:
    _probe(ctx)
    sql = "SELECT MAX(code) AS code FROM sites WHERE site_id > 5"

    held_back, _ = loop.submit(ctx, sql)
    observation, result = loop.submit(ctx, sql)

    assert held_back.startswith("Not accepted yet. The query's aggregates")
    assert observation == "Accepted."
    assert result is not None
    assert not result.snapshot


def test_a_constant_filtered_by_the_data_gets_the_empty_result_check(
    ctx: ToolContext,
) -> None:
    _probe(ctx)

    observation, result = loop.submit(
        ctx, "SELECT 1 AS found FROM sales_orders WHERE status = 'BACKORDERED'"
    )

    assert observation.startswith("Not accepted yet. The query returned 0 rows.")
    assert result is None


def test_a_standalone_calculation_can_submit_without_a_table(ctx: ToolContext) -> None:
    observation, result = loop.submit(ctx, "SELECT NULL AS answer")

    assert observation == "Accepted."
    assert result is not None
    assert not result.snapshot


def test_an_empty_table_free_probe_allows_a_constant(ctx: ToolContext) -> None:
    assert _probe(ctx, "SELECT 2 + 2 WHERE 1 = 0").startswith("0 rows.")

    observation, result = loop.submit(ctx, "SELECT NULL AS answer")

    assert observation == "Accepted."
    assert result is not None


def test_disabling_empty_result_check_keeps_the_existing_submit_behavior(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_EMPTY_RESULT_CHECK", "false")
    assert _probe(ctx).startswith("0 rows.")

    observation, result = loop.submit(ctx, "SELECT NULL AS total_amount")

    assert observation == "Accepted."
    assert result is not None
    assert not result.snapshot


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT amount FROM sales_orders",
        "SELECT COUNT(*) FROM sales_orders",
        "SELECT * FROM sales_orders",
        "SELECT s.* FROM sales_orders AS s",
        "SELECT 1 FROM sales_orders WHERE status = 'X'",
        "SELECT NULL FROM sales_orders AS o JOIN sites AS s ON o.site_id = s.site_id",
        "WITH m AS (SELECT amount FROM sales_orders) SELECT SUM(amount) FROM m",
        "WITH m AS (SELECT * FROM sales_orders) SELECT amount FROM m",
        "WITH m AS (SELECT NULL AS x FROM sites) SELECT COUNT(*) FROM m",
        "SELECT (SELECT MAX(amount) FROM sales_orders) AS top",
        "SELECT 1 AS x WHERE EXISTS (SELECT 1 FROM sales_orders WHERE amount > 0)",
        "SELECT 1 AS x WHERE EXISTS (SELECT 1 FROM sales_orders)",
        "SELECT EXISTS (SELECT 1 FROM sales_orders) AS any_orders",
        "SELECT (SELECT 1 FROM sales_orders LIMIT 1) AS x",
        "SELECT 1 AS x WHERE EXISTS (SELECT NULL FROM sales_orders)",
        "SELECT 1 AS x WHERE 1 IN (SELECT NULL FROM sales_orders)",
        "SELECT 1 > ALL (SELECT NULL FROM sales_orders) AS x",
        "SELECT 1 = ANY (SELECT NULL FROM sales_orders) AS x",
        "SELECT 1 = SOME (SELECT NULL FROM sales_orders) AS x",
        "SELECT 1 AS x UNION ALL SELECT amount FROM sales_orders",
        "SELECT NULL AS x FROM sales_orders JOIN sites USING (site_id) LIMIT 1",
        "WITH v(a, b) AS (SELECT amount AS b, NULL AS a FROM sales_orders) "
        "SELECT a FROM v",
    ],
)
def test_a_result_that_reads_a_table(sql: str) -> None:
    assert replayable.reads_data(sqlglot.parse_one(sql, read="sqlite")) is True


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT NULL",
        "SELECT 2 + 2 AS answer",
        "SELECT NULL AS x WHERE 1 = 0",
        "SELECT NULL FROM sites LIMIT 1",
        "WITH v AS (SELECT NULL AS t) SELECT t FROM v",
        "WITH v AS (SELECT NULL AS t) SELECT SUM(t) FROM v",
        "WITH unused AS (SELECT amount FROM sales_orders) SELECT NULL AS t",
        "SELECT 1 AS x UNION ALL SELECT 2",
        "SELECT (SELECT NULL) AS total",
        "SELECT (SELECT NULL FROM sales_orders LIMIT 1) AS total",
        "SELECT (SELECT CAST(NULL AS INTEGER) FROM sales_orders) AS total",
        "WITH v(total, x) AS (SELECT NULL, amount FROM sales_orders) "
        "SELECT total FROM v",
    ],
)
def test_a_result_that_reads_no_table(sql: str) -> None:
    assert replayable.reads_data(sqlglot.parse_one(sql, read="sqlite")) is False


def test_ctes_that_read_one_another_twice_are_followed_once_each() -> None:
    ctes = ["c0 AS (SELECT NULL AS x)"] + [
        f"c{i} AS (SELECT COALESCE(a.x, b.x) AS x "
        f"FROM c{i - 1} AS a CROSS JOIN c{i - 1} AS b)"
        for i in range(1, 30)
    ]
    sql = f"WITH {', '.join(ctes)} SELECT x FROM c29"
    started = time.monotonic()

    assert replayable.reads_data(sqlglot.parse_one(sql)) is False
    assert time.monotonic() - started < 5


def test_a_repeat_accepted_without_running_it_keeps_the_snapshot_mark(
    ctx: ToolContext,
) -> None:
    _probe(ctx)
    snapshot = "SELECT CAST(NULL AS INTEGER) AS total_amount"
    loop.submit(ctx, snapshot)
    ctx.can_run_queries = lambda: False

    observation, result = loop.submit(ctx, snapshot)

    assert observation == replayable.ACCEPTED_AS_OBSERVATION
    assert result is not None
    assert result.snapshot


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        ([], True),
        ([[None]], True),
        ([[0, 0.0, False, "", float("nan")]], True),
        ([[4]], False),
        ([["none"]], False),
        ([[None], [None]], False),
        (None, False),
    ],
)
def test_found_nothing(rows: list[list[object]] | None, expected: bool) -> None:
    assert replayable.found_nothing(rows) is expected
