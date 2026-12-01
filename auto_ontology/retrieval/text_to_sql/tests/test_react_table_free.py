# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
from langchain_core.messages import AIMessage

from auto_ontology.retrieval.text_to_sql.react import loop
from auto_ontology.retrieval.text_to_sql.react import run_sql as run_sql_module
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
from auto_ontology.retrieval.text_to_sql.tests.react_fakes import (
    FakeCatalog,
    ScriptedModel,
    SQLiteConnector,
    SHOP_CATALOG,
    SHOP_SCRIPT,
    call,
    show_shop_tables,
)

CATALOG = SHOP_CATALOG

TABLE_FREE = "SELECT NULL"
TABLE_FREE_TYPED = "SELECT NULL::INTEGER"
TABLE_FREE_EXPR = "SELECT 1 + 1"
SOURCE_BACKED = "SELECT COUNT(*) FROM customers"


@pytest.fixture(autouse=True)
def enable_table_free_check(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_TABLE_FREE_CHECK", "true")


@pytest.fixture
def ctx(monkeypatch: pytest.MonkeyPatch) -> ToolContext:
    catalog = FakeCatalog(CATALOG)
    monkeypatch.setattr(run_sql_module, "catalog_for", lambda *_: catalog)
    context = ToolContext(connectors=[SQLiteConnector(SHOP_SCRIPT)])
    show_shop_tables(context)
    return context


def _executed(ctx: ToolContext) -> list[str]:
    return ctx.connectors[0].executed


def test_table_free_sql_after_exploration_is_held_back_once(ctx: ToolContext) -> None:
    """SELECT NULL after a run_sql is rejected once, then accepted."""
    assert ctx.sql_runs == 0
    # Simulate one exploratory run_sql call
    observation = loop._dispatch(
        ctx, "run_sql", {"sql": "SELECT * FROM customers LIMIT 1"}, ["run_sql"]
    )[0]
    assert ctx.sql_runs == 1

    # First submit of table-free SQL: rejected
    observation, submission = loop.submit(ctx, TABLE_FREE)
    assert submission is None
    assert "reads no table" in observation
    assert "submit this version again" in observation

    # Second submit of the same SQL: accepted
    observation, submission = loop.submit(ctx, TABLE_FREE)
    assert observation == "Accepted."
    assert submission is not None


def test_typed_table_free_sql_is_rejected(ctx: ToolContext) -> None:
    """SELECT NULL::INTEGER is also table-free."""
    ctx.sql_runs = 1
    observation, submission = loop.submit(ctx, TABLE_FREE_TYPED)
    assert submission is None
    assert "reads no table" in observation


def test_table_free_expression_is_rejected(ctx: ToolContext) -> None:
    """SELECT 1 + 1 (no FROM) after exploration is rejected."""
    ctx.sql_runs = 1
    observation, submission = loop.submit(ctx, TABLE_FREE_EXPR)
    assert submission is None
    assert "reads no table" in observation


def test_source_backed_sql_is_accepted(ctx: ToolContext) -> None:
    """A query with a FROM clause is never rejected by the table-free check."""
    ctx.sql_runs = 1
    observation, submission = loop.submit(ctx, SOURCE_BACKED)
    assert observation == "Accepted."
    assert submission is not None
    assert submission.sql == SOURCE_BACKED


def test_table_free_without_prior_exploration_is_accepted(ctx: ToolContext) -> None:
    """SELECT NULL when no run_sql was made is accepted — nothing was explored."""
    assert ctx.sql_runs == 0
    observation, submission = loop.submit(ctx, TABLE_FREE)
    assert observation == "Accepted."
    assert submission is not None
    assert not ctx.table_free_checked


def test_disabling_table_free_check_accepts(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When the flag is off, table-free SQL is accepted without checking."""
    monkeypatch.setenv("TEXT_TO_SQL_REACT_TABLE_FREE_CHECK", "false")
    ctx.sql_runs = 1
    observation, submission = loop.submit(ctx, TABLE_FREE)
    assert observation == "Accepted."
    assert submission is not None
    assert not ctx.table_free_checked


def test_last_answer_attempt_accepts_table_free(ctx: ToolContext) -> None:
    """On the last answer attempt the check is skipped."""
    ctx.sql_runs = 1
    ctx.last_answer_attempt = True
    observation, submission = loop.submit(ctx, TABLE_FREE)
    assert observation == "Accepted."
    assert submission is not None
    assert not ctx.table_free_checked


def test_each_new_table_free_query_is_checked(ctx: ToolContext) -> None:
    """Different table-free SQL texts are each checked once."""
    ctx.sql_runs = 1
    first = loop.submit(ctx, TABLE_FREE)
    assert first[1] is None
    assert "reads no table" in first[0]

    second = loop.submit(ctx, TABLE_FREE_EXPR)
    assert second[1] is None
    assert "reads no table" in second[0]

    # Both accepted on resubmission
    assert loop.submit(ctx, TABLE_FREE)[0] == "Accepted."
    assert loop.submit(ctx, TABLE_FREE_EXPR)[0] == "Accepted."


def test_table_free_rejection_does_not_run_the_query(ctx: ToolContext) -> None:
    """The rejected query is not executed against the database."""
    ctx.sql_runs = 1
    executed_before = len(_executed(ctx))
    loop.submit(ctx, TABLE_FREE)
    assert len(_executed(ctx)) == executed_before


def test_full_episode_holds_back_table_free_then_accepts(ctx: ToolContext) -> None:
    """In a full episode the model explores, submits SELECT NULL, fixes, submits."""
    model = ScriptedModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    call("run_sql", "1", sql="SELECT * FROM customers LIMIT 1")
                ],
            ),
            AIMessage(content="", tool_calls=[call("submit", "2", sql=TABLE_FREE)]),
            AIMessage(content="", tool_calls=[call("submit", "3", sql=SOURCE_BACKED)]),
        ]
    )

    result = loop.run_episode(model, ctx, "How many customers are there?")

    assert result.reason == "submitted"
    assert result.submission is not None
    assert result.submission.sql == SOURCE_BACKED
    tool_msgs = [t["content"] for t in result.trajectory if t["role"] == "tool"]
    assert any("reads no table" in m for m in tool_msgs)
