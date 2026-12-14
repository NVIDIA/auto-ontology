# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Asking how a computed number is reported before it is graded."""

import pytest
import sqlglot
from langchain_core.messages import AIMessage

from auto_ontology.retrieval.text_to_sql.react import loop, precision
from auto_ontology.retrieval.text_to_sql.react import run_sql as run_sql_module
from auto_ontology.retrieval.text_to_sql.react.context import (
    SubmitOutcome,
    SubmitStatus,
    ToolContext,
)
from auto_ontology.retrieval.text_to_sql.tests.react_fakes import (
    SHOP_CATALOG,
    SHOP_SCRIPT,
    FakeCatalog,
    ScriptedModel,
    SQLiteConnector,
    call,
    show_shop_tables,
)

AVERAGE_SQL = "SELECT AVG(amount) AS avg_amount FROM orders"


def _parse(sql: str) -> sqlglot.exp.Expression:
    return sqlglot.parse_one(sql, read="postgres")


@pytest.mark.parametrize(
    ("sql", "outputs"),
    [
        (AVERAGE_SQL, ["avg_amount"]),
        (
            "SELECT cust_ref, SUM(amount) / COUNT(*) AS per FROM orders GROUP BY 1",
            ["per"],
        ),
        ("SELECT cust_ref, SUM(amount) AS total FROM orders GROUP BY 1", []),
        ("SELECT COUNT(*) FROM orders", []),
    ],
)
def test_fractional_outputs_are_averages_and_ratios(
    sql: str, outputs: list[str]
) -> None:
    assert precision.fractional_outputs(_parse(sql)) == outputs


@pytest.mark.parametrize(
    ("text", "mentions"),
    [
        ("Rounded to 2 decimal places?", True),
        ("Should it be truncated or rounded?", True),
        ("How many significant digits?", True),
        ("Whole units or an integer?", True),
        ("Which customers are around the city?", False),
        ("Is the background status included?", False),
        ("Wholesale orders only?", False),
        ("Digital purchases only?", False),
    ],
)
def test_precision_terms_match_whole_words_only(text: str, mentions: bool) -> None:
    assert precision.mentions_precision(text) is mentions


def test_a_question_that_states_the_precision_is_not_asked_again() -> None:
    ctx = ToolContext(connectors=[], question="Average amount, rounded to 2 decimals?")

    assert precision.submit_refusal(ctx, _parse(AVERAGE_SQL)) is None


def test_an_average_is_sent_back_once() -> None:
    ctx = ToolContext(connectors=[], question="Average order amount?")

    first = precision.submit_refusal(ctx, _parse(AVERAGE_SQL))

    assert first is not None and first.startswith("Not submitted: avg_amount")
    assert precision.submit_refusal(ctx, _parse(AVERAGE_SQL)) is None


@pytest.fixture
def ctx(monkeypatch: pytest.MonkeyPatch) -> ToolContext:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_EMPTY_RESULT_CHECK", "false")
    monkeypatch.setenv("TEXT_TO_SQL_REACT_REQUIREMENTS_CHECK", "false")
    catalog = FakeCatalog(SHOP_CATALOG)
    monkeypatch.setattr(run_sql_module, "catalog_for", lambda *_: catalog)
    return show_shop_tables(ToolContext(connectors=[SQLiteConnector(SHOP_SCRIPT)]))


def test_a_graded_average_waits_for_a_question_about_its_precision(
    ctx: ToolContext,
) -> None:
    graded: list[str] = []
    asked: list[str] = []
    ctx.ask_user = lambda q: asked.append(q) or "Whole units, truncated."
    ctx.submit_sql = lambda s: (
        graded.append(s.sql) or SubmitOutcome(SubmitStatus.PASSED, "Correct.")
    )
    model = ScriptedModel(
        [
            AIMessage(content="", tool_calls=[call("submit", "1", sql=AVERAGE_SQL)]),
            AIMessage(
                content="",
                tool_calls=[call("ask_user", "2", question="Whole units or decimals?")],
            ),
            AIMessage(content="", tool_calls=[call("submit", "3", sql=AVERAGE_SQL)]),
        ]
    )

    result = loop.run_episode(model, ctx, "Average order amount?")

    first = next(t["content"] for t in result.trajectory if t["role"] == "tool")
    assert first.startswith("Not submitted: avg_amount is computed")
    assert asked == ["Whole units or decimals?"]
    assert graded == [AVERAGE_SQL]
    assert result.reason == "submitted"
