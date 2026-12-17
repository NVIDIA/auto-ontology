# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One graded episode per interactive task."""

import pytest
from langchain_core.messages import AIMessage

from auto_ontology.retrieval.interactive import sql_postprocess
from auto_ontology.retrieval.interactive.agent import (
    InteractiveHooks,
    InteractiveTask,
    run_interactive_task,
)
from auto_ontology.retrieval.interactive.knowledge import SessionKnowledge
from auto_ontology.retrieval.text_to_sql.react import loop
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

WRONG_SQL = "SELECT SUM(amount) FROM orders"
RIGHT_SQL = (
    "SELECT SUM(o.amount - o.discount) FROM orders o "
    "JOIN customers c ON c.customer_id = o.cust_ref WHERE c.status = 'ACTIVE'"
)
FOLLOW_UP_SQL = "SELECT COUNT(*) FROM customers WHERE status = 'ACTIVE'"

KB = "- Active Customer\n  Definition: a customer whose status is 'ACTIVE'."


def _reply(*calls: dict) -> AIMessage:
    return AIMessage(content="", tool_calls=list(calls))


@pytest.fixture
def shop(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_EMPTY_RESULT_CHECK", "false")
    monkeypatch.setenv("TEXT_TO_SQL_REACT_REQUIREMENTS_CHECK", "false")
    catalog = FakeCatalog(SHOP_CATALOG)
    monkeypatch.setattr(run_sql_module, "catalog_for", lambda *_: catalog)

    def retrieve(ctx: ToolContext, query: str, kinds: object = None) -> str:
        show_shop_tables(ctx)
        return f"TABLE orders, customers ({query})"

    monkeypatch.setattr(loop, "retrieve", retrieve)
    monkeypatch.setattr(
        loop, "information", lambda _ctx, query, kinds=None: f"TERM {query}"
    )


def test_a_task_runs_both_phases_in_one_episode(shop: None) -> None:
    graded: list[str] = []
    outcomes = [
        SubmitOutcome(SubmitStatus.FAILED, "Wrong."),
        SubmitOutcome(
            SubmitStatus.PHASE1_PASSED, "Correct.", follow_up="How many are active?"
        ),
        SubmitOutcome(SubmitStatus.PASSED, "Correct."),
    ]

    def submit(sql: str) -> SubmitOutcome:
        graded.append(sql)
        return outcomes.pop(0)

    asked: list[str] = []
    hooks = InteractiveHooks(
        ask_user=lambda q: asked.append(q) or "Net of discount.",
        submit_sql=submit,
        cost_status=lambda: "BUDGET: 10 coins left.",
    )
    task = InteractiveTask(
        task_id="t1",
        db_name="shop",
        question="Revenue of active customers?",
        connectors=[SQLiteConnector(SHOP_SCRIPT)],
        knowledge=SessionKnowledge.from_formatted(KB, {}),
    )
    model = ScriptedModel(
        [
            _reply(call("retrieve", "1", query="active customer", purpose="knowledge")),
            _reply(call("retrieve", "2", query="revenue", purpose="information")),
            _reply(call("retrieve", "3", query="orders revenue")),
            _reply(call("submit", "4", sql=WRONG_SQL, response="x")),
            _reply(call("ask_user", "5", question="Gross or net of discount?")),
            _reply(call("submit", "6", sql=RIGHT_SQL, response="x")),
            _reply(call("submit", "7", sql=FOLLOW_UP_SQL, response="x")),
        ]
    )

    result = run_interactive_task(task, hooks, llm=model)

    assert result.reason == "submitted"
    assert graded == [WRONG_SQL, RIGHT_SQL, FOLLOW_UP_SQL]
    assert result.submitted == graded
    assert [o.status for o in result.outcomes if o is not None] == [
        SubmitStatus.FAILED,
        SubmitStatus.PHASE1_PASSED,
        SubmitStatus.PASSED,
    ]
    assert asked == ["Gross or net of discount?"]
    assert result.asks == 1
    assert result.lookups == {"knowledge": 1, "information": 1}
    assert result.lookups_before_first_ask == 2
    knowledge_reply = next(
        t["content"] for t in result.trajectory if t.get("role") == "tool"
    )
    assert "Active Customer" in knowledge_reply


def test_real_columns_come_from_introspection_not_a_paid_query() -> None:
    import pandas as pd

    class Introspected:
        def get_columns(self) -> pd.DataFrame:
            return pd.DataFrame(
                {
                    "table_schema": ["public", "public", "audit"],
                    "column_name": ["Score", "label", "weight"],
                    "data_type": ["double precision", "text", "real"],
                }
            )

        def execute(self, sql: str) -> None:
            raise AssertionError("introspection should not run a query")

    assert sql_postprocess.real_column_names(Introspected()) == {"score"}
