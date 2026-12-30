# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import itertools
import json
from collections.abc import Callable
from datetime import date

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from auto_ontology.retrieval.conversation.cutoff import RecordedCutoff
from auto_ontology.retrieval.evidence import Reference
from auto_ontology.retrieval.text_to_sql.prompts import format_dialect_rules
from auto_ontology.retrieval.text_to_sql.react import config, loop, prompts
from auto_ontology.retrieval.text_to_sql.react import run_sql as run_sql_module
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
from auto_ontology.retrieval.text_to_sql.react.conversation import TURNS
from auto_ontology.retrieval.text_to_sql.react.mode import EpisodeMode
from auto_ontology.retrieval.text_to_sql.tests.react_fakes import (
    SHOP_CATALOG,
    SHOP_SCRIPT,
    FakeCatalog,
    ScriptedModel,
    SQLiteConnector,
    call,
    show_shop_tables,
)

FINAL_SQL = (
    "SELECT SUM(o.amount - o.discount) FROM orders o "
    "JOIN customers c ON c.customer_id = o.cust_ref WHERE c.status = 'ACTIVE'"
)


@pytest.fixture
def ctx(monkeypatch: pytest.MonkeyPatch) -> ToolContext:
    catalog = FakeCatalog(SHOP_CATALOG)
    monkeypatch.setattr(run_sql_module, "catalog_for", lambda *_: catalog)
    monkeypatch.setattr(
        loop,
        "retrieve",
        lambda _ctx, query, kinds=None: f"TABLE orders (for {query})",
    )
    # The real lookup needs a retriever; one that raised would also leave the
    # information flag unset, which the answer-without-SQL tests depend on.
    monkeypatch.setattr(
        loop, "information", lambda _ctx, query, kinds=None: f"TERM {query}"
    )
    return show_shop_tables(ToolContext(connectors=[SQLiteConnector(SHOP_SCRIPT)]))


def _reply(*calls: dict) -> AIMessage:
    return AIMessage(content="", tool_calls=list(calls))


def test_result_checks_are_enabled_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TEXT_TO_SQL_REACT_FANOUT_CHECK", raising=False)
    monkeypatch.delenv("TEXT_TO_SQL_REACT_EMPTY_RESULT_CHECK", raising=False)

    assert config.fanout_check_enabled()
    assert config.empty_result_check_enabled()

    monkeypatch.setenv("TEXT_TO_SQL_REACT_FANOUT_CHECK", "false")
    monkeypatch.setenv("TEXT_TO_SQL_REACT_EMPTY_RESULT_CHECK", "false")

    assert not config.fanout_check_enabled()
    assert not config.empty_result_check_enabled()


def test_search_check_and_submit(ctx: ToolContext) -> None:
    model = ScriptedModel(
        [
            _reply(call("retrieve", "1", query="revenue per active customer")),
            _reply(call("run_sql", "2", sql="SELECT DISTINCT status FROM customers")),
            _reply(
                call(
                    "submit",
                    "3",
                    sql=FINAL_SQL,
                    response="Revenue of active customers.",
                )
            ),
        ]
    )

    result = loop.run_episode(model, ctx, "What is revenue from active customers?")

    assert result.reason == "submitted"
    assert result.tool_calls == 3
    assert result.submission.sql == FINAL_SQL
    assert json.loads(result.submission.db_response.result[0]) == [
        {"SUM(o.amount - o.discount)": 160.0}
    ]
    tool_results = [m.content for m in model.seen[-1] if isinstance(m, ToolMessage)]
    assert tool_results[0] == "TABLE orders (for revenue per active customer)"
    assert "ACTIVE" in tool_results[1]


def test_submitting_the_query_run_sql_just_ran_does_not_run_it_again(
    ctx: ToolContext,
) -> None:
    model = ScriptedModel(
        [
            _reply(call("run_sql", "1", sql=FINAL_SQL)),
            _reply(call("submit", "2", sql=FINAL_SQL + ";", response="x")),
        ]
    )

    result = loop.run_episode(model, ctx, "q")

    assert result.reason == "submitted"
    assert ctx.connectors[0].executed == [FINAL_SQL]
    assert json.loads(result.submission.db_response.result[0]) == [
        {"SUM(o.amount - o.discount)": 160.0}
    ]


def test_a_query_run_after_the_final_one_makes_submit_run_it_again(
    ctx: ToolContext,
) -> None:
    other = "SELECT DISTINCT status FROM customers"
    model = ScriptedModel(
        [
            _reply(call("run_sql", "1", sql=FINAL_SQL)),
            _reply(call("run_sql", "2", sql=other)),
            _reply(call("submit", "3", sql=FINAL_SQL, response="x")),
        ]
    )

    result = loop.run_episode(model, ctx, "q")

    assert result.reason == "submitted"
    assert ctx.connectors[0].executed == [FINAL_SQL, other, FINAL_SQL]


def test_a_reused_result_matches_running_the_query(ctx: ToolContext) -> None:
    run_sql_module.run_sql(ctx, FINAL_SQL)

    _, submission = loop.submit(ctx, FINAL_SQL, response="x")
    fresh = loop._run_sql(FINAL_SQL, ctx.connectors[0])

    assert ctx.connectors[0].executed == [FINAL_SQL, FINAL_SQL]
    reused = submission.db_response
    assert reused.result == fresh.result
    assert reused.statement == fresh.statement


def test_cost_status_follows_the_question_and_each_tool_result(
    ctx: ToolContext,
) -> None:
    left = iter([9, 8])
    ctx.cost_status = lambda: f"BUDGET: {next(left)} coins left."
    model = ScriptedModel(
        [
            _reply(call("run_sql", "1", sql="SELECT DISTINCT status FROM customers")),
            _reply(call("submit", "2", sql=FINAL_SQL, response="x")),
        ]
    )

    loop.run_episode(model, ctx, "q")

    assert model.seen[0][1].content.endswith("BUDGET: 9 coins left.")
    tool_result = [m.content for m in model.seen[-1] if isinstance(m, ToolMessage)][0]
    assert "ACTIVE" in tool_result
    assert tool_result.endswith("BUDGET: 8 coins left.")


def test_no_cost_status_leaves_messages_unchanged(ctx: ToolContext) -> None:
    model = ScriptedModel([_reply(call("submit", "1", sql=FINAL_SQL, response="x"))])

    loop.run_episode(model, ctx, "q")

    assert model.seen[0][1].content == prompts.user_message("q", None)


def test_rejected_submission_lets_the_model_fix_it(ctx: ToolContext) -> None:
    model = ScriptedModel(
        [
            _reply(call("submit", "1", sql="SELECT revenue FROM orders", response="x")),
            _reply(call("submit", "2", sql=FINAL_SQL, response="x")),
        ]
    )

    result = loop.run_episode(model, ctx, "q")

    assert result.reason == "submitted"
    rejection = [t for t in result.trajectory if t["role"] == "tool"][0]["content"]
    assert rejection.startswith("Not accepted.")
    assert "Unknown column: revenue" in rejection


def test_repeated_call_is_not_run_again(ctx: ToolContext) -> None:
    same = dict(query="orders")
    model = ScriptedModel(
        [
            _reply(call("retrieve", "1", **same)),
            _reply(call("retrieve", "2", **same)),
            _reply(call("submit", "3", sql=FINAL_SQL, response="x")),
        ]
    )

    result = loop.run_episode(model, ctx, "q")

    assert result.tool_calls == 3
    observations = [t["content"] for t in result.trajectory if t["role"] == "tool"]
    assert observations[0] == "TABLE orders (for orders)"
    assert observations[1].startswith("You already made this exact call")


def test_a_model_that_only_repeats_itself_runs_out_of_calls(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_TOOL_CALLS", "3")
    model = ScriptedModel(
        [_reply(call("retrieve", str(n), query="orders")) for n in range(50)]
    )

    result = loop.run_episode(model, ctx, "q")

    assert result.reason == "budget_exhausted"
    assert result.tool_calls == 3
    assert len(model.seen) == 4


def test_budget_ends_with_a_submit_only_turn(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_TOOL_CALLS", "2")
    model = ScriptedModel(
        [
            _reply(call("retrieve", "1", query="a")),
            _reply(call("retrieve", "2", query="b")),
            _reply(call("submit", "3", sql=FINAL_SQL, response="x")),
        ]
    )

    result = loop.run_episode(model, ctx, "q")

    assert result.reason == "submitted"
    assert model.bound_tool_names[-1] == ["submit"]


def test_budget_exhausted_without_submit(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_TOOL_CALLS", "1")
    model = ScriptedModel(
        [
            _reply(call("retrieve", "1", query="a")),
            _reply(call("submit", "2", sql="SELECT nope FROM orders", response="x")),
        ]
    )

    result = loop.run_episode(model, ctx, "q")

    assert result.submission is None
    assert result.reason == "budget_exhausted"


def test_one_answer_attempt_per_reply_after_the_budget(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_TOOL_CALLS", "1")
    model = ScriptedModel(
        [
            _reply(call("retrieve", "1", query="a")),
            _reply(
                call("submit", "2", sql="SELECT nope FROM orders", response="x"),
                call("submit", "3", sql="SELECT nope2 FROM orders", response="x"),
                call("submit", "4", sql=FINAL_SQL, response="x"),
            ),
        ]
    )

    result = loop.run_episode(model, ctx, "q")

    assert result.submission is None
    assert result.reason == "budget_exhausted"
    assert result.tool_calls == 2
    observations = [t["content"] for t in result.trajectory if t["role"] == "tool"]
    assert observations[1].startswith("Not accepted.")
    assert (
        observations[2] == observations[3] == prompts.out_of_calls_for(EpisodeMode.SQL)
    )


def test_model_that_never_calls_a_tool_gives_up(ctx: ToolContext) -> None:
    model = ScriptedModel([AIMessage(content="hmm")] * 3)

    result = loop.run_episode(model, ctx, "q")

    assert result.reason == "no_submission"
    assert result.tool_calls == 0


def test_unknown_tool_and_bad_arguments_are_observations(ctx: ToolContext) -> None:
    model = ScriptedModel(
        [
            _reply(call("delete_everything", "1")),
            _reply(call("run_sql", "2", query="SELECT 1")),
            _reply(call("submit", "3", sql=FINAL_SQL, response="x")),
        ]
    )

    result = loop.run_episode(model, ctx, "q")

    observations = [t["content"] for t in result.trajectory if t["role"] == "tool"]
    assert observations[0].startswith("Unknown tool")
    assert observations[1].startswith("Wrong arguments for run_sql")
    assert result.reason == "submitted"


def test_evidence_reaches_the_model(ctx: ToolContext) -> None:
    model = ScriptedModel([_reply(call("submit", "1", sql=FINAL_SQL, response="x"))])

    loop.run_episode(model, ctx, "q", evidence="active means status = 'ACTIVE'")

    assert "EVIDENCE\nactive means status = 'ACTIVE'" in model.seen[0][1].content


def test_custom_prompts_reach_the_system_prompt(ctx: ToolContext) -> None:
    model = ScriptedModel([_reply(call("submit", "1", sql=FINAL_SQL, response="x"))])

    loop.run_episode(
        model, ctx, "q", custom_prompts="ORGANIZATION INSTRUCTIONS\nUse USD."
    )

    assert model.seen[0][0].content.endswith("\n\nORGANIZATION INSTRUCTIONS\nUse USD.")


_ANCHORS = [
    {
        "phrase": "active",
        "tbl": "customers",
        "col": "status",
        "stored_value": "ACTIVE",
        "n_rows": "2",
    },
    {"phrase": "gold tier", "kind": "absent"},
]

_EXAMPLES = [
    {
        "question": "How many churned users?",
        "evidence": "churned means state = 'C'",
        "sql": "SELECT COUNT(*)\n  FROM users WHERE state = 'C'",
        "db": "telecom",
    },
    {"question": "No SQL here", "sql": "  "},
]


def test_value_anchors_and_sql_examples_follow_the_evidence(
    ctx: ToolContext,
) -> None:
    model = ScriptedModel([_reply(call("submit", "1", sql=FINAL_SQL, response="x"))])

    result = loop.run_episode(
        model,
        ctx,
        "q",
        evidence="revenue is amount - discount",
        value_anchors=_ANCHORS,
        sql_examples=_EXAMPLES,
    )

    assert result.reason == "submitted"
    assert ctx.value_anchors_shown
    user = model.seen[0][1].content
    evidence_at = user.index("EVIDENCE\nrevenue is amount - discount")
    anchors_at = user.index("VERIFIED DATABASE VALUES")
    examples_at = user.index("REFERENCE QUERY PATTERNS")
    assert evidence_at < anchors_at < examples_at
    assert '- "active": customers."status" = \'ACTIVE\' — 2 rows' in user
    assert 'stored NOWHERE in this database: "gold tier".' in user
    assert "Never filter on a phrase listed as stored nowhere" in user
    assert "1. [source database: telecom]" in user
    assert "   Evidence: churned means state = 'C'" in user
    assert "   SQL: SELECT COUNT(*) FROM users WHERE state = 'C'" in user
    assert "No SQL here" not in user


def test_without_anchors_or_examples_the_user_message_is_unchanged(
    ctx: ToolContext,
) -> None:
    model = ScriptedModel([_reply(call("submit", "1", sql=FINAL_SQL, response="x"))])

    loop.run_episode(model, ctx, "q", value_anchors=[], sql_examples=[])

    assert model.seen[0][1].content == prompts.user_message("q", None)
    assert model.seen[0][1].content == "QUESTION\nq\n"
    assert not ctx.value_anchors_shown


def test_row_counts_are_dropped_between_columns_of_one_table() -> None:
    section = prompts.value_anchors_section(
        [
            {
                "phrase": "San Jose",
                "tbl": "schools",
                "col": "City",
                "stored_value": "San Jose",
                "n_rows": "5",
            },
            {
                "phrase": "San Jose",
                "tbl": "schools",
                "col": "MailCity",
                "stored_value": "San Jose",
                "n_rows": "9",
                "description": "mailing city",
                "kind": "contains",
            },
        ]
    )

    assert '- "San Jose": schools."City" = \'San Jose\'\n' in section
    assert (
        '- "San Jose": schools."MailCity" (mailing city) contains it inside '
        "values such as 'San Jose'"
    ) in section
    assert "rows" not in section.split("Use these")[0]
    assert "stored nowhere" not in section


def test_short_answer_rules_reach_the_system_prompt(ctx: ToolContext) -> None:
    model = ScriptedModel(
        [
            _reply(call("submit", "1", sql=FINAL_SQL, response="x")),
            _reply(call("submit", "1", sql=FINAL_SQL, response="x")),
        ]
    )

    loop.run_episode(model, ctx, "q", shorten_answer=True)
    loop.run_episode(model, ctx, "q")

    assert model.seen[0][0].content.endswith(f"\n\n{prompts.SHORT_ANSWER_RULES}")
    assert "OUTPUT SHAPE" not in model.seen[1][0].content


def test_a_prediction_episode_ignores_sql_shaping_inputs(ctx: ToolContext) -> None:
    model = ScriptedModel([AIMessage(content="no tools")] * 3)

    loop.run_episode(
        model,
        ctx,
        "q",
        mode=EpisodeMode.PREDICT,
        value_anchors=_ANCHORS,
        sql_examples=_EXAMPLES,
        shorten_answer=True,
    )

    assert "OUTPUT SHAPE" not in model.seen[0][0].content
    assert model.seen[0][1].content == "QUESTION\nq\n"
    assert not ctx.value_anchors_shown


@pytest.mark.parametrize("dialect", ["mysql", "sqlite", "oracle", "fabric", "redshift"])
def test_dialect_rules_reach_the_model(ctx: ToolContext, dialect: str) -> None:
    model = ScriptedModel([_reply(call("submit", "1", sql=FINAL_SQL, response="x"))])

    loop.run_episode(model, ctx, "q", dialect=dialect)

    system = model.seen[0][0].content
    rules = format_dialect_rules(dialect).strip()
    base = prompts.system_prompt_for(EpisodeMode.SQL, dialect)
    # A dialect with rules gets them after the base prompt; one without gets
    # the base prompt alone.
    assert system == (f"{base}\n\n{rules}" if rules else base)
    assert ("Do NOT CAST a computed value" in system) == (dialect == "mysql")
    assert ("There is no LIMIT" in system) == (dialect == "fabric")


@pytest.mark.parametrize("dialect", ["fabric", "tsql", "TSQL"])
def test_tsql_dialects_get_the_tsql_rules(dialect: str) -> None:
    rules = format_dialect_rules(dialect)

    assert "SELECT TOP (n)" in rules
    assert "NULLS LAST are not supported" in rules


@pytest.fixture
def no_submit_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_SUBMIT_TOOL", "false")


def test_without_submit_a_final_run_is_the_answer(
    ctx: ToolContext, no_submit_tool: None
) -> None:
    model = ScriptedModel(
        [
            _reply(call("run_sql", "1", sql="SELECT DISTINCT status FROM customers")),
            _reply(call("run_sql", "2", sql=FINAL_SQL, final=True, response="r")),
        ]
    )

    result = loop.run_episode(model, ctx, "q")

    assert result.reason == "submitted"
    assert result.submission.sql == FINAL_SQL
    assert result.submission.response == "r"
    assert model.bound_tool_names[0] == ["retrieve", "run_sql"]
    assert "final=true" in model.seen[0][0].content
    assert "submit:" not in model.seen[0][0].content


def test_without_submit_a_failed_final_run_lets_the_model_fix_it(
    ctx: ToolContext, no_submit_tool: None
) -> None:
    model = ScriptedModel(
        [
            _reply(call("run_sql", "1", sql="SELECT revenue FROM orders", final=True)),
            _reply(call("run_sql", "2", sql=FINAL_SQL, final="true")),
        ]
    )

    result = loop.run_episode(model, ctx, "q")

    assert result.reason == "submitted"
    rejection = [t for t in result.trajectory if t["role"] == "tool"][0]["content"]
    assert rejection.startswith("Not accepted.")


def test_without_submit_the_sql_run_cap_does_not_block_the_answer(
    ctx: ToolContext, no_submit_tool: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_SQL_RUNS", "1")
    model = ScriptedModel(
        [
            _reply(call("run_sql", "1", sql="SELECT 1")),
            _reply(call("run_sql", "2", sql="SELECT 2")),
            _reply(call("run_sql", "3", sql=FINAL_SQL, final=True)),
        ]
    )

    result = loop.run_episode(model, ctx, "q")

    observations = [t["content"] for t in result.trajectory if t["role"] == "tool"]
    assert "final=true" in observations[1]
    assert result.reason == "submitted"
    assert result.submission.sql == FINAL_SQL


def test_without_submit_the_last_turn_offers_only_run_sql(
    ctx: ToolContext, no_submit_tool: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_TOOL_CALLS", "1")
    model = ScriptedModel(
        [
            _reply(call("retrieve", "1", query="a")),
            _reply(call("run_sql", "2", sql=FINAL_SQL, final=True)),
        ]
    )

    result = loop.run_episode(model, ctx, "q")

    assert result.reason == "submitted"
    assert model.bound_tool_names[-1] == ["run_sql"]


def test_without_submit_auto_mode_answers_with_run_sql_or_predict(
    monkeypatch: pytest.MonkeyPatch, no_submit_tool: None
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_GREP", "true")
    names = lambda **kw: [  # noqa: E731
        t["function"]["name"] for t in prompts.tools_for(EpisodeMode.AUTO, **kw)
    ]

    assert names() == ["retrieve", "run_sql", "grep", "predict"]
    assert names(last_turn=True) == ["run_sql", "predict"]
    prompt = prompts.system_prompt_for(EpisodeMode.AUTO, None)
    assert "- grep:" in prompt and "submit" not in prompt


def test_by_default_submit_is_offered_and_grep_is_not() -> None:
    assert [t["function"]["name"] for t in prompts.tools_for(EpisodeMode.SQL)] == [
        "retrieve",
        "run_sql",
        "submit",
    ]
    prompt = prompts.system_prompt_for(EpisodeMode.SQL, None)
    assert prompt.startswith(prompts._SQL_OPENING.format(dialect="SQL"))
    assert "sql empty" not in prompt


def _information_ctx(ctx: ToolContext) -> ToolContext:
    ctx.information_answers = True
    return ctx


def test_an_information_question_is_answered_in_words(ctx: ToolContext) -> None:
    answer = "Table orders stores each order; amount is its total before discount."
    model = ScriptedModel(
        [
            _reply(
                call(
                    "retrieve",
                    "1",
                    query="what does the orders table hold",
                    purpose="information",
                )
            ),
            _reply(call("submit", "2", sql="", response=answer)),
        ]
    )

    result = loop.run_episode(model, _information_ctx(ctx), "What is in orders?")

    assert result.reason == "submitted"
    assert result.submission.sql == ""
    assert result.submission.response == answer
    assert result.submission.db_response is None
    submit = prompts.tools_for(EpisodeMode.SQL, information_answers=True)[-1][
        "function"
    ]
    assert submit["parameters"]["required"] == ["response"]
    assert "sql empty and the answer in response" in model.seen[0][0].content


def test_information_answers_still_need_a_response(ctx: ToolContext) -> None:
    observation, submission = loop.submit(_information_ctx(ctx), "", response="  ")

    assert submission is None
    assert observation == "Error: sql and response are both empty."


def test_an_information_answer_must_not_be_a_placeholder(
    ctx: ToolContext,
) -> None:
    # A stub draft is no answer at all: without SQL the response is
    # the final answer, and nothing downstream would catch it — so it
    # is refused here, as an empty one is, and the model can retry
    # with real words.
    observation, submission = loop.submit(_information_ctx(ctx), "", response="...")

    assert submission is None
    assert observation == (
        "Error: response must be real content, not an ellipsis placeholder."
    )


def test_a_query_is_still_run_when_information_answers_are_allowed(
    ctx: ToolContext,
) -> None:
    model = ScriptedModel([_reply(call("submit", "1", sql=FINAL_SQL, response="r"))])

    result = loop.run_episode(model, _information_ctx(ctx), "q")

    assert result.submission.sql == FINAL_SQL
    assert result.submission.db_response is not None


def test_an_information_answer_in_prose_is_nudged_to_submit(ctx: ToolContext) -> None:
    answer = "Table orders stores each order."
    model = ScriptedModel(
        [
            _reply(call("retrieve", "1", query="orders", purpose="information")),
            AIMessage(content=answer),
            _reply(call("submit", "2", sql="", response=answer)),
        ]
    )

    result = loop.run_episode(model, _information_ctx(ctx), "What is in orders?")

    assert result.submission.response == answer
    human = [t["content"] for t in result.trajectory if t["role"] == "human"]
    assert human[-1] == prompts.INFORMATION_NUDGE


def test_an_answer_without_sql_needs_a_retrieve_first(ctx: ToolContext) -> None:
    answer = "Table orders stores each order."
    model = ScriptedModel(
        [
            _reply(call("submit", "1", sql="", response=answer)),
            _reply(call("retrieve", "2", query="orders", purpose="information")),
            _reply(call("submit", "3", sql="", response=answer)),
        ]
    )

    result = loop.run_episode(model, _information_ctx(ctx), "What is in orders?")

    assert result.submission.response == answer
    observations = [t["content"] for t in result.trajectory if t["role"] == "tool"]
    assert observations[0].startswith(
        "Not accepted. An answer without SQL has to come from the catalog"
    )


def test_a_sql_search_does_not_unlock_an_answer_without_sql(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(loop, "retrieve", lambda _ctx, query, kinds=None: "TABLES")
    monkeypatch.setattr(
        loop, "information", lambda _ctx, query, kinds=None: f"TERM {query}"
    )
    answer = "Table orders stores each order."
    model = ScriptedModel(
        [
            _reply(call("retrieve", "1", query="orders")),
            _reply(call("submit", "2", response=answer)),
            _reply(call("retrieve", "3", query="orders", purpose="information")),
            _reply(call("submit", "4", response=answer)),
        ]
    )

    result = loop.run_episode(model, _information_ctx(ctx), "What is in orders?")

    assert result.submission.response == answer
    observations = [t["content"] for t in result.trajectory if t["role"] == "tool"]
    assert observations[1].startswith(
        "Not accepted. An answer without SQL has to come from the catalog"
    )


def test_a_failed_information_lookup_does_not_unlock_an_answer_without_sql(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    lookups = iter([RuntimeError("catalog unavailable"), "TERM order"])

    def information(
        _ctx: ToolContext, query: str, kinds: list[str] | None = None
    ) -> str:
        outcome = next(lookups)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(loop, "information", information)
    answer = "Table orders stores each order."
    model = ScriptedModel(
        [
            _reply(call("retrieve", "1", query="orders", purpose="information")),
            _reply(call("submit", "2", sql="", response=answer)),
            _reply(call("retrieve", "3", query="order", purpose="information")),
            _reply(call("submit", "4", sql="", response=answer)),
        ]
    )

    result = loop.run_episode(model, _information_ctx(ctx), "What is in orders?")

    observations = [t["content"] for t in result.trajectory if t["role"] == "tool"]
    assert observations[0].startswith("retrieve failed: catalog unavailable")
    assert observations[1].startswith(
        "Not accepted. An answer without SQL has to come from the catalog"
    )
    assert observations[2] == "TERM order"
    assert result.submission.response == answer


def test_an_information_lookup_that_finds_nothing_still_counts(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        loop,
        "information",
        lambda _ctx, query, kinds=None: f"No matches for {query!r}.",
    )
    answer = "The catalog has nothing about shipments."
    model = ScriptedModel(
        [
            _reply(call("retrieve", "1", query="shipments", purpose="information")),
            _reply(call("submit", "2", sql="", response=answer)),
        ]
    )

    result = loop.run_episode(model, _information_ctx(ctx), "Are there shipments?")

    assert result.submission.response == answer


def test_an_answer_can_leave_sql_out(ctx: ToolContext) -> None:
    answer = "Table orders stores each order."
    model = ScriptedModel(
        [
            _reply(call("retrieve", "1", query="orders", purpose="information")),
            _reply(call("submit", "2", response=answer)),
        ]
    )

    result = loop.run_episode(model, _information_ctx(ctx), "What is in orders?")

    assert result.reason == "submitted"
    assert result.submission.sql == ""
    assert result.submission.response == answer


def test_without_information_answers_a_submit_without_sql_is_an_error(
    ctx: ToolContext,
) -> None:
    text, submission = loop.submit(ctx, response="Orders are stored.")

    assert text == "Error: sql is empty."
    assert submission is None


def test_retrieve_for_information_shows_the_information_view(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        loop, "information", lambda _ctx, query, kinds=None: f"TERM {query}"
    )
    model = ScriptedModel(
        [
            _reply(call("retrieve", "1", query="Customer", purpose="information")),
            _reply(call("submit", "2", sql="", response="A customer buys.")),
        ]
    )

    result = loop.run_episode(model, _information_ctx(ctx), "What is a customer?")

    assert result.submission.response == "A customer buys."
    observations = [t["content"] for t in result.trajectory if t["role"] == "tool"]
    assert observations[0] == "TERM Customer"
    retrieve = prompts.tools_for(EpisodeMode.SQL, information_answers=True)[0]
    purpose = retrieve["function"]["parameters"]["properties"]["purpose"]
    assert purpose["enum"] == ["sql", "information"]
    assert "purpose=information" in model.seen[0][0].content


def test_calculation_only_retrieve_has_no_purpose_and_refuses_one(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(loop, "information", lambda *_a, **_k: "never")
    model = ScriptedModel(
        [
            _reply(call("retrieve", "1", query="orders", purpose="information")),
            _reply(call("submit", "2", sql=FINAL_SQL, response="x")),
        ]
    )

    result = loop.run_episode(model, ctx, "q")

    observations = [t["content"] for t in result.trajectory if t["role"] == "tool"]
    assert observations[0] == (
        "Error: purpose 'information' is not available here. Use sql instead."
    )
    retrieve = prompts.tools_for(EpisodeMode.SQL)[0]
    assert "purpose" not in retrieve["function"]["parameters"]["properties"]


def test_calculation_only_keeps_the_original_prompt() -> None:
    assert prompts.system_prompt_for(EpisodeMode.SQL, "mysql").startswith(
        "You answer a question about a database by writing one mysql SQL query.\n\n"
        "You start with no schema."
    )


def test_calculation_only_keeps_the_query_messages() -> None:
    assert prompts.nudge_for(EpisodeMode.SQL) == prompts.NUDGE
    assert prompts.last_call_for(EpisodeMode.SQL) == prompts.LAST_CALL
    assert (
        prompts.last_call_for(EpisodeMode.SQL, information_answers=True)
        == prompts.INFORMATION_LAST_CALL
    )


def test_calculation_only_rejects_an_answer_without_sql(ctx: ToolContext) -> None:
    observation, submission = loop.submit(ctx, "", response="Orders holds orders.")

    assert submission is None
    assert observation == "Error: sql is empty."
    submit = prompts.tools_for(EpisodeMode.SQL)[-1]["function"]
    assert submit["parameters"]["required"] == ["sql", "response"]
    assert "sql empty" not in prompts.system_prompt_for(EpisodeMode.SQL, None)


def test_information_answers_need_the_submit_tool(
    ctx: ToolContext, no_submit_tool: None
) -> None:
    observation, submission = loop.submit(_information_ctx(ctx), "", response="x")

    assert submission is None
    assert observation == "Error: sql is empty."
    prompt = prompts.system_prompt_for(EpisodeMode.SQL, None, information_answers=True)
    assert "sql empty" not in prompt


@pytest.mark.parametrize("dialect", [None, "postgresql", "mysql", "sqlite"])
def test_column_order_rule_reaches_the_model(
    ctx: ToolContext, dialect: str | None
) -> None:
    model = ScriptedModel([_reply(call("submit", "1", sql=FINAL_SQL, response="x"))])

    loop.run_episode(model, ctx, "q", dialect=dialect)

    assert "same order the question" in model.seen[0][0].content


@pytest.mark.parametrize("dialect", [None, "postgresql", "mysql", "sqlite"])
def test_requested_shape_rule_reaches_the_model(
    ctx: ToolContext, dialect: str | None
) -> None:
    model = ScriptedModel([_reply(call("submit", "1", sql=FINAL_SQL, response="x"))])

    loop.run_episode(model, ctx, "q", dialect=dialect)

    system = model.seen[0][0].content
    assert "Aggregate, GROUP BY or LIMIT only when the question" in system
    assert "do not add a key or id to it" in system


def _one_query_budget(ctx: ToolContext) -> None:
    ctx.can_run_queries = lambda: ctx.sql_runs < 1


def test_out_of_budget_offers_only_submit_and_accepts_without_running(
    ctx: ToolContext,
) -> None:
    _one_query_budget(ctx)
    model = ScriptedModel(
        [
            _reply(call("run_sql", "1", sql="SELECT DISTINCT status FROM customers")),
            _reply(call("submit", "2", sql=FINAL_SQL, response="x")),
        ]
    )

    result = loop.run_episode(model, ctx, "q")

    assert result.reason == "submitted"
    assert result.submission.sql == FINAL_SQL
    assert result.submission.db_response.result == []
    assert ctx.submitted_database == ctx.connectors[0].database_name
    assert model.bound_tool_names[1] == ["submit"]
    assert model.seen[1][-1].content == prompts.NO_QUERIES_LEFT


def test_out_of_budget_submission_still_has_to_pass_the_schema_checks(
    ctx: ToolContext,
) -> None:
    ctx.can_run_queries = lambda: False
    model = ScriptedModel(
        [
            _reply(call("submit", "1", sql="SELECT revenue FROM orders", response="x")),
            _reply(call("submit", "2", sql=FINAL_SQL, response="x")),
        ]
    )

    result = loop.run_episode(model, ctx, "q")

    assert result.submission.sql == FINAL_SQL
    rejection = [t for t in result.trajectory if t["role"] == "tool"][0]["content"]
    assert "Unknown column: revenue" in rejection


def test_out_of_budget_episode_without_a_submission_submits_the_latest_draft(
    ctx: ToolContext,
) -> None:
    _one_query_budget(ctx)
    model = ScriptedModel(
        [_reply(call("run_sql", "1", sql=FINAL_SQL)), AIMessage(content="Stuck.")]
    )

    result = loop.run_episode(model, ctx, "q")

    assert result.reason == "submitted_draft"
    assert result.submission.sql == FINAL_SQL


def test_free_queries_keep_an_unsubmitted_episode_unanswered(ctx: ToolContext) -> None:
    model = ScriptedModel(
        [_reply(call("run_sql", "1", sql=FINAL_SQL)), AIMessage(content="Stuck.")]
    )

    result = loop.run_episode(model, ctx, "q")

    assert result.reason == "no_submission"
    assert result.submission is None


class InternalServerError(Exception):
    """Named like the client's error for a throttled gateway, which the retry matches by type."""


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    waited: list[float] = []
    monkeypatch.setattr("auto_ontology.utils.llm_invoke.time.sleep", waited.append)
    return waited


def test_a_throttled_model_call_is_retried_and_the_episode_goes_on(
    ctx: ToolContext, sleeps: list[float]
) -> None:
    model = ScriptedModel(
        [
            _reply(call("retrieve", "1", query="revenue")),
            InternalServerError("Error code: 500 - throttling_error 429"),
            InternalServerError("Error code: 500 - throttling_error 429"),
            _reply(call("submit", "2", sql=FINAL_SQL, response="x")),
        ]
    )

    result = loop.run_episode(model, ctx, "q")

    assert result.reason == "submitted"
    assert len(sleeps) == 2
    # The retried turn saw the earlier search result: nothing was restarted.
    assert any(isinstance(m, ToolMessage) for m in model.seen[-1])


def test_a_model_error_that_is_not_transient_is_not_retried(
    ctx: ToolContext, sleeps: list[float]
) -> None:
    model = ScriptedModel([ValueError("bad request")])

    result = loop.run_episode(model, ctx, "q")

    assert result.reason == "model_error"
    assert sleeps == []


def test_retries_end_and_the_episode_gives_up(
    ctx: ToolContext, sleeps: list[float], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MODEL_RETRIES", "3")
    model = ScriptedModel([InternalServerError("throttled")] * 5)

    result = loop.run_episode(model, ctx, "q")

    assert result.reason == "model_error"
    assert len(model.seen) == 3
    assert len(sleeps) == 2


def _searched(searched: ToolContext, query: str) -> str:
    """Stands in for a conversation search that ran, flag included."""
    searched.conversation_retrieved = True
    return f"TURN 14 (for {query})"


@pytest.fixture
def conversation_ctx(ctx: ToolContext, monkeypatch: pytest.MonkeyPatch) -> ToolContext:
    monkeypatch.setattr(loop, "conversation", _searched)
    ctx.conversation_answers = True
    ctx.database_name = "shop"
    return ctx


def test_the_conversation_purpose_appears_only_when_it_is_switched_on() -> None:
    def purpose(**flags: bool) -> list[str] | None:
        retrieve = prompts.tools_for(EpisodeMode.SQL, **flags)[0]
        found = retrieve["function"]["parameters"]["properties"].get("purpose")
        return found["enum"] if found else None

    assert purpose() is None
    assert purpose(information_answers=True) == ["sql", "information"]
    assert purpose(conversation_answers=True) == ["sql", "conversation"]
    assert purpose(information_answers=True, conversation_answers=True) == [
        "sql",
        "information",
        "conversation",
    ]


def test_a_conversation_search_reaches_the_conversation_view(
    conversation_ctx: ToolContext,
) -> None:
    model = ScriptedModel(
        [
            _reply(call("retrieve", "1", query="rate limit", purpose="conversation")),
            _reply(call("submit", "2", response="The cap was raised to 4,800.")),
        ]
    )

    result = loop.run_episode(model, conversation_ctx, "q")

    observations = [t["content"] for t in result.trajectory if t["role"] == "tool"]
    assert observations[0] == "TURN 14 (for rate limit)"
    assert conversation_ctx.conversation_retrieved is True


def test_the_purpose_is_refused_when_conversations_are_off(ctx: ToolContext) -> None:
    # Tables in place of the conversations asked for would read as nothing
    # having been said.
    model = ScriptedModel(
        [
            _reply(call("retrieve", "1", query="rate limit", purpose="conversation")),
            _reply(call("submit", "2", sql=FINAL_SQL, response="x")),
        ]
    )

    result = loop.run_episode(model, ctx, "q")

    observations = [t["content"] for t in result.trajectory if t["role"] == "tool"]
    assert observations[0] == (
        "Error: purpose 'conversation' is not available here. Use sql instead."
    )
    assert ctx.conversation_retrieved is False


def test_a_conversation_answer_needs_a_conversation_search_first(
    conversation_ctx: ToolContext,
) -> None:
    # Otherwise the model searches, finds the answer, and is refused permission
    # to say it -- or worse, says it without having searched at all.
    refused, submission = loop.submit(conversation_ctx, "", response="4,800.")
    assert submission is None
    assert "past conversations (purpose=conversation)" in refused

    loop._retrieve(conversation_ctx, "rate limit", None, "conversation")
    observation, submission = loop.submit(conversation_ctx, "", response="4,800.")

    assert observation == "Accepted."
    assert submission is not None and submission.sql == ""


@pytest.mark.parametrize("query", ["", "   "])
def test_a_refused_conversation_search_is_not_evidence(
    ctx: ToolContext, query: str
) -> None:
    ctx.conversation_answers = True
    ctx.database_name = "shop"

    observation = loop._retrieve(ctx, query, None, "conversation")
    refused, submission = loop.submit(ctx, "", response="Nothing was recorded.")

    assert observation.startswith("Error:")
    assert ctx.conversation_retrieved is False
    assert submission is None
    assert "past conversations (purpose=conversation)" in refused


def test_a_stated_cutoff_reaches_the_context(conversation_ctx: ToolContext) -> None:
    model = ScriptedModel(
        [
            _reply(
                call(
                    "retrieve",
                    "1",
                    query="reservations",
                    purpose="conversation",
                    recorded_through="2024-05-19",
                )
            ),
            _reply(call("submit", "2", response="Two.")),
        ]
    )

    result = loop.run_episode(model, conversation_ctx, "q")

    observations = [t["content"] for t in result.trajectory if t["role"] == "tool"]
    assert observations[0] == "TURN 14 (for reservations)"
    assert conversation_ctx.recorded_cutoff == RecordedCutoff(
        date(2024, 5, 19), inclusive=True
    )


def test_a_cutoff_holds_for_the_rest_of_the_episode(
    conversation_ctx: ToolContext,
) -> None:
    loop._retrieve(conversation_ctx, "reservations", None, "conversation", "2024-05-19")

    loop._retrieve(conversation_ctx, "cancellations", None, "conversation")
    restated = loop._retrieve(
        conversation_ctx, "bookings", None, "conversation", "May-19-2024"
    )

    assert restated == "TURN 14 (for bookings)"
    assert conversation_ctx.recorded_cutoff == RecordedCutoff(
        date(2024, 5, 19), inclusive=True
    )


@pytest.mark.parametrize(
    ("through", "before"), [("2024-05-25", None), (None, "2024-05-19")]
)
def test_a_different_cutoff_is_refused_and_nothing_is_searched(
    conversation_ctx: ToolContext, through: str | None, before: str | None
) -> None:
    loop._retrieve(conversation_ctx, "reservations", None, "conversation", "2024-05-19")
    conversation_ctx.conversation_retrieved = False

    refused = loop._retrieve(
        conversation_ctx, "bookings", None, "conversation", through, before
    )

    assert refused.startswith("Error: this question is already limited")
    assert "recorded through 2024-05-19" in refused
    assert conversation_ctx.conversation_retrieved is False
    assert conversation_ctx.recorded_cutoff == RecordedCutoff(
        date(2024, 5, 19), inclusive=True
    )


def test_an_unreadable_cutoff_is_refused_and_nothing_is_searched(
    conversation_ctx: ToolContext,
) -> None:
    refused = loop._retrieve(
        conversation_ctx, "reservations", None, "conversation", "May 19"
    )

    assert refused.startswith("Error: recorded_through must be one day")
    assert conversation_ctx.conversation_retrieved is False
    assert conversation_ctx.recorded_cutoff is None


@pytest.fixture
def may_memory(
    conversation_ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> ToolContext:
    monkeypatch.setattr(
        loop,
        "turn_anchors",
        lambda _db, owner: {("1", 0): "May-10-2024", ("1", 1): "May-20-2024"},
    )
    conversation_ctx.database_name = "memory"
    return conversation_ctx


def test_a_cutoff_before_every_turn_is_refused_and_can_be_restated(
    may_memory: ToolContext,
) -> None:
    refused = loop._retrieve(
        may_memory, "reservations", None, "conversation", "2023-05-19"
    )
    restated = loop._retrieve(
        may_memory, "reservations", None, "conversation", "2024-05-19"
    )

    assert refused.startswith("Error: no turn in this memory was recorded through")
    assert "from 2024-05-10 to 2024-05-20. The limit stays" in refused
    assert restated == "TURN 14 (for reservations)"
    assert may_memory.recorded_cutoff == RecordedCutoff(
        date(2024, 5, 19), inclusive=True
    )


def test_a_cutoff_before_every_turn_is_kept_when_the_date_is_left_out(
    may_memory: ToolContext,
) -> None:
    # The user may have meant it; a search without it would show every turn.
    refused = loop._retrieve(
        may_memory, "reservations", None, "conversation", "2023-05-19"
    )
    again = loop._retrieve(may_memory, "bookings", None, "conversation")

    assert again == refused
    assert may_memory.conversation_retrieved is False
    assert may_memory.recorded_cutoff == RecordedCutoff(
        date(2023, 5, 19), inclusive=True
    )


def test_an_empty_cutoff_does_not_hold_back_other_views(
    may_memory: ToolContext,
) -> None:
    loop._retrieve(may_memory, "reservations", None, "conversation", "2023-05-19")

    assert not loop._retrieve(may_memory, "orders", None, "sql").startswith("Error")


def test_a_corrected_cutoff_is_locked_like_any_other(may_memory: ToolContext) -> None:
    loop._retrieve(may_memory, "reservations", None, "conversation", "2023-05-19")
    loop._retrieve(may_memory, "reservations", None, "conversation", "2024-05-19")

    refused = loop._retrieve(
        may_memory, "reservations", None, "conversation", "2024-05-25"
    )

    assert refused.startswith("Error: this question is already limited")
    assert may_memory.recorded_cutoff == RecordedCutoff(
        date(2024, 5, 19), inclusive=True
    )


@pytest.mark.parametrize("purpose", ["sql", "information"])
def test_a_cutoff_on_another_view_is_refused(
    conversation_ctx: ToolContext, purpose: str
) -> None:
    refused = loop._retrieve(conversation_ctx, "orders", None, purpose, "2024-05-19")

    assert refused == (
        "Error: recorded_through and recorded_before apply to conversation "
        "searches only."
    )
    assert conversation_ctx.recorded_cutoff is None


def test_the_prompt_names_conversations_only_when_they_are_on() -> None:
    off = prompts.system_prompt_for(EpisodeMode.SQL, "mysql", information_answers=True)
    on = prompts.system_prompt_for(
        EpisodeMode.SQL, "mysql", information_answers=True, conversation_answers=True
    )

    assert "purpose=conversation" not in off
    assert "purpose=conversation" in on
    # The catalog wording an existing deployment was measured on is unchanged.
    assert on.startswith(off[: off.index("\n\nYou start with no schema.")])


def test_a_summary_is_told_as_a_story_only_when_asked_to() -> None:
    def reading(**flags: bool) -> str:
        return prompts.no_sql_system_prompt(
            False, True, conversation_briefing=True, **flags
        )

    rule = "do not leave out a topic because the question did not name it"
    assert rule in reading(summary_coverage=True)
    assert rule not in reading()


@pytest.mark.parametrize("coverage", [True, False])
def test_an_answer_written_as_text_on_the_last_turn_is_kept_with_summary_coverage(
    conversation_ctx: ToolContext, monkeypatch: pytest.MonkeyPatch, coverage: bool
) -> None:
    monkeypatch.setattr(config, "max_tool_calls", lambda: 1)
    _, result = _notes_episode(
        conversation_ctx,
        monkeypatch,
        coverage,
        [
            _reply(call("retrieve", "1", query="budget", purpose="conversation")),
            AIMessage(content="The written answer."),
        ],
    )

    if coverage:
        assert result.submission is not None
        assert result.submission.response == "The written answer."
    else:
        assert result.submission is None
        assert result.reason == "no_submission"


_SHAPE_RULE = "Divide the conversation from its first session to its last"


def test_the_answer_shape_rules_come_only_when_asked_for() -> None:
    def reading(**flags: bool) -> str:
        return prompts.no_sql_system_prompt(False, True, **flags)

    on = reading(conversation_briefing=True, answer_shape=True)

    assert _SHAPE_RULE in on
    assert _SHAPE_RULE not in reading(conversation_briefing=True)
    assert _SHAPE_RULE not in reading(answer_shape=True)
    assert on.index(_SHAPE_RULE) < on.index("None of this changes")


def test_the_answer_shape_rules_sit_beside_summary_coverage() -> None:
    both = prompts.no_sql_system_prompt(
        False,
        True,
        conversation_briefing=True,
        summary_coverage=True,
        answer_shape=True,
    )

    assert "do not leave out a topic because the question did not name it" in both
    assert _SHAPE_RULE in both
    assert both.count("None of this changes") == 1


@pytest.mark.parametrize("enabled", [True, False])
def test_the_answer_shape_flag_reaches_the_system_prompt(
    conversation_ctx: ToolContext, monkeypatch: pytest.MonkeyPatch, enabled: bool
) -> None:
    monkeypatch.setattr(loop, "is_conversation_briefing_enabled", lambda: True)
    monkeypatch.setattr(loop, "is_conversation_answer_shape_enabled", lambda: enabled)
    conversation_ctx.calculation_answers = False
    model = ScriptedModel([_reply(call("submit", "1", sql="", response="x"))])

    loop.run_episode(model, conversation_ctx, "How many shoe sizes did I mention?")

    assert (_SHAPE_RULE in model.seen[0][0].content) is enabled


def _notes_episode(
    ctx: ToolContext,
    monkeypatch: pytest.MonkeyPatch,
    coverage: bool,
    script: list[AIMessage],
) -> tuple[ScriptedModel, loop.EpisodeResult]:
    monkeypatch.setattr(loop, "is_conversation_briefing_enabled", lambda: True)
    monkeypatch.setattr(
        loop, "is_conversation_summary_coverage_enabled", lambda: coverage
    )
    monkeypatch.setattr(loop, "_notes", lambda _ctx, _s, _e: "Part one. Part two.")
    ctx.calculation_answers = False
    model = ScriptedModel(script)
    return model, loop.run_episode(model, ctx, "Summarize what we covered.")


def test_a_summary_submitted_soon_after_the_notes_is_sent_back_once(
    conversation_ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    model, result = _notes_episode(
        conversation_ctx,
        monkeypatch,
        True,
        [
            _reply(call("read_session_notes", "1")),
            _reply(call("retrieve", "2", query="part one", purpose="conversation")),
            _reply(call("submit", "3", sql="", response="Thin answer.")),
            _reply(call("submit", "4", sql="", response="Thin answer again.")),
        ],
    )

    assert result.submission is not None
    assert result.submission.response == "Thin answer again."
    assert model.seen[3][-1].content.startswith(prompts.NOTES_COVERAGE_REMINDER)


def test_a_summary_searched_enough_after_the_notes_is_accepted(
    conversation_ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    searches = [
        _reply(call("retrieve", str(i), query=f"part {i}", purpose="conversation"))
        for i in range(2, 5)
    ]
    model, result = _notes_episode(
        conversation_ctx,
        monkeypatch,
        True,
        [
            _reply(call("read_session_notes", "1")),
            *searches,
            _reply(call("submit", "5", sql="", response="Full answer.")),
        ],
    )

    assert result.submission is not None
    assert result.submission.response == "Full answer."
    assert len(model.seen) == 5


@pytest.mark.parametrize("coverage", [True, False])
def test_the_notes_reminder_needs_the_notes_and_summary_coverage(
    conversation_ctx: ToolContext, monkeypatch: pytest.MonkeyPatch, coverage: bool
) -> None:
    first = [] if coverage else [_reply(call("read_session_notes", "0"))]
    model, result = _notes_episode(
        conversation_ctx,
        monkeypatch,
        coverage,
        [
            *first,
            _reply(call("retrieve", "1", query="budget", purpose="conversation")),
            _reply(call("submit", "2", sql="", response="Answer.")),
        ],
    )

    assert result.submission is not None
    assert result.submission.response == "Answer."
    assert len(model.seen) == len(first) + 2


def test_conversations_alone_still_allow_an_answer_in_words() -> None:
    prompt = prompts.system_prompt_for(
        EpisodeMode.SQL, "mysql", conversation_answers=True
    )

    assert "sql empty" in prompt
    # The catalog view is not described, because it is not offered.
    assert 'kinds=["term"]' not in prompt


def test_no_calculation_offers_no_way_to_run_a_query() -> None:
    # A tool that can only fail is worse than an absent one: the model spends
    # turns discovering that.
    tools = prompts.tools_for(
        EpisodeMode.SQL, calculation_answers=False, conversation_answers=True
    )

    assert [t["function"]["name"] for t in tools] == [
        "retrieve",
        "read_turn",
        "submit",
    ]
    retrieve = tools[0]["function"]["parameters"]["properties"]
    assert retrieve["purpose"]["enum"] == ["conversation"]
    assert prompts.tools_for(
        EpisodeMode.SQL,
        last_turn=True,
        calculation_answers=False,
        conversation_answers=True,
    ) == [tools[-1]]


def test_a_turn_can_be_read_alongside_the_tables_as_well() -> None:
    """A question can need both, and the transcript half is read the same way
    whether or not there is a warehouse behind the other half."""
    names = [
        t["function"]["name"]
        for t in prompts.tools_for(EpisodeMode.SQL, conversation_answers=True)
    ]

    assert names == ["retrieve", "read_turn", "run_sql", "submit"]


def test_a_recorded_time_cutoff_is_offered_only_with_transcripts() -> None:
    def properties(**flags: bool) -> dict:
        return prompts.tools_for(EpisodeMode.SQL, **flags)[0]["function"]["parameters"][
            "properties"
        ]

    cutoff = {"recorded_through", "recorded_before"}

    assert cutoff <= properties(conversation_answers=True).keys()
    assert not cutoff & properties().keys()
    assert not cutoff & properties(information_answers=True).keys()


def test_nothing_to_read_means_no_tool_to_read_it_with() -> None:
    """A database with no transcripts, and the last turn of any episode: in
    both, a tool that cannot help is a turn spent finding that out."""
    assert "read_turn" not in [
        t["function"]["name"] for t in prompts.tools_for(EpisodeMode.SQL)
    ]
    assert "read_turn" not in [
        t["function"]["name"]
        for t in prompts.tools_for(
            EpisodeMode.SQL, last_turn=True, conversation_answers=True
        )
    ]


def test_no_calculation_gets_a_prompt_that_is_not_about_queries() -> None:
    prompt = prompts.system_prompt_for(
        EpisodeMode.SQL, "mysql", calculation_answers=False, conversation_answers=True
    )

    assert "GROUP BY" not in prompt
    assert "purpose=conversation" in prompt
    # The catalog view is not described, because it is not offered.
    assert "purpose=information" not in prompt
    assert (
        prompts.nudge_for(EpisodeMode.SQL, calculation_answers=False)
        == prompts.NO_SQL_NUDGE
    )


def test_a_conversation_only_episode_answers_without_a_warehouse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The state a database holding transcripts and no tables is in. Nothing
    # here has a connector, and the episode still reaches an answer.
    monkeypatch.setattr(loop, "conversation", _searched)
    ctx = ToolContext(
        connectors=[],
        database_name="beam",
        calculation_answers=False,
        conversation_answers=True,
    )
    model = ScriptedModel(
        [
            _reply(call("retrieve", "1", query="rate limit", purpose="conversation")),
            _reply(call("submit", "2", response="The cap was raised to 4,800.")),
        ]
    )

    result = loop.run_episode(model, ctx, "what cap did we agree?")

    assert result.reason == "submitted"
    assert result.submission is not None
    assert result.submission.sql == ""
    assert result.submission.response == "The cap was raised to 4,800."


@pytest.fixture
def citations_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_CITATIONS", "true")


def _cited(tool: dict) -> dict | None:
    return tool["function"]["parameters"]["properties"].get("cited")


def test_an_answer_is_asked_what_it_rests_on_only_where_the_record_is_kept(
    citations_on: None,
) -> None:
    """And only where there are transcripts, since nothing else is citable."""
    with_transcripts = prompts.tools_for(EpisodeMode.SQL, conversation_answers=True)

    assert _cited(with_transcripts[-1]) is not None
    assert _cited(prompts.tools_for(EpisodeMode.SQL)[-1]) is None


def test_the_record_is_kept_unless_a_run_turns_it_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TEXT_TO_SQL_REACT_CITATIONS", raising=False)
    kept = prompts.tools_for(EpisodeMode.SQL, conversation_answers=True)[-1]
    monkeypatch.setenv("TEXT_TO_SQL_REACT_CITATIONS", "false")
    dropped = prompts.tools_for(EpisodeMode.SQL, conversation_answers=True)[-1]

    assert _cited(kept) is not None
    assert _cited(dropped) is None


@pytest.mark.usefixtures("citations_on")
def test_naming_what_was_never_read_is_recorded_whether_or_not_it_is_refused(
    conversation_ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The record stands on its own: with the refusal off, an answer resting
    on a turn it was never shown the words of is accepted and still counted."""
    monkeypatch.setenv("TEXT_TO_SQL_REACT_CITATIONS_READ", "false")
    model = ScriptedModel(
        [
            _reply(call("retrieve", "1", query="rate limit", purpose="conversation")),
            _reply(
                call(
                    "submit",
                    "2",
                    response="The cap is 4,800.",
                    cited=["c1#14", "note"],
                )
            ),
        ]
    )

    result = loop.run_episode(model, conversation_ctx, "what cap did we agree?")

    assert result.reason == "submitted"
    assert conversation_ctx.citations is not None
    assert conversation_ctx.citations.unseen == ("c1#14", "note")


@pytest.mark.usefixtures("citations_on")
def test_an_answer_that_cites_nothing_is_accepted_as_it_always_was(
    conversation_ctx: ToolContext,
) -> None:
    """A day count or a summary is in no single turn. The gate is unchanged:
    the rule is still that something was looked up."""
    model = ScriptedModel(
        [
            _reply(call("retrieve", "1", query="rate limit", purpose="conversation")),
            _reply(call("submit", "2", response="Eleven days passed.")),
        ]
    )

    result = loop.run_episode(model, conversation_ctx, "how long between them?")

    assert result.reason == "submitted"
    assert conversation_ctx.citations is None


@pytest.fixture
def read_first(citations_on: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_CITATIONS_READ", "true")


def _turn(number: int) -> Reference:
    return Reference(TURNS, "c1", str(number))


@pytest.fixture
def previewed_ctx(conversation_ctx: ToolContext) -> ToolContext:
    """Turn 14 printed in full, turn 15 by its question alone."""
    conversation_ctx.conversation_retrieved = True
    conversation_ctx.shown |= {_turn(14), _turn(15)}
    conversation_ctx.received.add(_turn(14))
    return conversation_ctx


@pytest.mark.usefixtures("read_first")
def test_an_answer_citing_a_turn_it_did_not_read_is_refused_once(
    previewed_ctx: ToolContext,
) -> None:
    """The second submission stands whatever it cites, so the refusal can
    send the model to read and never keep its answer from it."""
    refused, submission = loop.submit(
        previewed_ctx, "", response="4,800.", cited=["c1#14", "c1#15", "c1#99"]
    )

    assert submission is None
    assert "You cite c1#15 without" in refused
    assert "'c1#99' names no turn you were shown" in refused
    assert "c1#14" not in refused
    assert previewed_ctx.unread_refused == ("c1#15", "c1#99")

    observation, submission = loop.submit(
        previewed_ctx, "", response="4,800.", cited=["c1#15"]
    )

    assert observation == "Accepted."
    assert submission is not None
    assert previewed_ctx.citations.unread == ("c1#15",)


@pytest.mark.usefixtures("read_first")
def test_an_answer_citing_what_it_read_and_the_note_is_accepted(
    previewed_ctx: ToolContext,
) -> None:
    # Not shown this episode, so the note lands with the unseen -- and there
    # is still nothing read_turn could open for it.
    observation, submission = loop.submit(
        previewed_ctx, "", response="4,800.", cited=["c1#14", "note"]
    )

    assert observation == "Accepted."
    assert submission is not None
    assert previewed_ctx.unread_refused == ()


@pytest.mark.usefixtures("read_first")
def test_an_answer_citing_a_turn_a_note_line_came_from_is_accepted(
    previewed_ctx: ToolContext,
) -> None:
    """What turn 15 said was in front of the model, in the note's words;
    sending it to read the words themselves only confirms them."""
    previewed_ctx.noted.add(_turn(15))

    observation, submission = loop.submit(
        previewed_ctx, "", response="4,800.", cited=["c1#14", "c1#15"]
    )

    assert observation == "Accepted."
    assert submission is not None
    assert previewed_ctx.citations is not None
    assert previewed_ctx.citations.noted == ("c1#15",)


@pytest.mark.usefixtures("read_first")
def test_the_last_answer_attempt_is_not_refused_for_what_it_cites(
    previewed_ctx: ToolContext,
) -> None:
    previewed_ctx.last_answer_attempt = True

    observation, _ = loop.submit(previewed_ctx, "", response="4,800.", cited=["c1#15"])

    assert observation == "Accepted."


@pytest.mark.usefixtures("read_first")
def test_reading_the_turn_refused_is_what_lets_the_next_answer_through(
    previewed_ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    def opened(ctx: ToolContext, conversation: str, turn: int) -> str:
        ctx.received.add(_turn(turn))
        return f"TURN {turn} in full"

    monkeypatch.setattr(loop, "read_turn", opened)
    model = ScriptedModel(
        [
            _reply(call("submit", "1", response="4,800.", cited=["c1#15"])),
            _reply(call("read_turn", "2", conversation="c1", turn=15)),
            _reply(call("submit", "3", response="4,800.", cited=["c1#15"])),
        ]
    )

    result = loop.run_episode(model, previewed_ctx, "what cap did we agree?")

    observations = [t["content"] for t in result.trajectory if t["role"] == "tool"]
    assert observations[0].startswith("Not accepted. You cite c1#15")
    assert result.reason == "submitted"
    assert previewed_ctx.citations.read == ("c1#15",)


@pytest.mark.usefixtures("read_first")
def test_a_turn_refusal_reads_as_it_was_measured(
    previewed_ctx: ToolContext,
) -> None:
    refused, _ = loop.submit(previewed_ctx, "", response="4,800.", cited=["c1#15"])

    assert refused == (
        "Not accepted. You cite c1#15 without having read the whole turn. "
        "Read each with read_turn, or take it out of cited, then submit again."
    )


@pytest.mark.usefixtures("read_first")
def test_a_citation_naming_no_turn_is_told_the_format_not_sent_to_read(
    previewed_ctx: ToolContext,
) -> None:
    """read_turn cannot open "conversation#29"; the way out is the format."""
    refused, _ = loop.submit(
        previewed_ctx, "", response="4,800.", cited=["conversation#29", "c1#15"]
    )

    previewed, unshown = refused.split(". 'conversation#29'")

    assert "You cite c1#15 without having read the whole turn" in previewed
    assert unshown.startswith(" names no turn you were shown")
    assert "as in 7#29" in unshown


@pytest.mark.usefixtures("read_first")
def test_a_citation_sent_as_one_string_is_one_citation(
    previewed_ctx: ToolContext,
) -> None:
    observation, submission = loop.submit(
        previewed_ctx, "", response="4,800.", cited="c1#14"
    )

    assert observation == "Accepted."
    assert submission is not None
    assert previewed_ctx.citations.cited == ("c1#14",)
    assert previewed_ctx.citations.read == ("c1#14",)


@pytest.mark.usefixtures("read_first")
def test_an_answer_resubmitted_citing_nothing_keeps_no_record_of_the_refused_one(
    previewed_ctx: ToolContext,
) -> None:
    """The record is the standing submission's; what was refused stays only
    in the refusal history."""
    loop.submit(previewed_ctx, "", response="4,800.", cited=["c1#15"])

    observation, submission = loop.submit(previewed_ctx, "", response="4,800.")

    assert observation == "Accepted."
    assert submission is not None
    assert previewed_ctx.citations is None
    assert previewed_ctx.unread_refused == ("c1#15",)


def test_with_the_record_off_a_citation_sent_anyway_is_neither_kept_nor_refused(
    previewed_ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_CITATIONS", "false")

    observation, _ = loop.submit(previewed_ctx, "", response="4,800.", cited=["c1#15"])

    assert observation == "Accepted."
    assert previewed_ctx.citations is None
    assert previewed_ctx.unread_refused == ()


@pytest.mark.usefixtures("read_first")
def test_a_sql_episode_ignores_a_citation_it_was_not_offered(
    ctx: ToolContext,
) -> None:
    """The same submission without it is the comparison, whatever that does."""
    plain, _ = loop.submit(ctx, "SELECT name FROM customers")

    observation, _ = loop.submit(ctx, "SELECT name FROM customers", cited=["c1#15"])

    assert observation == plain
    assert ctx.citations is None
    assert ctx.unread_refused == ()


@pytest.mark.usefixtures("citations_on")
def test_with_the_read_first_switch_off_nothing_cited_is_refused(
    previewed_ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_CITATIONS_READ", "false")

    observation, _ = loop.submit(previewed_ctx, "", response="4,800.", cited=["c1#15"])

    assert observation == "Accepted."
    assert previewed_ctx.unread_refused == ()


def test_the_read_first_switch_needs_the_record(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_CITATIONS_READ", "true")
    monkeypatch.setenv("TEXT_TO_SQL_REACT_CITATIONS", "false")

    assert config.citations_read_first() is False


def test_the_read_first_switch_is_on_unless_a_run_turns_it_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TEXT_TO_SQL_REACT_CITATIONS", raising=False)
    monkeypatch.delenv("TEXT_TO_SQL_REACT_CITATIONS_READ", raising=False)
    assert config.citations_read_first() is True

    monkeypatch.setenv("TEXT_TO_SQL_REACT_CITATIONS_READ", "false")
    assert config.citations_read_first() is False


def _asker(answers: list[str], asked: list[str]) -> Callable[[str], str]:
    def ask_user(question: str) -> str:
        asked.append(question)
        return answers.pop(0)

    return ask_user


@pytest.fixture
def ask_user_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_ASK_USER", "true")


@pytest.mark.usefixtures("ask_user_on")
def test_ask_user_is_offered_when_the_caller_can_ask_and_its_reply_reaches_the_model(
    ctx: ToolContext,
) -> None:
    asked: list[str] = []
    ctx.ask_user = _asker(["The active ones."], asked)
    model = ScriptedModel(
        [
            _reply(call("ask_user", "1", question="Which customers count?")),
            _reply(call("submit", "2", sql=FINAL_SQL, response="x")),
        ]
    )

    result = loop.run_episode(model, ctx, "q")

    assert result.reason == "submitted"
    assert result.tool_calls == 2
    assert asked == ["Which customers count?"]
    sql_tools = [t["function"]["name"] for t in prompts.tools_for(EpisodeMode.SQL)]
    assert model.bound_tool_names[0] == [*sql_tools, "ask_user"]
    tool_results = [m.content for m in model.seen[1] if isinstance(m, ToolMessage)]
    assert tool_results == ["The active ones."]


def test_an_episode_with_no_one_to_ask_does_not_offer_ask_user(
    ctx: ToolContext,
) -> None:
    model = ScriptedModel(
        [
            _reply(call("ask_user", "1", question="Which customers count?")),
            _reply(call("submit", "2", sql=FINAL_SQL, response="x")),
        ]
    )

    result = loop.run_episode(model, ctx, "q")

    assert "ask_user" not in model.bound_tool_names[0]
    observations = [t["content"] for t in result.trajectory if t["role"] == "tool"]
    assert observations[0].startswith("Unknown tool 'ask_user'")
    assert result.reason == "submitted"


def test_ask_user_is_not_offered_when_the_flag_is_off(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TEXT_TO_SQL_REACT_ASK_USER", raising=False)
    asked: list[str] = []
    ctx.ask_user = _asker(["The active ones."], asked)
    model = ScriptedModel(
        [
            _reply(call("ask_user", "1", question="Which customers count?")),
            _reply(call("submit", "2", sql=FINAL_SQL, response="x")),
        ]
    )

    result = loop.run_episode(model, ctx, "q")

    assert "ask_user" not in model.bound_tool_names[0]
    assert asked == []
    observations = [t["content"] for t in result.trajectory if t["role"] == "tool"]
    assert observations[0].startswith("Unknown tool 'ask_user'")
    assert result.reason == "submitted"


@pytest.mark.usefixtures("ask_user_on")
def test_the_last_turn_does_not_offer_ask_user(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_TOOL_CALLS", "1")
    asked: list[str] = []
    ctx.ask_user = _asker(["Active.", "All."], asked)
    model = ScriptedModel(
        [
            _reply(call("ask_user", "1", question="Which customers?")),
            _reply(call("ask_user", "2", question="And which orders?")),
        ]
    )

    result = loop.run_episode(model, ctx, "q")

    assert model.bound_tool_names[-1] == ["submit"]
    assert asked == ["Which customers?"]
    observations = [t["content"] for t in result.trajectory if t["role"] == "tool"]
    assert observations[1] == prompts.out_of_calls_for(EpisodeMode.SQL)
    assert result.reason == "budget_exhausted"


@pytest.mark.usefixtures("ask_user_on")
def test_the_turns_after_the_queries_run_out_do_not_offer_ask_user(
    ctx: ToolContext,
) -> None:
    _one_query_budget(ctx)
    asked: list[str] = []
    ctx.ask_user = _asker([], asked)
    model = ScriptedModel(
        [
            _reply(call("run_sql", "1", sql="SELECT DISTINCT status FROM customers")),
            _reply(call("ask_user", "2", question="Which customers?")),
            _reply(call("submit", "3", sql=FINAL_SQL, response="x")),
        ]
    )

    result = loop.run_episode(model, ctx, "q")

    assert "ask_user" in model.bound_tool_names[0]
    assert model.bound_tool_names[1] == ["submit"]
    assert asked == []
    assert result.reason == "submitted"


@pytest.mark.usefixtures("ask_user_on")
def test_a_failing_ask_user_and_wrong_arguments_are_observations(
    ctx: ToolContext,
) -> None:
    def ask_user(question: str) -> str:
        raise ConnectionError("the user is away")

    ctx.ask_user = ask_user
    model = ScriptedModel(
        [
            _reply(call("ask_user", "1", question="Which customers?")),
            _reply(call("ask_user", "2", wrong="argument")),
            _reply(call("submit", "3", sql=FINAL_SQL, response="x")),
        ]
    )

    result = loop.run_episode(model, ctx, "q")

    observations = [t["content"] for t in result.trajectory if t["role"] == "tool"]
    assert observations[0] == "ask_user failed: the user is away"
    assert observations[1].startswith("Wrong arguments for ask_user")
    assert result.reason == "submitted"
    assert result.tool_calls == 3


@pytest.mark.parametrize("mode", [EpisodeMode.PREDICT, EpisodeMode.AUTO])
def test_ask_user_is_offered_only_in_a_sql_episode(mode: EpisodeMode) -> None:
    # predict builds its input from the question alone, so a reply would not
    # reach the prediction.
    sql_tools = prompts.tools_for(EpisodeMode.SQL, ask_user=True)
    tools = prompts.tools_for(mode, ask_user=True)

    assert sql_tools[-1]["function"]["name"] == "ask_user"
    assert "ask_user" not in [t["function"]["name"] for t in tools]


@pytest.mark.usefixtures("ask_user_on")
def test_a_question_whose_call_failed_can_be_asked_again(ctx: ToolContext) -> None:
    asked: list[str] = []

    def ask_user(question: str) -> str:
        asked.append(question)
        if len(asked) == 1:
            raise ConnectionError("the user is away")
        return "The active ones."

    ctx.ask_user = ask_user
    model = ScriptedModel(
        [
            _reply(call("ask_user", "1", question="Which customers?")),
            _reply(call("ask_user", "2", question="Which customers?")),
            _reply(call("submit", "3", sql=FINAL_SQL, response="x")),
        ]
    )

    result = loop.run_episode(model, ctx, "q")

    observations = [t["content"] for t in result.trajectory if t["role"] == "tool"]
    assert observations[:2] == ["ask_user failed: the user is away", "The active ones."]
    assert asked == ["Which customers?", "Which customers?"]
    assert result.tool_calls == 3


@pytest.mark.usefixtures("ask_user_on")
def test_a_question_the_user_answered_is_not_asked_again(ctx: ToolContext) -> None:
    asked: list[str] = []
    ctx.ask_user = _asker(["The active ones.", "All of them."], asked)
    model = ScriptedModel(
        [
            _reply(call("ask_user", "1", question="Which customers?")),
            _reply(call("ask_user", "2", question="Which customers?")),
            _reply(call("submit", "3", sql=FINAL_SQL, response="x")),
        ]
    )

    result = loop.run_episode(model, ctx, "q")

    observations = [t["content"] for t in result.trajectory if t["role"] == "tool"]
    assert observations[1].startswith("You already made this exact call")
    assert asked == ["Which customers?"]
    assert result.tool_calls == 3


def test_the_briefing_adds_two_blocks_and_changes_nothing_else() -> None:
    # The subjects line is spliced into a tool list rather than appended to
    # the prompt, which means editing a string every episode in the product
    # already depends on. Every prompt the briefing does not apply to has to
    # come out exactly as before, and the ones it does apply to have to differ
    # only by the blocks it adds -- not by a rewrapped line somewhere else.
    for mode in (EpisodeMode.SQL, EpisodeMode.AUTO, EpisodeMode.PREDICT):
        for calc, info, conv in itertools.product([False, True], repeat=3):
            flags = {
                "calculation_answers": calc,
                "information_answers": info,
                "conversation_answers": conv,
            }
            off = prompts.system_prompt_for(mode, "mysql", **flags)
            on = prompts.system_prompt_for(
                mode, "mysql", conversation_briefing=True, **flags
            )
            if mode == EpisodeMode.PREDICT or not conv:
                assert on == off
                continue
            assert "list_subjects" in on and "list_subjects" not in off
            stripped = on.replace(prompts._SUBJECTS_LINE, "", 1).replace(
                f"\n\n{prompts._CONVERSATION_READING}", "", 1
            )
            assert stripped == off


def test_nothing_outside_a_briefed_conversation_episode_sees_the_tool() -> None:
    for mode in (EpisodeMode.SQL, EpisodeMode.AUTO, EpisodeMode.PREDICT):
        for calc, info, conv in itertools.product([False, True], repeat=3):
            for last_turn in (False, True):
                tools = prompts.tools_for(
                    mode,
                    last_turn=last_turn,
                    calculation_answers=calc,
                    information_answers=info,
                    conversation_answers=conv,
                )
                assert "list_subjects" not in [t["function"]["name"] for t in tools]


def test_the_subjects_tool_is_offered_only_where_conversations_are_searchable() -> None:
    def names(**flags: bool) -> list[str]:
        return [
            t["function"]["name"] for t in prompts.tools_for(EpisodeMode.SQL, **flags)
        ]

    assert "list_subjects" not in names(conversation_briefing=True)
    assert "list_subjects" not in names(conversation_answers=True)
    assert "list_subjects" in names(
        conversation_answers=True, conversation_briefing=True
    )
    # Nothing to list is still nothing to say: a listing cannot end an episode.
    assert "list_subjects" not in names(
        conversation_answers=True, conversation_briefing=True, last_turn=True
    )


def test_the_subjects_tool_lists_the_graph_and_is_not_evidence(
    conversation_ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Names are the index, not the content. An answer recited from them would
    # be a reader quoting headings, which submit's evidence rule refuses.
    monkeypatch.setattr(
        loop, "inventory_listing", lambda *_, **__: "Account lockout, Redis"
    )
    conversation_ctx.database_name = "beam"

    observation = loop._subjects(conversation_ctx)

    assert observation == "Account lockout, Redis"
    assert conversation_ctx.conversation_retrieved is False
    refused, submission = loop.submit(conversation_ctx, "", response="Account lockout.")
    assert submission is None
    assert "past conversations (purpose=conversation)" in refused


_REQUEST = "Crystal wants dates always formatted as MM/DD/YYYY. (turn 84)"


def _with_requests(monkeypatch: pytest.MonkeyPatch, *, enabled: bool) -> None:
    monkeypatch.setattr(
        loop, "is_conversation_standing_requests_enabled", lambda: enabled
    )
    monkeypatch.setattr(
        loop,
        "standing_requests_section",
        lambda _db, heading, _limit, *, owner: f"{heading}\n- {_REQUEST}",
    )


def test_standing_requests_reach_the_system_prompt(
    conversation_ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A request about how to answer shares no words with the question it
    # governs, so it has to be in front of the model rather than behind a search.
    _with_requests(monkeypatch, enabled=True)
    conversation_ctx.database_name = "beam"
    model = ScriptedModel([_reply(call("submit", "1", sql="", response="x"))])

    loop.run_episode(model, conversation_ctx, "When is my meeting?")

    system = model.seen[0][0].content
    assert f"{prompts.STANDING_REQUESTS_HEADING}\n- {_REQUEST}" in system


def test_standing_requests_stay_out_when_the_flag_is_off(
    conversation_ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    _with_requests(monkeypatch, enabled=False)
    conversation_ctx.database_name = "beam"
    model = ScriptedModel([_reply(call("submit", "1", sql="", response="x"))])

    loop.run_episode(model, conversation_ctx, "When is my meeting?")

    assert _REQUEST not in model.seen[0][0].content


def test_standing_requests_stay_out_without_conversation_answers(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    _with_requests(monkeypatch, enabled=True)
    ctx.database_name = "beam"
    model = ScriptedModel([_reply(call("submit", "1", sql=FINAL_SQL, response="x"))])

    loop.run_episode(model, ctx, "q")

    assert _REQUEST not in model.seen[0][0].content


def test_the_subjects_tool_is_refused_while_a_cutoff_holds(
    conversation_ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The list spans every turn, so under a cutoff it would name subjects
    # first raised after the date the user excluded.
    monkeypatch.setattr(
        loop, "inventory_listing", lambda *_, **__: "Account lockout, Redis"
    )
    conversation_ctx.database_name = "beam"
    conversation_ctx.recorded_cutoff = RecordedCutoff(date(2024, 5, 19), inclusive=True)

    observation = loop._subjects(conversation_ctx)

    assert observation.startswith("Not available while this question is limited")
    assert "Redis" not in observation


def test_the_outline_is_offered_beside_the_subjects() -> None:
    def names(**flags: bool) -> list[str]:
        return [
            t["function"]["name"] for t in prompts.tools_for(EpisodeMode.SQL, **flags)
        ]

    assert "outline_conversations" not in names(conversation_answers=True)
    assert "outline_conversations" in names(
        conversation_answers=True, conversation_briefing=True
    )
    assert "outline_conversations" not in names(
        conversation_answers=True, conversation_briefing=True, last_turn=True
    )


def test_the_outline_is_not_evidence_and_is_refused_under_a_cutoff(
    conversation_ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        loop, "outline_listing", lambda *_, **__: "- turn 2: Flask backend"
    )
    conversation_ctx.database_name = "beam"

    assert loop._outline(conversation_ctx) == "- turn 2: Flask backend"
    assert conversation_ctx.conversation_retrieved is False

    conversation_ctx.recorded_cutoff = RecordedCutoff(date(2024, 5, 19), inclusive=True)
    observation = loop._outline(conversation_ctx)
    assert observation.startswith("Not available while this question is limited")
    assert "Flask" not in observation


def test_the_notes_are_offered_with_the_briefing() -> None:
    def names(**flags: bool) -> list[str]:
        return [
            t["function"]["name"] for t in prompts.tools_for(EpisodeMode.SQL, **flags)
        ]

    assert "read_session_notes" not in names(conversation_answers=True)
    assert "read_session_notes" in names(
        conversation_answers=True, conversation_briefing=True
    )


def test_notes_found_are_evidence_and_none_found_are_not(
    conversation_ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    conversation_ctx.database_name = "beam"
    monkeypatch.setattr(
        loop, "digest_listing", lambda *_, **__: "No notes are recorded."
    )
    loop._notes(conversation_ctx)
    assert conversation_ctx.conversation_retrieved is False

    monkeypatch.setattr(loop, "digest_listing", lambda *_, **__: "Error: end must")
    loop._notes(conversation_ctx, end="soon")
    assert conversation_ctx.conversation_retrieved is False

    headings = f"Notes on...\n\nTurns 0-9:\n\n{loop.HEADINGS_ONLY} to fit.]"
    monkeypatch.setattr(loop, "digest_listing", lambda *_, **__: headings)
    loop._notes(conversation_ctx)
    assert conversation_ctx.conversation_retrieved is False

    monkeypatch.setattr(
        loop, "digest_listing", lambda *_, **__: "[2] User chose Flask."
    )
    found = loop._notes(conversation_ctx)
    assert found.startswith("[2] User chose Flask.")
    assert found.endswith(loop._SUMMARY_FROM_NOTES)
    assert conversation_ctx.conversation_retrieved is True
    assert loop._SUMMARY_FROM_NOTES not in headings


def test_the_whole_notes_get_the_larger_limit_only_with_summary_coverage(
    conversation_ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    conversation_ctx.database_name = "beam"
    limits: list[int] = []
    monkeypatch.setattr(
        loop,
        "digest_listing",
        lambda _db, limit, **_: limits.append(limit) or "[2] Notes.",
    )
    monkeypatch.setattr(loop, "is_conversation_summary_coverage_enabled", lambda: True)
    loop._notes(conversation_ctx)
    loop._notes(conversation_ctx, start="2026-11-04")
    monkeypatch.setattr(loop, "is_conversation_summary_coverage_enabled", lambda: False)
    loop._notes(conversation_ctx)

    general = config.max_conversation_observation_chars()
    assert limits == [config.max_whole_notes_chars(), general, general]
    assert config.max_whole_notes_chars() > general


def test_the_dates_asked_for_reach_the_notes(
    conversation_ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    conversation_ctx.database_name = "slack"
    conversation_ctx.memory_owner = "u1"
    asked: dict[str, str] = {}
    monkeypatch.setattr(
        loop,
        "digest_listing",
        lambda *_, **range_: asked.update(range_) or "[670] Notes.",
    )

    loop._dispatch(
        conversation_ctx,
        prompts.ToolName.NOTES,
        {"start": "2026-11-04", "end": "2026-11-04"},
        [prompts.ToolName.NOTES],
    )

    assert asked == {"owner": "u1", "start": "2026-11-04", "end": "2026-11-04"}


@pytest.mark.parametrize(
    ("database_name", "chosen", "scope"),
    [("beam", True, "beam"), ("beam", False, None), ("", False, None)],
)
def test_the_overview_tools_read_the_memory_search_reads(
    conversation_ctx: ToolContext,
    monkeypatch: pytest.MonkeyPatch,
    database_name: str,
    chosen: bool,
    scope: str | None,
) -> None:
    # Unchosen, the episode's database is only the SQL default: a listing of
    # it alone would leave out memories the same episode's search reads.
    conversation_ctx.database_name = database_name
    conversation_ctx.database_chosen = chosen
    read: list[str | None] = []
    for listing in ("inventory_listing", "outline_listing", "digest_listing"):
        monkeypatch.setattr(
            loop, listing, lambda memory, *_, **__: read.append(memory) or "listed"
        )

    loop._subjects(conversation_ctx)
    loop._outline(conversation_ctx)
    loop._notes(conversation_ctx)

    assert read == [scope] * 3


def test_a_chosen_database_that_came_out_empty_lists_nothing(
    conversation_ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    conversation_ctx.database_name = ""
    conversation_ctx.database_chosen = True
    for listing in ("inventory_listing", "outline_listing", "digest_listing"):
        monkeypatch.setattr(loop, listing, lambda *_, **__: pytest.fail("listed"))

    for tool in (loop._subjects, loop._outline, loop._notes):
        assert tool(conversation_ctx).startswith("No database selected")


def test_a_chosen_database_that_came_out_empty_searches_and_reads_nothing(
    conversation_ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not "nothing was said": no memory was asked, so none can be reported on."""
    from auto_ontology.retrieval.text_to_sql.react import conversation as tools

    conversation_ctx.database_name = ""
    conversation_ctx.database_chosen = True
    for name in ("search_semantic", "resolve", "turn_anchors"):
        monkeypatch.setattr(tools, name, lambda *_, **__: pytest.fail(name))
    monkeypatch.setattr(loop, "turn_anchors", lambda *_, **__: pytest.fail("dates"))

    assert tools.conversation(conversation_ctx, "launch").startswith(
        "No database selected"
    )
    assert tools.read_turn(conversation_ctx, "launch_plan", 0).startswith(
        "No database selected"
    )
    refused = loop._set_cutoff(conversation_ctx, "conversation", "2026-01-01", None)
    assert refused is not None and refused.startswith("No database selected")
    assert not conversation_ctx.conversation_retrieved


def test_an_answer_in_words_is_not_capped_at_the_query_summary() -> None:
    words = prompts.SUBMIT_WITH_OPTIONAL_SQL_TOOL["function"]["parameters"][
        "properties"
    ]["response"]["description"]
    query = prompts.SUBMIT_TOOL["function"]["parameters"]["properties"]["response"][
        "description"
    ]

    assert "With sql empty: the answer itself, not a description" in words
    assert "only this field" in words
    assert "long" not in words
    assert query.startswith("Two to four")


def test_the_notes_are_refused_under_a_cutoff(
    conversation_ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        loop, "digest_listing", lambda *_, **__: "[2] User chose Flask."
    )
    conversation_ctx.database_name = "beam"
    conversation_ctx.recorded_cutoff = RecordedCutoff(date(2024, 5, 19), inclusive=True)

    observation = loop._notes(conversation_ctx)

    assert observation.startswith("Not available while this question is limited")
    assert conversation_ctx.conversation_retrieved is False


def test_an_unsettled_contradiction_asks_the_user_only_when_asked_to() -> None:
    def reading(**flags: bool) -> str:
        return prompts.no_sql_system_prompt(False, True, **flags)

    on = reading(conversation_briefing=True, contradiction_ask=True)

    assert "which statement is correct" in on
    assert "which statement is correct" not in reading(conversation_briefing=True)
    assert "which statement is correct" not in reading(contradiction_ask=True)
    # The rule sits inside the reading section, before its closing caveat.
    assert on.index("which statement is correct") < on.index("None of this changes")


def test_an_unrecorded_detail_is_answered_briefly_only_when_asked_to() -> None:
    def reading(**flags: bool) -> str:
        return prompts.no_sql_system_prompt(
            False, True, conversation_briefing=True, **flags
        )

    rule = "not state that detail itself, say first that it is not recorded"
    assert rule in reading(contradiction_ask=True)
    assert rule not in reading()


@pytest.mark.parametrize("enabled", [True, False])
def test_the_contradiction_ask_flag_reaches_the_system_prompt(
    conversation_ctx: ToolContext, monkeypatch: pytest.MonkeyPatch, enabled: bool
) -> None:
    monkeypatch.setattr(loop, "is_conversation_briefing_enabled", lambda: True)
    monkeypatch.setattr(
        loop, "is_conversation_contradiction_ask_enabled", lambda: enabled
    )
    conversation_ctx.calculation_answers = False
    model = ScriptedModel([_reply(call("submit", "1", sql="", response="x"))])

    loop.run_episode(model, conversation_ctx, "Have I ever used Excel?")

    system = model.seen[0][0].content
    assert ("which statement is correct" in system) is enabled


def test_the_answer_shape_rules_sit_beside_the_contradiction_ask() -> None:
    both = prompts.no_sql_system_prompt(
        False,
        True,
        conversation_briefing=True,
        contradiction_ask=True,
        answer_shape=True,
    )

    assert "which statement is correct" in both
    assert _SHAPE_RULE in both
    assert both.count("None of this changes") == 1


_DETAIL_RULE = "Write the answer out in full from what you found"


def test_the_answer_detail_rule_comes_only_when_asked_for() -> None:
    def reading(**flags: bool) -> str:
        return prompts.no_sql_system_prompt(False, True, **flags)

    on = reading(conversation_briefing=True, answer_shape=True, answer_detail=True)

    assert _DETAIL_RULE in on
    assert _SHAPE_RULE in on
    assert _DETAIL_RULE not in reading(conversation_briefing=True, answer_shape=True)
    assert _DETAIL_RULE not in reading(answer_detail=True)
    assert on.index(_DETAIL_RULE) < on.index("None of this changes")
    assert on.count("None of this changes") == 1


@pytest.mark.parametrize("enabled", [True, False])
def test_the_answer_detail_flag_reaches_the_system_prompt(
    conversation_ctx: ToolContext, monkeypatch: pytest.MonkeyPatch, enabled: bool
) -> None:
    monkeypatch.setattr(loop, "is_conversation_briefing_enabled", lambda: True)
    monkeypatch.setattr(loop, "is_conversation_answer_detail_enabled", lambda: enabled)
    conversation_ctx.calculation_answers = False
    model = ScriptedModel([_reply(call("submit", "1", sql="", response="x"))])

    loop.run_episode(model, conversation_ctx, "What did I decide about the budget?")

    assert (_DETAIL_RULE in model.seen[0][0].content) is enabled


def _detail_episode(
    conversation_ctx: ToolContext,
    monkeypatch: pytest.MonkeyPatch,
    enabled: bool,
    write_up: AIMessage | Exception,
) -> tuple[ScriptedModel, loop.EpisodeResult]:
    monkeypatch.setattr(loop, "is_conversation_briefing_enabled", lambda: True)
    monkeypatch.setattr(loop, "is_conversation_answer_detail_enabled", lambda: enabled)
    monkeypatch.setattr(
        loop, "write_up_turns", lambda _ctx, _q: '<turn n="3">MORE</turn>'
    )
    conversation_ctx.calculation_answers = False
    model = ScriptedModel(
        [
            _reply(call("retrieve", "1", query="budget", purpose="conversation")),
            _reply(call("submit", "2", sql="", response="Short answer.")),
            write_up,
        ]
    )
    result = loop.run_episode(
        model, conversation_ctx, "What did I decide about the budget?"
    )
    return model, result


def test_the_answer_detail_flag_writes_the_answer_up_in_a_call_of_its_own(
    conversation_ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    model, result = _detail_episode(
        conversation_ctx, monkeypatch, True, AIMessage(content="The full answer.")
    )

    assert result.reason == "submitted"
    assert result.submission is not None
    assert result.submission.response == "The full answer."
    request = model.seen[2][-1].content
    assert "<submitted>\nShort answer.\n</submitted>" in request
    assert prompts.WRITE_UP_TURNS_HEADING + '<turn n="3">MORE</turn>' in request
    assert model.seen[2][0].content == model.seen[0][0].content


def test_a_failed_write_up_search_still_writes_from_the_episode(
    conversation_ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(_ctx: ToolContext, _q: str) -> str:
        raise RuntimeError("vdb down")

    monkeypatch.setattr(loop, "is_conversation_briefing_enabled", lambda: True)
    monkeypatch.setattr(loop, "is_conversation_answer_detail_enabled", lambda: True)
    monkeypatch.setattr(loop, "write_up_turns", broken)
    conversation_ctx.calculation_answers = False
    model = ScriptedModel(
        [
            _reply(call("retrieve", "1", query="budget", purpose="conversation")),
            _reply(call("submit", "2", sql="", response="Short answer.")),
            AIMessage(content="The full answer."),
        ]
    )

    result = loop.run_episode(model, conversation_ctx, "What did I decide?")

    assert result.submission is not None
    assert result.submission.response == "The full answer."
    assert prompts.WRITE_UP_TURNS_HEADING not in model.seen[2][-1].content


def test_without_the_answer_detail_flag_the_submitted_answer_stands(
    conversation_ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    model, result = _detail_episode(
        conversation_ctx, monkeypatch, False, AIMessage(content="The full answer.")
    )

    assert result.submission is not None
    assert result.submission.response == "Short answer."
    assert len(model.seen) == 2


@pytest.mark.parametrize("write_up", [RuntimeError("down"), AIMessage(content="  ")])
def test_a_failed_write_up_keeps_the_submitted_answer(
    conversation_ctx: ToolContext,
    monkeypatch: pytest.MonkeyPatch,
    write_up: AIMessage | Exception,
) -> None:
    monkeypatch.setattr(config, "model_retries", lambda: 1)
    _, result = _detail_episode(conversation_ctx, monkeypatch, True, write_up)

    assert result.submission is not None
    assert result.submission.response == "Short answer."
