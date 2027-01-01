# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An episode whose caller grades every submission and charges for asking."""

import pytest
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage

from auto_ontology.retrieval.text_to_sql.react import loop, prompts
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


class Grader:
    """Grades each submission from a script of outcomes, recording the SQL."""

    def __init__(self, outcomes: list[SubmitOutcome]):
        self.outcomes = list(outcomes)
        self.graded: list[str] = []

    def __call__(self, submission: loop.Submission) -> SubmitOutcome:
        self.graded.append(submission.sql)
        return self.outcomes.pop(0)


@pytest.fixture
def ctx(monkeypatch: pytest.MonkeyPatch) -> ToolContext:
    # Keep the local result checks out of the way: these tests are about what
    # happens after a submission is accepted.
    monkeypatch.setenv("TEXT_TO_SQL_REACT_EMPTY_RESULT_CHECK", "false")
    monkeypatch.setenv("TEXT_TO_SQL_REACT_REQUIREMENTS_CHECK", "false")
    catalog = FakeCatalog(SHOP_CATALOG)
    monkeypatch.setattr(run_sql_module, "catalog_for", lambda *_: catalog)
    monkeypatch.setattr(
        loop, "retrieve", lambda _ctx, query, kinds=None: f"TABLE orders ({query})"
    )
    monkeypatch.setattr(
        loop, "information", lambda _ctx, query, kinds=None: f"TERM {query}"
    )
    return show_shop_tables(ToolContext(connectors=[SQLiteConnector(SHOP_SCRIPT)]))


def _reply(*calls: dict) -> AIMessage:
    return AIMessage(content="", tool_calls=list(calls))


def _observations(result: loop.EpisodeResult) -> list[str]:
    return [t["content"] for t in result.trajectory if t["role"] == "tool"]


def test_a_wrong_submission_continues_the_same_conversation(ctx: ToolContext) -> None:
    grader = Grader(
        [
            SubmitOutcome(SubmitStatus.FAILED, "Wrong: the totals differ."),
            SubmitOutcome(SubmitStatus.PASSED, "Correct."),
        ]
    )
    ctx.submit_sql = grader
    model = ScriptedModel(
        [
            _reply(call("submit", "1", sql=WRONG_SQL, response="x")),
            _reply(call("submit", "2", sql=RIGHT_SQL, response="x")),
        ]
    )

    result = loop.run_episode(model, ctx, "Revenue of active customers?")

    assert result.reason == "submitted"
    assert result.submission is not None and result.submission.sql == RIGHT_SQL
    assert grader.graded == [WRONG_SQL, RIGHT_SQL]
    # The second turn saw the first attempt and its feedback, not a fresh start.
    second_turn = model.seen[1]
    assert any(
        isinstance(m, ToolMessage) and m.content.startswith("Wrong: the totals differ.")
        for m in second_turn
    )


def test_a_graded_submission_is_not_run_before_the_grader_runs_it(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    connector = ctx.connectors[0]
    ran: list[str] = []
    execute = connector.execute
    monkeypatch.setattr(
        connector, "execute", lambda sql, *a, **k: ran.append(sql) or execute(sql)
    )
    grader = Grader(
        [
            SubmitOutcome(SubmitStatus.FAILED, "Wrong."),
            SubmitOutcome(SubmitStatus.PASSED),
        ]
    )
    ctx.submit_sql = grader
    model = ScriptedModel(
        [
            _reply(call("submit", "1", sql=WRONG_SQL, response="x")),
            _reply(call("run_sql", "2", sql=RIGHT_SQL)),
            _reply(call("submit", "3", sql=RIGHT_SQL, response="x")),
        ]
    )

    result = loop.run_episode(model, ctx, "q")

    assert _observations(result)[0].startswith("Wrong.")
    assert grader.graded == [WRONG_SQL, RIGHT_SQL]
    # Only the model's own run_sql reached the database; the submit of the same
    # SQL took its result.
    assert ran == [RIGHT_SQL]
    assert result.submission is not None
    assert result.submission.db_response.result


def test_a_wrong_grade_sends_the_model_to_the_user_before_the_next_guess(
    ctx: ToolContext,
) -> None:
    affordable = {"ask": True}
    ctx.ask_user = lambda q: "Net of discount, active customers only."
    ctx.can_ask = lambda: affordable["ask"]
    grader = Grader(
        [
            SubmitOutcome(SubmitStatus.FAILED, "Wrong."),
            SubmitOutcome(SubmitStatus.FAILED, "Wrong."),
            SubmitOutcome(SubmitStatus.PASSED, "Correct."),
        ]
    )
    ctx.submit_sql = grader
    variant = "SELECT SUM(amount - discount) FROM orders"
    model = ScriptedModel(
        [
            _reply(call("submit", "1", sql=WRONG_SQL, response="x")),
            _reply(call("submit", "2", sql=variant, response="x")),
            _reply(call("ask_user", "3", question="Gross or net, and whose orders?")),
            _reply(call("submit", "4", sql=variant, response="x")),
            _reply(call("submit", "5", sql=RIGHT_SQL, response="x")),
        ]
    )
    ctx.cost_status = lambda: affordable.update(ask=len(grader.graded) < 2) or None

    result = loop.run_episode(model, ctx, "Revenue of active customers?")

    observations = _observations(result)
    assert observations[1].startswith("Not submitted: the last submission was graded")
    # The second wrong grade came once a question could no longer be paid for,
    # so the next query went straight to the grader.
    assert grader.graded == [WRONG_SQL, variant, RIGHT_SQL]
    assert result.reason == "submitted"


def test_the_caller_can_hold_a_submission_back_without_grading_it(
    ctx: ToolContext,
) -> None:
    held = {"left": 1}

    def refusal() -> str | None:
        if held["left"]:
            held["left"] -= 1
            return "Not submitted: ask first."
        return None

    ctx.submit_refusal = refusal
    grader = Grader([SubmitOutcome(SubmitStatus.PASSED, "Correct.")])
    ctx.submit_sql = grader
    model = ScriptedModel(
        [
            _reply(call("submit", "1", sql=RIGHT_SQL, response="x")),
            _reply(call("submit", "2", sql=RIGHT_SQL, response="x")),
        ]
    )

    result = loop.run_episode(model, ctx, "q")

    assert _observations(result)[0] == "Not submitted: ask first."
    assert grader.graded == [RIGHT_SQL]
    assert result.reason == "submitted"


def test_a_query_graded_wrong_is_not_sent_again(ctx: ToolContext) -> None:
    grader = Grader(
        [
            SubmitOutcome(SubmitStatus.FAILED, "Wrong."),
            SubmitOutcome(SubmitStatus.PASSED, "Correct."),
        ]
    )
    ctx.submit_sql = grader
    model = ScriptedModel(
        [
            _reply(call("submit", "1", sql=WRONG_SQL, response="x")),
            _reply(call("submit", "2", sql=WRONG_SQL, response="again")),
            _reply(call("submit", "3", sql=RIGHT_SQL, response="x")),
        ]
    )

    result = loop.run_episode(model, ctx, "q")

    assert grader.graded == [WRONG_SQL, RIGHT_SQL]
    assert _observations(result)[1].startswith("Not submitted: this exact query")


def test_a_phase_one_pass_hands_over_the_follow_up_and_resets_the_question(
    ctx: ToolContext,
) -> None:
    grader = Grader(
        [
            SubmitOutcome(
                SubmitStatus.PHASE1_PASSED,
                "Correct.",
                follow_up="How many active customers are there?",
            ),
            SubmitOutcome(SubmitStatus.PASSED, "Correct."),
        ]
    )
    ctx.submit_sql = grader
    ctx.requirements = ["stale"]
    model = ScriptedModel(
        [
            _reply(call("submit", "1", sql=RIGHT_SQL, response="x")),
            _reply(call("submit", "2", sql=FOLLOW_UP_SQL, response="x")),
        ]
    )

    result = loop.run_episode(model, ctx, "Revenue of active customers?")

    assert result.submission is not None and result.submission.sql == FOLLOW_UP_SQL
    assert _observations(result)[0].startswith(
        "Correct.\n\nFOLLOW-UP QUESTION\nHow many active customers are there?"
    )
    assert ctx.question == "How many active customers are there?"
    assert ctx.follow_ups == 1


def test_a_final_run_sql_answer_is_graded_like_a_submit(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_SUBMIT_TOOL", "false")
    grader = Grader(
        [
            SubmitOutcome(SubmitStatus.FAILED, "Wrong."),
            SubmitOutcome(SubmitStatus.PASSED, "Correct."),
        ]
    )
    ctx.submit_sql = grader
    model = ScriptedModel(
        [
            _reply(call("run_sql", "1", sql=WRONG_SQL, final=True)),
            _reply(call("run_sql", "2", sql=RIGHT_SQL, final=True)),
        ]
    )

    result = loop.run_episode(model, ctx, "q")

    assert grader.graded == [WRONG_SQL, RIGHT_SQL]
    assert _observations(result)[0].startswith("Wrong.")
    assert result.submission is not None and result.submission.sql == RIGHT_SQL


def test_ask_user_stays_offered_when_the_queries_run_out(ctx: ToolContext) -> None:
    ctx.can_run_queries = lambda: False
    asked: list[str] = []
    ctx.ask_user = lambda q: asked.append(q) or "Net of discount."
    grader = Grader(
        [
            SubmitOutcome(SubmitStatus.FAILED, "Wrong."),
            SubmitOutcome(SubmitStatus.PASSED, "Correct."),
        ]
    )
    ctx.submit_sql = grader
    model = ScriptedModel(
        [
            _reply(call("submit", "1", sql=WRONG_SQL, response="x")),
            _reply(call("ask_user", "2", question="Gross or net?")),
            _reply(call("submit", "3", sql=RIGHT_SQL, response="x")),
        ]
    )

    result = loop.run_episode(model, ctx, "q")

    assert all("ask_user" in names for names in model.bound_tool_names)
    assert all("retrieve" in names for names in model.bound_tool_names)
    assert not any("run_sql" in names for names in model.bound_tool_names)
    assert asked == ["Gross or net?"]
    assert grader.graded == [WRONG_SQL, RIGHT_SQL]
    assert result.reason == "submitted"


def test_a_resubmission_is_graded_when_ask_user_is_not_offered(
    ctx: ToolContext,
) -> None:
    grader = Grader(
        [
            SubmitOutcome(SubmitStatus.FAILED, "Wrong."),
            SubmitOutcome(SubmitStatus.PASSED, "Correct."),
        ]
    )
    ctx.submit_sql = grader
    model = ScriptedModel(
        [
            _reply(call("submit", "1", sql=WRONG_SQL, response="x")),
            _reply(call("submit", "2", sql=RIGHT_SQL, response="x")),
        ]
    )

    result = loop.run_episode(model, ctx, "q")

    assert grader.graded == [WRONG_SQL, RIGHT_SQL]
    assert result.reason == "submitted"


def _stuck_after_one_query(ctx: ToolContext, sql: str) -> list[AIMessage]:
    ctx.can_run_queries = lambda: ctx.sql_runs < 1
    return [_reply(call("run_sql", "1", sql=sql)), AIMessage(content="Stuck.")]


def test_a_draft_the_caller_holds_back_is_not_graded(ctx: ToolContext) -> None:
    grader = Grader([SubmitOutcome(SubmitStatus.PASSED, "Correct.")])
    ctx.submit_sql = grader
    ctx.submit_refusal = lambda: "Not submitted: ask first."
    model = ScriptedModel(_stuck_after_one_query(ctx, RIGHT_SQL))

    result = loop.run_episode(model, ctx, "q")

    assert grader.graded == []
    assert result.submission is None
    drafts = [t for t in result.trajectory if t["role"] == "draft_submission"]
    assert drafts[0]["content"] == "Not submitted: ask first."


def test_a_grader_that_raises_on_the_draft_ends_the_episode_once(
    ctx: ToolContext,
) -> None:
    calls: list[str] = []

    def grader(submission: loop.Submission) -> SubmitOutcome:
        calls.append(submission.sql)
        raise ConnectionError("grader is down")

    ctx.submit_sql = grader
    model = ScriptedModel(_stuck_after_one_query(ctx, RIGHT_SQL))

    result = loop.run_episode(model, ctx, "q")

    assert calls == [RIGHT_SQL]
    assert result.reason == "grader_error"
    assert result.submission is not None and result.submission.sql == RIGHT_SQL
    assert result.trajectory[-1] == {
        "role": "error",
        "content": "grader failed: grader is down",
    }


def test_a_draft_graded_wrong_is_not_sent_again(ctx: ToolContext) -> None:
    grader = Grader([SubmitOutcome(SubmitStatus.FAILED, "Wrong.")])
    ctx.submit_sql = grader
    ctx.can_run_queries = lambda: ctx.sql_runs < 1
    model = ScriptedModel(
        [
            _reply(call("submit", "1", sql=WRONG_SQL, response="x")),
            AIMessage(content="Stuck."),
        ]
    )

    result = loop.run_episode(model, ctx, "q")

    assert grader.graded == [WRONG_SQL]
    assert result.submission is None


def test_a_draft_that_passes_phase_one_goes_on_to_the_follow_up(
    ctx: ToolContext,
) -> None:
    grader = Grader(
        [
            SubmitOutcome(
                SubmitStatus.PHASE1_PASSED,
                "Correct.",
                follow_up="How many active customers are there?",
            ),
            SubmitOutcome(SubmitStatus.PASSED, "Correct."),
        ]
    )
    ctx.submit_sql = grader
    model = ScriptedModel(
        [
            *_stuck_after_one_query(ctx, RIGHT_SQL),
            *[AIMessage(content="Stuck.")] * loop._MAX_CONSECUTIVE_NUDGES,
            _reply(call("submit", "2", sql=FOLLOW_UP_SQL, response="x")),
        ]
    )

    result = loop.run_episode(model, ctx, "Revenue of active customers?")

    assert grader.graded == [RIGHT_SQL, FOLLOW_UP_SQL]
    assert result.reason == "submitted"
    assert result.submission is not None and result.submission.sql == FOLLOW_UP_SQL
    assert "FOLLOW-UP QUESTION\nHow many active customers are there?" in (
        model.seen[-1][-1].content
    )


def test_a_phase_one_pass_without_a_follow_up_ends_the_episode(
    ctx: ToolContext,
) -> None:
    ctx.submit_sql = Grader(
        [SubmitOutcome(SubmitStatus.PHASE1_PASSED, "Correct.", follow_up="  ")]
    )
    model = ScriptedModel([_reply(call("submit", "1", sql=RIGHT_SQL, response="x"))])

    result = loop.run_episode(model, ctx, "Revenue of active customers?")

    assert result.reason == "submitted"
    assert result.submission is not None and result.submission.sql == RIGHT_SQL
    assert ctx.follow_ups == 0
    assert "FOLLOW-UP QUESTION" not in _observations(result)[0]


def test_unaffordable_ends_the_episode_with_the_submission(ctx: ToolContext) -> None:
    ctx.submit_sql = Grader([SubmitOutcome(SubmitStatus.UNAFFORDABLE, "Out of coins.")])
    model = ScriptedModel([_reply(call("submit", "1", sql=RIGHT_SQL, response="x"))])

    result = loop.run_episode(model, ctx, "q")

    assert result.reason == "submitted"
    assert result.submission is not None


def test_ask_user_leaves_the_tools_once_the_caller_cannot_pay_for_it(
    ctx: ToolContext,
) -> None:
    asks_left = [1]

    def ask(question: str) -> str:
        asks_left[0] -= 1
        return "The active ones."

    ctx.ask_user = ask
    ctx.can_ask = lambda: asks_left[0] > 0
    ctx.submit_sql = Grader([SubmitOutcome(SubmitStatus.PASSED)])
    model = ScriptedModel(
        [
            _reply(call("ask_user", "1", question="Which customers?")),
            _reply(call("ask_user", "2", question="Which period?")),
            _reply(call("submit", "3", sql=RIGHT_SQL, response="x")),
        ]
    )

    result = loop.run_episode(model, ctx, "q")

    assert "ask_user" in model.bound_tool_names[0]
    assert "ask_user" not in model.bound_tool_names[1]
    assert _observations(result)[1].startswith("Unknown tool 'ask_user'")


def test_only_graded_questions_request_a_decision_label() -> None:
    for graded in (True, False):
        tools = prompts.tools_for(prompts.EpisodeMode.SQL, ask_user=True, graded=graded)
        ask = next(t["function"] for t in tools if t["function"]["name"] == "ask_user")
        assert ("decision" in ask["parameters"]["properties"]) is graded
        assert ("decision" in ask["parameters"]["required"]) is graded


def test_a_paraphrase_of_the_same_choice_does_not_spend_another_ask(
    ctx: ToolContext,
) -> None:
    asked: list[str] = []
    unclear = "I'm not sure I understand your question."
    replies = iter([unclear, "Yes, deduct each discount once."])
    ctx.ask_user = lambda q: asked.append(q) or next(replies)
    ctx.submit_sql = Grader([SubmitOutcome(SubmitStatus.PASSED)])
    first = "Should reportable revenue be gross or net?"
    reworded = "Which should I report, gross revenue or net revenue?"
    concrete = "If an order is 100 with a discount of 5, do I report 95?"
    model = ScriptedModel(
        [
            _reply(call("ask_user", "1", question=first, decision="gross or net")),
            _reply(call("ask_user", "2", question=reworded, decision="Gross or net ")),
            _reply(call("ask_user", "3", question=first)),
            _reply(
                call("ask_user", "4", question=concrete, decision="discount example")
            ),
            _reply(call("submit", "5", sql=RIGHT_SQL)),
        ]
    )

    result = loop.run_episode(model, ctx, "What is reportable revenue?")

    assert result.reason == "submitted"
    assert result.tool_calls == 5
    assert asked == [first, concrete]
    observations = _observations(result)
    assert observations[0] == unclear
    assert observations[1].startswith("Not asked: this decision")
    assert observations[2] == loop._REPEATED_CALL
    assert observations[3] == "Yes, deduct each discount once."


def test_a_failed_ask_and_a_new_grade_allow_the_decision_to_be_revisited(
    ctx: ToolContext,
) -> None:
    asked: list[str] = []

    def ask(question: str) -> str:
        asked.append(question)
        if len(asked) == 1:
            raise RuntimeError("no reply")
        return "Net."

    ctx.ask_user = ask
    ctx.submit_sql = Grader(
        [
            SubmitOutcome(SubmitStatus.FAILED, "Wrong."),
            SubmitOutcome(SubmitStatus.PASSED),
        ]
    )
    model = ScriptedModel(
        [
            _reply(call("ask_user", "1", question="Gross or net?", decision="basis")),
            _reply(call("ask_user", "2", question="Gross or net?", decision="basis")),
            _reply(call("submit", "3", sql=WRONG_SQL)),
            _reply(
                call("ask_user", "4", question="Net of discount?", decision="basis")
            ),
            _reply(call("submit", "5", sql=RIGHT_SQL)),
        ]
    )

    result = loop.run_episode(model, ctx, "Revenue?")

    assert result.reason == "submitted"
    assert asked == ["Gross or net?", "Gross or net?", "Net of discount?"]


@pytest.mark.parametrize(
    "grade",
    [
        SubmitOutcome(SubmitStatus.PHASE1_PASSED, follow_up="How many customers?"),
        SubmitOutcome(SubmitStatus.FAILED, "Wrong customer count."),
    ],
)
def test_a_trailing_ask_cannot_claim_a_decision_after_grading(
    ctx: ToolContext, grade: SubmitOutcome
) -> None:
    ctx.max_tool_calls = 3
    asked: list[str] = []
    ctx.ask_user = lambda question: asked.append(question) or "Active only."
    grader = Grader([grade, SubmitOutcome(SubmitStatus.PASSED)])
    ctx.submit_sql = grader
    model = ScriptedModel(
        [
            _reply(
                call("submit", "1", sql=RIGHT_SQL),
                call("ask_user", "2", question="Whose revenue?", decision="customers"),
            ),
            _reply(call("ask_user", "3", question="Who counts?", decision="customers")),
            _reply(call("submit", "4", sql=FOLLOW_UP_SQL)),
        ]
    )

    result = loop.run_episode(model, ctx, "Revenue?")

    assert result.reason == "submitted"
    assert asked == ["Who counts?"]
    assert grader.graded == [RIGHT_SQL, FOLLOW_UP_SQL]
    assert result.tool_calls == 4  # Three calls plus the answer-only submit.
    assert _observations(result)[2] == "Active only."


@pytest.mark.parametrize("batched_answer", [True, False])
def test_a_stale_ask_uses_the_last_tool_slot_without_calling_the_hook(
    ctx: ToolContext, batched_answer: bool
) -> None:
    ctx.max_tool_calls = 2
    asked: list[str] = []
    ctx.ask_user = lambda question: asked.append(question) or "Active only."
    grader = Grader(
        [
            SubmitOutcome(SubmitStatus.FAILED, "Wrong."),
            SubmitOutcome(SubmitStatus.PASSED),
        ]
    )
    ctx.submit_sql = grader
    calls = [
        call("submit", "1", sql=WRONG_SQL),
        call("ask_user", "2", question="Which customers?", decision="customers"),
        call("run_sql", "3", sql=RIGHT_SQL),
    ]
    answer = call("submit", "4", sql=RIGHT_SQL)
    replies = (
        [_reply(*calls, answer)] if batched_answer else [_reply(*calls), _reply(answer)]
    )
    model = ScriptedModel(replies)

    result = loop.run_episode(model, ctx, "Revenue?")

    assert result.reason == "submitted"
    assert result.tool_calls == 3
    assert grader.graded == [WRONG_SQL, RIGHT_SQL]
    assert not asked
    assert not ctx.connectors[0].executed
    if not batched_answer:
        assert "ask_user" not in model.bound_tool_names[-1]


def test_an_ask_that_cannot_be_paid_for_is_refused(ctx: ToolContext) -> None:
    asked: list[str] = []
    ctx.ask_user = lambda q: asked.append(q) or "yes"
    ctx.can_ask = lambda: False

    observation = loop._ask_user(ctx, "Which customers?")

    assert asked == []
    assert observation.startswith("Not asked: the budget cannot pay")


def test_knowledge_and_information_are_lookups_beside_sql(ctx: ToolContext) -> None:
    ctx.information_lookup = True
    ctx.knowledge = lambda query: f"- {query}\n  Definition: active = status 'ACTIVE'"
    ctx.submit_sql = Grader([SubmitOutcome(SubmitStatus.PASSED)])
    model = ScriptedModel(
        [
            _reply(call("retrieve", "1", query="active customer", purpose="knowledge")),
            _reply(
                call("retrieve", "2", query="active customer", purpose="information")
            ),
            _reply(call("submit", "3", sql=RIGHT_SQL, response="x")),
        ]
    )

    result = loop.run_episode(model, ctx, "q")

    observations = _observations(result)
    assert observations[0].startswith("- active customer\n  Definition:")
    assert observations[1].startswith("TERM active customer")
    retrieve_tool = next(
        t
        for t in prompts.tools_for(
            loop.EpisodeMode.SQL, lookups=("information", "knowledge")
        )
        if t["function"]["name"] == "retrieve"
    )
    purposes = retrieve_tool["function"]["parameters"]["properties"]["purpose"]
    assert purposes["enum"] == ["sql", "information", "knowledge"]
    # A lookup is a view only: submit still needs SQL.
    submit_tool = next(
        t
        for t in prompts.tools_for(loop.EpisodeMode.SQL, lookups=("information",))
        if t["function"]["name"] == "submit"
    )
    assert "sql" in submit_tool["function"]["parameters"]["required"]


def test_the_budget_line_follows_every_observation_and_the_rules_join_the_prompt(
    ctx: ToolContext,
) -> None:
    left = iter([12, 10, 7])
    ctx.cost_status = lambda: f"BUDGET: {next(left)} coins left."
    ctx.ask_user = lambda q: "The active ones."
    # One question is all the budget pays for, so the retry needs no second one.
    ctx.can_ask = lambda: not ctx.answered_questions
    ctx.knowledge = lambda query: "nothing"
    ctx.submit_sql = Grader(
        [SubmitOutcome(SubmitStatus.FAILED, "Wrong."), SubmitOutcome("passed")]
    )
    model = ScriptedModel(
        [
            _reply(call("ask_user", "1", question="Which customers?")),
            _reply(call("submit", "2", sql=WRONG_SQL, response="x")),
            _reply(call("submit", "3", sql=RIGHT_SQL, response="x")),
        ]
    )

    result = loop.run_episode(model, ctx, "q")

    system = next(m for m in model.seen[0] if isinstance(m, SystemMessage)).content
    assert "GRADED, BUDGETED TASK" in system
    assert "purpose=knowledge" in system
    assert "Unless the question says which columns the result returns" in system
    assert model.seen[0][1].content.endswith("BUDGET: 12 coins left.")
    observations = _observations(result)
    assert observations[0] == "The active ones.\n\nBUDGET: 10 coins left."
    assert observations[1] == "Wrong.\n\nBUDGET: 7 coins left."


def test_the_call_limit_can_be_raised_for_a_graded_episode(ctx: ToolContext) -> None:
    ctx.max_tool_calls = 30
    ctx.submit_sql = Grader([SubmitOutcome(SubmitStatus.PASSED)])
    replies = [
        _reply(call("retrieve", str(i), query=f"search {i}")) for i in range(26)
    ] + [_reply(call("submit", "s", sql=RIGHT_SQL, response="x"))]
    model = ScriptedModel(replies)

    result = loop.run_episode(model, ctx, "q")

    assert result.reason == "submitted"
    assert result.tool_calls == 27


@pytest.mark.parametrize("name", ["run_sql", "submit"])
def test_non_string_sql_does_not_abort_episode(ctx: ToolContext, name: str) -> None:
    grader = Grader([SubmitOutcome(SubmitStatus.PASSED, "Correct.")])
    ctx.submit_sql = grader
    model = ScriptedModel(
        [
            _reply(call(name, "1", sql=[WRONG_SQL])),
            _reply(call("submit", "2", sql=RIGHT_SQL, response="x")),
        ]
    )

    result = loop.run_episode(model, ctx, "Revenue of active customers?")

    assert result.reason == "submitted"
    assert grader.graded == [RIGHT_SQL]
    assert result.tool_calls == 2
    assert ctx.sql_runs == 0
    assert _observations(result)[0].startswith(
        f"Wrong arguments for {name}: sql must be a string."
    )
