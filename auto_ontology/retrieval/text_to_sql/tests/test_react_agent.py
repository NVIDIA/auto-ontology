# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace

import pytest

from auto_ontology.retrieval.evidence import Citations
from auto_ontology.retrieval.text_to_sql import pipeline
from auto_ontology.retrieval.text_to_sql.agents.sql_execution import QueryResponse
from auto_ontology.retrieval.text_to_sql.react import agent as agent_module
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
from auto_ontology.retrieval.text_to_sql.react.loop import EpisodeResult, Submission


def _state() -> dict:
    return {
        "initial_question": "How much revenue came from active customers?",
        "evidence": "",
        "llm": SimpleNamespace(),
        "connectors": [SimpleNamespace(database_name="shop", dialect="sqlite")],
        "semantic_retriever": object(),
        "path_state": {"target_db": "shop"},
    }


def _episode(submission: Submission | None, reason: str) -> EpisodeResult:
    trajectory = [
        {
            "role": "ai",
            "tool_calls": [{"name": "retrieve", "args": {"query": "revenue"}}],
        }
    ]
    return EpisodeResult(submission, reason, 1, trajectory)


def test_an_answer_is_handed_to_formatting(monkeypatch: pytest.MonkeyPatch) -> None:
    db_response = QueryResponse(result=['[{"total": 160.0}]'], sliced=False)
    submission = Submission("SELECT 1", "Revenue of active customers.", "", db_response)
    synthesis_calls = []
    monkeypatch.setenv("TEXT_TO_SQL_REACT_ANSWER_SYNTHESIS", "true")
    monkeypatch.setattr(
        agent_module, "run_episode", lambda *a, **k: _episode(submission, "submitted")
    )
    monkeypatch.setattr(
        agent_module,
        "synthesize_answer",
        lambda *a, **k: (
            synthesis_calls.append((a, k)) or "Active-customer revenue is 160."
        ),
    )

    result = agent_module.ReactSQLAgent().execute(_state())

    path_state = result["path_state"]
    assert result["decision"] == "valid_sql"
    assert path_state["sql_generation_result"].sql_code == "SELECT 1"
    assert (
        path_state["sql_generation_result"].response
        == "Active-customer revenue is 160."
    )
    assert synthesis_calls[0][1]["result"] == ['[{"total": 160.0}]']
    assert synthesis_calls[0][1]["draft"] == "Revenue of active customers."
    assert path_state["sql_response_from_db"] == ['[{"total": 160.0}]']
    assert path_state["thoughts_log"] == [
        {"node": "react_sql_agent", "text": "Searching for: revenue"}
    ]
    assert pipeline.route_react(result) == "format_and_respond"


def test_the_database_the_sql_ran_on_becomes_the_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without a requested database the agent picks a connector itself, and
    that is the database the answer came from."""

    db_response = QueryResponse(result=['[{"total": 160.0}]'], sliced=False)
    submission = Submission("SELECT 1", "160.", "", db_response)

    def episode(_llm: object, ctx: object, *a: object, **k: object) -> EpisodeResult:
        ctx.submitted_database = "warehouse"
        return _episode(submission, "submitted")

    monkeypatch.setattr(agent_module, "run_episode", episode)
    state = _state()
    state["connectors"].append(
        SimpleNamespace(database_name="warehouse", dialect="sqlite")
    )
    del state["path_state"]["target_db"]

    result = agent_module.ReactSQLAgent().execute(state)

    assert result["path_state"]["target_db"] == "warehouse"


@pytest.mark.parametrize("synthesis", ["true", "false"])
def test_a_snapshot_answer_says_it_does_not_recompute(
    monkeypatch: pytest.MonkeyPatch, synthesis: str
) -> None:
    db_response = QueryResponse(result=['[{"total": null}]'], sliced=False)
    submission = Submission(
        "SELECT NULL AS total", "No matching orders.", "", db_response, snapshot=True
    )
    monkeypatch.setenv("TEXT_TO_SQL_REACT_ANSWER_SYNTHESIS", synthesis)
    monkeypatch.setattr(
        agent_module, "run_episode", lambda *a, **k: _episode(submission, "submitted")
    )
    # A synthesized answer that leaves the note out.
    monkeypatch.setattr(
        agent_module, "synthesize_answer", lambda *a, **k: "No orders matched."
    )

    result = agent_module.ReactSQLAgent().execute(_state())

    path_state = result["path_state"]
    assert path_state["sql_is_snapshot"] is True
    assert "does not recompute" in path_state["sql_generation_result"].response
    assert "does not recompute" in path_state["sql_generation_result"].thought


def test_a_replayable_answer_clears_an_earlier_snapshot_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_response = QueryResponse(result=['[{"total": 160.0}]'], sliced=False)
    submission = Submission("SELECT SUM(amount) FROM orders", "160.", "", db_response)
    monkeypatch.setattr(
        agent_module, "run_episode", lambda *a, **k: _episode(submission, "submitted")
    )
    state = _state()
    state["path_state"]["sql_is_snapshot"] = True

    result = agent_module.ReactSQLAgent().execute(state)

    assert result["path_state"]["sql_is_snapshot"] is False
    assert "does not recompute" not in (
        result["path_state"]["sql_generation_result"].response
    )


def test_synthesis_is_given_the_tables_and_analyses_of_the_episode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology.retrieval.text_to_sql.react import answer_synthesis

    monkeypatch.setenv("TEXT_TO_SQL_REACT_ANSWER_SYNTHESIS", "true")
    analyses = [
        {"id": "a1", "name": "Revenue", "fingerprint": "f", "stage": "executed"}
    ]
    table = {
        "id": "t1",
        "name": "orders",
        "description": "One row per order.",
        "columns": [{"name": "total", "description": "USD."}],
    }
    db_response = QueryResponse(result=['[{"revenue": 160}]'], sliced=False)
    submission = Submission(
        "SELECT SUM(total) AS revenue FROM orders", "stale", "", db_response
    )

    def episode(_llm: object, ctx: object, *a: object, **k: object) -> EpisodeResult:
        ctx.seen_tables["t1"] = table
        return _episode(submission, "submitted")

    seen = {}

    def invoke(llm: object, messages: list, schema: object) -> object:
        seen["payload"] = json.loads(messages[1].content)
        return answer_synthesis.GroundedAnswer(response="Revenue is 160.")

    monkeypatch.setattr(agent_module, "run_episode", episode)
    monkeypatch.setattr(agent_module, "custom_analyses_used", lambda *a, **k: analyses)
    monkeypatch.setattr(answer_synthesis, "invoke_with_structured_output", invoke)
    state = {**_state(), "llm": SimpleNamespace(with_structured_output=lambda *a: None)}

    result = agent_module.ReactSQLAgent().execute(state)

    metadata = seen["payload"]["reviewed_semantic_metadata"]
    assert metadata["custom_analyses_used"] == analyses
    assert metadata["relevant_tables"][0]["name"] == "orders"
    assert metadata["relevant_tables"][0]["columns_used"][0]["name"] == "total"
    assert seen["payload"]["question"] == "How much revenue came from active customers?"
    assert result["path_state"]["custom_analyses_used"] == analyses
    assert result["path_state"]["sql_generation_result"].response == "Revenue is 160."


def test_an_unrun_submission_keeps_the_draft_instead_of_claiming_no_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    submission = Submission(
        "SELECT 1",
        "Not checked against data.",
        "",
        QueryResponse(result=[], sliced=False),
    )
    monkeypatch.setenv("TEXT_TO_SQL_REACT_ANSWER_SYNTHESIS", "true")
    monkeypatch.setattr(
        agent_module, "run_episode", lambda *a, **k: _episode(submission, "submitted")
    )

    result = agent_module.ReactSQLAgent().execute(_state())

    response = result["path_state"]["sql_generation_result"].response
    assert response == "Not checked against data."


@pytest.mark.parametrize(
    ("draft", "expected"),
    [
        ("Revenue of active customers.", "Revenue of active customers."),
        ("", "Here is the result of the query."),
    ],
)
def test_without_the_flag_the_answer_is_the_draft_and_synthesis_never_runs(
    monkeypatch: pytest.MonkeyPatch, draft: str, expected: str
) -> None:
    monkeypatch.delenv("TEXT_TO_SQL_REACT_ANSWER_SYNTHESIS", raising=False)
    submission = Submission(
        "SELECT 1",
        draft,
        "",
        QueryResponse(result=['[{"total": 160.0}]'], sliced=False),
    )
    monkeypatch.setattr(
        agent_module, "run_episode", lambda *a, **k: _episode(submission, "submitted")
    )

    def not_called(*a: object, **k: object) -> str:
        raise AssertionError("synthesis must not run while the flag is off")

    monkeypatch.setattr(agent_module, "synthesize_answer", not_called)

    result = agent_module.ReactSQLAgent().execute(_state())

    assert result["path_state"]["sql_generation_result"].response == expected


def test_an_information_answer_is_the_final_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answer = "Table orders stores each order."
    contexts = []

    def episode(_llm: object, ctx: object, *a: object, **k: object) -> EpisodeResult:
        contexts.append(ctx)
        return _episode(Submission("", answer, "", None), "submitted")

    monkeypatch.setattr(agent_module, "run_episode", episode)

    result = agent_module.ReactSQLAgent().execute(_state())

    assert contexts[0].information_answers is True
    assert result["decision"] == "information_answer"
    assert result["messages"][-1].content == answer
    assert result["path_state"]["final_response"]["response"] == answer
    assert result["path_state"]["final_response"]["sql_code"] == ""
    assert "sql_code" not in result["path_state"]
    assert pipeline.route_react(result) is None


@pytest.mark.parametrize(
    ("path_state", "chosen"),
    [
        ({"target_db": "shop"}, True),
        ({}, False),
        ({"target_db": "shop", "target_db_chosen": False}, False),
        ({"target_db": None, "target_db_chosen": True}, True),
    ],
)
def test_a_database_is_chosen_as_the_request_says_or_when_one_is_named(
    monkeypatch: pytest.MonkeyPatch, path_state: dict, chosen: bool
) -> None:
    contexts = []

    def episode(_llm: object, ctx: object, *a: object, **k: object) -> EpisodeResult:
        contexts.append(ctx)
        return _episode(None, "gave_up")

    monkeypatch.setattr(agent_module, "run_episode", episode)
    state = {**_state(), "path_state": path_state}

    agent_module.ReactSQLAgent().execute(state)

    assert contexts[0].database_chosen is chosen


@pytest.mark.parametrize(("chosen", "expected"), [(True, "shop"), (False, None)])
def test_an_answer_in_words_names_only_a_chosen_database(
    monkeypatch: pytest.MonkeyPatch, chosen: bool, expected: str | None
) -> None:
    monkeypatch.setattr(
        agent_module,
        "run_episode",
        lambda *a, **k: _episode(Submission("", "Recalled.", "", None), "submitted"),
    )
    state = _state()
    state["path_state"]["target_db_chosen"] = chosen

    result = agent_module.ReactSQLAgent().execute(state)

    assert result["path_state"]["target_db"] == expected


def test_calculation_only_turns_information_answers_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    contexts = []

    def episode(_llm: object, ctx: object, *a: object, **k: object) -> EpisodeResult:
        contexts.append(ctx)
        return _episode(None, "budget_exhausted")

    monkeypatch.setattr(agent_module, "run_episode", episode)

    agent_module.ReactSQLAgent().execute({**_state(), "calculation_only": True})

    assert contexts[0].information_answers is False


def test_information_is_the_callers_switch_and_defaults_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    contexts = []

    def episode(_llm: object, ctx: object, *a: object, **k: object) -> EpisodeResult:
        contexts.append(ctx)
        return _episode(None, "budget_exhausted")

    monkeypatch.setattr(agent_module, "run_episode", episode)

    # Calculation and information default on, conversation off, and each is
    # the caller's to set; calculation_only is the older spelling of the first
    # alone and overrides all three.
    for state, expected in (
        ({}, (True, True, False)),
        ({"information": False}, (True, False, False)),
        ({"conversation": True}, (True, True, True)),
        # Conversation alone: the shape a database of transcripts needs.
        (
            {"calculation": False, "information": False, "conversation": True},
            (False, False, True),
        ),
        # A grader that scores the SQL cannot read a prose answer, whether or
        # not the caller also asked for one.
        ({"conversation": True, "calculation_only": True}, (True, False, False)),
    ):
        agent_module.ReactSQLAgent().execute({**_state(), **state})
        ctx = contexts[-1]
        got = (
            ctx.calculation_answers,
            ctx.information_answers,
            ctx.conversation_answers,
        )
        assert got == expected, state


def test_examples_anchors_and_short_answers_reach_the_episode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def episode(*_a: object, **kwargs: object) -> EpisodeResult:
        calls.append(kwargs)
        return _episode(None, "budget_exhausted")

    monkeypatch.setattr(agent_module, "run_episode", episode)
    examples = [{"question": "How many?", "sql": "SELECT COUNT(*) FROM t"}]
    anchors = [{"phrase": "active", "tbl": "customers", "col": "status"}]

    agent_module.ReactSQLAgent().execute(
        {
            **_state(),
            "sql_examples": examples,
            "value_anchors": anchors,
            "shorten_answer": True,
        }
    )

    assert calls[0]["sql_examples"] == examples
    assert calls[0]["value_anchors"] == anchors
    assert calls[0]["shorten_answer"] is True


def test_what_the_answer_said_it_rests_on_leaves_with_the_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A caller measuring an arm cannot reach the episode's context, so the
    record travels where the trajectory does."""

    def episode(_llm: object, ctx: ToolContext, **_k: object) -> EpisodeResult:
        ctx.citations = Citations(("c1#14",), unread=("c1#14",))
        ctx.unread_refused = ("c1#14", "c1#20")
        return _episode(None, "budget_exhausted")

    monkeypatch.setattr(agent_module, "run_episode", episode)

    result = agent_module.ReactSQLAgent().execute(_state())

    assert result["path_state"]["react_citations"] == {
        "cited": ("c1#14",),
        "read": (),
        "unread": ("c1#14",),
        "unseen": (),
        "noted": (),
    }
    assert result["path_state"]["react_unread_refused"] == ["c1#14", "c1#20"]


def test_a_run_that_kept_no_record_leaves_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        agent_module, "run_episode", lambda *a, **k: _episode(None, "budget_exhausted")
    )

    result = agent_module.ReactSQLAgent().execute(_state())

    assert "react_citations" not in result["path_state"]
    assert "react_unread_refused" not in result["path_state"]


def test_a_record_from_the_turn_before_is_not_reported_as_this_ones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        agent_module, "run_episode", lambda *a, **k: _episode(None, "budget_exhausted")
    )
    state = _state()
    state["path_state"] |= {
        "react_citations": {"cited": ("c1#14",)},
        "react_unread_refused": ["c1#14"],
    }

    result = agent_module.ReactSQLAgent().execute(state)

    assert "react_citations" not in result["path_state"]
    assert "react_unread_refused" not in result["path_state"]


def test_no_answer_is_reported_as_unconstructable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        agent_module, "run_episode", lambda *a, **k: _episode(None, "budget_exhausted")
    )

    result = agent_module.ReactSQLAgent().execute(_state())

    assert result["decision"] == "unconstructable"
    assert result["path_state"]["react_end_reason"] == "budget_exhausted"
    assert result["path_state"]["unconstructable_explanation"]
    assert pipeline.route_react(result) == "unconstructable_sql_response"


def test_the_pipeline_has_only_the_agent_and_its_two_outcomes() -> None:
    assert set(pipeline.create_steps()) == {
        "react_sql_agent",
        "format_and_respond",
        "unconstructable_sql_response",
    }


def test_information_answer_exposes_checked_citations_in_final_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def episode(_llm: object, ctx: ToolContext, **_k: object) -> EpisodeResult:
        ctx.citations = Citations(
            cited=("c1#14", "c1#33", "c1#15", "c1#99"),
            read=("c1#14",),
            unread=("c1#15",),
            unseen=("c1#99",),
            noted=("c1#33",),
        )
        return _episode(Submission("", "The cap is 4,800.", "", None), "submitted")

    monkeypatch.setattr(agent_module, "run_episode", episode)

    result = agent_module.ReactSQLAgent().execute(_state())

    assert result["decision"] == "information_answer"
    assert result["path_state"]["final_response"]["citations"] == {
        "cited": ["c1#14", "c1#33", "c1#15", "c1#99"],
        "read": ["c1#14"],
        "noted": ["c1#33"],
        "unread": ["c1#15"],
        "unseen": ["c1#99"],
    }


def test_valid_sql_answer_propagates_checked_citations_through_response_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology.retrieval.text_to_sql.agents.response import ResponseAgent

    db_response = QueryResponse(result=['[{"total": 4800}]'], sliced=False)

    def episode(_llm: object, ctx: ToolContext, **_k: object) -> EpisodeResult:
        ctx.citations = Citations(
            cited=("c1#14", "c1#33"),
            read=("c1#14",),
            noted=("c1#33",),
        )
        return _episode(
            Submission("SELECT 4800 AS total", "The cap is 4,800.", "", db_response),
            "submitted",
        )

    monkeypatch.setattr(agent_module, "run_episode", episode)

    state = _state()
    react_out = agent_module.ReactSQLAgent().execute(state)
    final = ResponseAgent().execute(
        {**state, "messages": [], "path_state": react_out["path_state"]}
    )["path_state"]["final_response"]

    assert final["citations"] == {
        "cited": ["c1#14", "c1#33"],
        "read": ["c1#14"],
        "noted": ["c1#33"],
        "unread": [],
        "unseen": [],
    }


def test_unaccepted_and_predicted_replies_never_expose_citations_in_final_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology.retrieval.text_to_sql.agents.sql_unconstructable import (
        SQLUnconstructableAgent,
    )
    from auto_ontology.retrieval.text_to_sql.react.predict import Prediction

    def unconstructable_episode(
        _llm: object, ctx: ToolContext, **_k: object
    ) -> EpisodeResult:
        ctx.citations = Citations(("c1#14",), read=("c1#14",))
        return _episode(None, "budget_exhausted")

    monkeypatch.setattr(agent_module, "run_episode", unconstructable_episode)
    unanswered = agent_module.ReactSQLAgent().execute(_state())
    unconstructable_final = SQLUnconstructableAgent().execute(
        {"messages": [], "path_state": unanswered["path_state"]}
    )["path_state"]["final_response"]
    assert "citations" not in unconstructable_final

    def predicted_episode(
        _llm: object, ctx: ToolContext, **_k: object
    ) -> EpisodeResult:
        ctx.citations = Citations(("c1#14",), read=("c1#14",))
        return EpisodeResult(
            None,
            "predicted",
            1,
            [],
            prediction=Prediction(
                {
                    "response": "Predicted 12.",
                    "sql_code": "",
                    "sql_columns": [],
                    "sql_response_from_db": None,
                }
            ),
        )

    monkeypatch.setattr(agent_module, "run_episode", predicted_episode)
    predicted = agent_module.ReactSQLAgent().execute(_state())
    assert "citations" not in predicted["path_state"]["final_response"]


def test_react_error_and_no_citation_reply_clear_stale_incoming_citations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology.retrieval.text_to_sql.base import agent_wrapper

    stale = {
        "react_citations": {
            "cited": ("old#1",),
            "read": ("old#1",),
            "unread": (),
            "unseen": (),
            "noted": (),
        },
        "react_unread_refused": ["old#2"],
        "final_response": {
            "response": "Old answer",
            "citations": {
                "cited": ["old#1"],
                "read": ["old#1"],
                "noted": [],
                "unread": [],
                "unseen": [],
            },
        },
    }

    def boom(*_a: object, **_k: object) -> EpisodeResult:
        raise RuntimeError("llm down")

    monkeypatch.setattr(agent_module, "run_episode", boom)
    state = _state()
    state["path_state"] |= stale

    failed = agent_wrapper(agent_module.ReactSQLAgent())(state)

    assert failed["decision"] == "unconstructable"
    assert "react_citations" not in failed["path_state"]
    assert "react_unread_refused" not in failed["path_state"]
    assert "final_response" not in failed["path_state"]

    # Input validation failure must also clear stale citation state.
    invalid_state = {**_state(), "initial_question": ""}
    invalid_state["path_state"] |= stale
    invalid = agent_wrapper(agent_module.ReactSQLAgent())(invalid_state)
    assert invalid["decision"] == "unconstructable"
    assert "react_citations" not in invalid["path_state"]
    assert "react_unread_refused" not in invalid["path_state"]
    assert "final_response" not in invalid["path_state"]

    # An accepted reply without citations must not inherit stale citations.
    monkeypatch.setattr(
        agent_module,
        "run_episode",
        lambda *a, **k: _episode(
            Submission("", "Fresh answer.", "", None), "submitted"
        ),
    )
    fresh_state = _state()
    fresh_state["path_state"] |= stale
    fresh = agent_module.ReactSQLAgent().execute(fresh_state)
    assert fresh["decision"] == "information_answer"
    assert "react_citations" not in fresh["path_state"]
    assert "citations" not in fresh["path_state"]["final_response"]


_ASSUMPTIONS = (
    "'Still due' is total billed minus total paid, since only two payments "
    "name the bill they settle."
)


def _formatted(state: dict, react_out: dict) -> dict:
    """The final response ``format_and_respond`` builds from the agent's step."""
    from auto_ontology.retrieval.text_to_sql.agents.response import ResponseAgent

    return ResponseAgent().execute(
        {**state, "messages": [], "path_state": react_out["path_state"]}
    )["path_state"]["final_response"]


def test_a_sql_answer_reports_the_assumptions_the_model_stated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The model's ``assumptions`` at ``submit`` say how to read the number,
    so they leave with the answer rather than staying in ``thought`` (#1410)."""

    db_response = QueryResponse(result=['[{"due": 2139.5}]'], sliced=False)
    submission = Submission(
        "SELECT 2139.5 AS due", "2,139.50 is still due.", _ASSUMPTIONS, db_response
    )
    monkeypatch.setattr(
        agent_module, "run_episode", lambda *a, **k: _episode(submission, "submitted")
    )

    state = _state()
    react_out = agent_module.ReactSQLAgent().execute(state)

    assert react_out["decision"] == "valid_sql"
    assert _formatted(state, react_out)["assumptions"] == _ASSUMPTIONS


def test_an_information_answer_reports_its_assumptions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    submission = Submission("", "The cap is 4,800.", f"  {_ASSUMPTIONS}\n", None)
    monkeypatch.setattr(
        agent_module, "run_episode", lambda *a, **k: _episode(submission, "submitted")
    )

    result = agent_module.ReactSQLAgent().execute(_state())

    assert result["decision"] == "information_answer"
    assert result["path_state"]["final_response"]["assumptions"] == _ASSUMPTIONS


def test_reported_assumptions_are_the_models_words_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A note the agent adds is already in the answer; ``thought`` keeps both."""

    db_response = QueryResponse(result=['[{"n": 0}]'], sliced=False)
    submission = Submission(
        "SELECT 0 AS n", "No orders shipped.", _ASSUMPTIONS, db_response, True
    )
    monkeypatch.setattr(
        agent_module, "run_episode", lambda *a, **k: _episode(submission, "submitted")
    )

    state = _state()
    react_out = agent_module.ReactSQLAgent().execute(state)
    final = _formatted(state, react_out)

    assert final["assumptions"] == _ASSUMPTIONS
    assert agent_module._SNAPSHOT in final["response"]
    thought = react_out["path_state"]["sql_generation_result"].thought
    assert thought == f"{_ASSUMPTIONS}\n{agent_module._SNAPSHOT}"


@pytest.mark.parametrize("assumptions", ["", "   ", "...", "…", None])
def test_an_answer_that_stated_no_assumptions_reports_none(
    monkeypatch: pytest.MonkeyPatch, assumptions: object
) -> None:
    """Nothing stated is no key at all, on both kinds of answer: neither the
    stand-in sentence ``thought`` carries nor a placeholder is reported."""

    db_response = QueryResponse(result=['[{"total": 160.0}]'], sliced=False)
    for sql, response in (("SELECT 1", db_response), ("", None)):
        submission = Submission(sql, "160.", assumptions, response)  # type: ignore[arg-type]
        monkeypatch.setattr(
            agent_module,
            "run_episode",
            lambda *a, _s=submission, **k: _episode(_s, "submitted"),
        )

        state = _state()
        react_out = agent_module.ReactSQLAgent().execute(state)
        final = (
            _formatted(state, react_out)
            if sql
            else react_out["path_state"]["final_response"]
        )

        assert "react_assumptions" not in react_out["path_state"]
        assert "assumptions" not in final


def test_assumptions_from_the_turn_before_are_not_reported_as_this_ones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``path_state`` arrives from the turn before with that turn's record."""

    from auto_ontology.retrieval.text_to_sql.agents.sql_unconstructable import (
        SQLUnconstructableAgent,
    )
    from auto_ontology.retrieval.text_to_sql.base import agent_wrapper

    stale = {
        "react_assumptions": "An old reading of the question.",
        "final_response": {
            "response": "Old answer",
            "assumptions": "An old reading of the question.",
        },
    }

    # An accepted answer that states none.
    db_response = QueryResponse(result=['[{"total": 160.0}]'], sliced=False)
    monkeypatch.setattr(
        agent_module,
        "run_episode",
        lambda *a, **k: _episode(
            Submission("SELECT 1", "160.", "", db_response), "submitted"
        ),
    )
    state = _state()
    state["path_state"] |= stale
    react_out = agent_module.ReactSQLAgent().execute(state)
    assert "react_assumptions" not in react_out["path_state"]
    assert "assumptions" not in _formatted(state, react_out)

    # No answer at all.
    monkeypatch.setattr(
        agent_module, "run_episode", lambda *a, **k: _episode(None, "budget_exhausted")
    )
    state = _state()
    state["path_state"] |= stale
    unanswered = agent_module.ReactSQLAgent().execute(state)
    assert "react_assumptions" not in unanswered["path_state"]
    unconstructable_final = SQLUnconstructableAgent().execute(
        {"messages": [], "path_state": unanswered["path_state"]}
    )["path_state"]["final_response"]
    assert "assumptions" not in unconstructable_final

    # A step that raised.
    def boom(*_a: object, **_k: object) -> EpisodeResult:
        raise RuntimeError("llm down")

    monkeypatch.setattr(agent_module, "run_episode", boom)
    state = _state()
    state["path_state"] |= stale
    failed = agent_wrapper(agent_module.ReactSQLAgent())(state)
    assert failed["decision"] == "unconstructable"
    assert "react_assumptions" not in failed["path_state"]
    assert "final_response" not in failed["path_state"]
