# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stream events: each node's start and end, the submitted SQL, then the answer.

The ``sql`` event fires once the agent has submitted its query, never for the
drafts it ran while exploring.
"""

import importlib
from types import ModuleType
from typing import Any, Iterator, cast

import pytest

from auto_ontology.retrieval.text_to_sql.state import TextToSQLPayload
from auto_ontology.utils import llm_invoke


@pytest.fixture(name="main")
def main_fixture(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Import the agent entry point without a configured LLM.

    ``main`` builds its reasoning client at import time and lets an unset
    ``REASONING_API_KEY`` raise, so importing it at module scope would fail
    collection on any machine without credentials. Nothing here calls the
    client — the pipeline itself is replaced per test.
    """

    monkeypatch.setattr(llm_invoke, "get_llm_client", lambda **_kwargs: None)
    monkeypatch.setattr(
        llm_invoke, "get_non_reasoning_llm_client", lambda **_kwargs: None
    )
    return importlib.import_module("auto_ontology.retrieval.text_to_sql.main")


def _answer_step(sql: str, decision: str = "valid_sql") -> dict[str, Any]:
    path_state = {"sql_code": sql} if sql else {}
    return {"react_sql_agent": {"path_state": path_state, "decision": decision}}


def _stream_items(steps: list[dict[str, Any]]) -> Iterator[tuple[str, str, Any]]:
    """Replay ``steps`` the way ``run_steps`` reports them: each node's start
    as it begins, then its output when it returns."""
    for step in steps:
        for step_name, output in step.items():
            yield ("start", step_name, None)
            yield ("end", step_name, output)


def _use_stream(
    main: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    items: Iterator[tuple[str, str, Any]],
) -> None:
    """``_build_state`` needs real connectors/retrievers and the steps need a
    live LLM — neither is what's under test, so both are replaced."""
    monkeypatch.setattr(main, "_build_state", lambda payload: {"path_state": {}})
    monkeypatch.setattr(main, "run_steps", lambda _state, _steps: items)


def _run(
    main: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    steps: list[dict[str, Any]],
) -> list[dict]:
    _use_stream(main, monkeypatch, _stream_items(steps))
    payload = cast(TextToSQLPayload, {"question": "how many orders?"})
    return list(main.stream_agent_response(payload))


def _sql_events(events: list[dict]) -> list[tuple[str, str]]:
    return [(e["node"], e["sql"]) for e in events if e["type"] == "sql"]


def test_the_submitted_sql_is_emitted_after_the_agent_step(
    main: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    events = _run(main, monkeypatch, [_answer_step("SELECT 1")])

    assert _sql_events(events) == [("react_sql_agent", "SELECT 1")]
    kinds = [(e["type"], e.get("phase") or e.get("node")) for e in events]
    assert kinds.index(("step", "end")) < kinds.index(("sql", "react_sql_agent"))


def test_an_unanswered_question_emits_no_sql(
    main: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    events = _run(
        main,
        monkeypatch,
        [
            _answer_step("", decision="unconstructable"),
            {"unconstructable_sql_response": {"path_state": {}}},
        ],
    )

    assert _sql_events(events) == []


def test_other_nodes_never_emit_sql(
    main: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    events = _run(
        main,
        monkeypatch,
        [{"format_and_respond": {"path_state": {"sql_code": "SELECT 1"}}}],
    )

    assert _sql_events(events) == []


def test_stream_ends_with_a_result_event(
    main: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    events = _run(
        main,
        monkeypatch,
        [
            _answer_step("SELECT 42"),
            {
                "format_and_respond": {
                    "path_state": {
                        "final_response": {
                            "response": "42",
                            "sql_code": "SELECT 42",
                        },
                    }
                }
            },
        ],
    )

    assert events[-1]["type"] == "result"
    assert events[-1]["answer"]["sql_code"] == "SELECT 42"


def test_result_names_the_database_routing_chose(
    main: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A request without ``target_db`` gets one from a node mid-run, and that is
    the database the answer came from."""

    events = _run(
        main,
        monkeypatch,
        [
            {"entity_resolution": {"path_state": {"target_db": "sales"}}},
            _answer_step("SELECT 1"),
        ],
    )

    assert events[-1]["type"] == "result"
    assert events[-1]["target_db"] == "sales"


def test_result_without_a_database_reports_none(
    main: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    events = _run(main, monkeypatch, [_answer_step("SELECT 1")])

    assert events[-1]["type"] == "result"
    assert events[-1]["target_db"] is None


@pytest.mark.parametrize(
    "agent_path_state",
    [
        {"target_db": "sales", "unconstructable_explanation": "No refunds table."},
        # The agent raised: the wrapper routes to the same step, unexplained.
        {"target_db": "sales"},
    ],
)
def test_an_unanswered_run_reports_no_database(
    main: ModuleType, monkeypatch: pytest.MonkeyPatch, agent_path_state: dict
) -> None:
    """A stored database marks a turn as answered; an explanation of why the
    question could not be answered is not one."""

    events = _run(
        main,
        monkeypatch,
        [
            {
                "react_sql_agent": {
                    "path_state": agent_path_state,
                    "decision": "unconstructable",
                }
            },
            {
                "unconstructable_sql_response": {
                    "path_state": {**agent_path_state, "final_response": {}}
                }
            },
        ],
    )

    assert events[-1]["type"] == "result"
    assert events[-1]["target_db"] is None


def test_generator_iterates_lazily(
    main: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Events must be yielded as they arrive, or nothing shows up live."""

    consumed: list[str] = []

    def items() -> Iterator[tuple[str, str, Any]]:
        consumed.append("first")
        yield from _stream_items([_answer_step("SELECT 1")])
        consumed.append("second")
        yield from _stream_items([{"format_and_respond": {"path_state": {}}}])

    _use_stream(main, monkeypatch, items())
    stream = main.stream_agent_response(cast(TextToSQLPayload, {"question": "q"}))

    assert next(stream)["phase"] == "start"
    assert next(stream)["phase"] == "end"
    assert next(stream)["type"] == "sql"
    assert consumed == ["first"]


def test_each_node_reports_start_then_end(
    main: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pair is what keeps the visible label honest: ``start`` names the
    work in progress, ``end`` carries the thought it produced."""

    events = _run(
        main,
        monkeypatch,
        [
            {
                "react_sql_agent": {
                    "path_state": {
                        "thoughts_log": [
                            {"node": "react_sql_agent", "text": "Searching for: orders"}
                        ],
                    },
                    "decision": "unconstructable",
                }
            }
        ],
    )

    steps = [e for e in events if e["type"] == "step"]
    assert [(s["phase"], s["node"], s["thought"]) for s in steps] == [
        ("start", "react_sql_agent", None),
        ("end", "react_sql_agent", "Searching for: orders"),
    ]


def test_start_precedes_the_nodes_own_update(
    main: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A slow node's ``start`` has to reach the client before that node
    returns — that lead time is the whole reason the event exists."""

    order: list[str] = []

    def items() -> Iterator[tuple[str, str, Any]]:
        yield ("start", "react_sql_agent", None)
        order.append("node finished")
        yield ("end", "react_sql_agent", {"path_state": {}})

    _use_stream(main, monkeypatch, items())
    stream = main.stream_agent_response(cast(TextToSQLPayload, {"question": "q"}))
    first = next(stream)

    assert (first["phase"], first["node"]) == ("start", "react_sql_agent")
    assert order == []  # the node had not returned yet


def test_build_state_clears_stale_citations_and_final_response(
    main: ModuleType,
) -> None:
    from types import SimpleNamespace

    state = main._build_state(
        cast(
            TextToSQLPayload,
            {
                "question": "How many orders?",
                "connectors": [SimpleNamespace(dialect="sqlite", database_name="shop")],
                "path_state": {
                    "target_db": "shop",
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
                },
            },
        )
    )

    assert "react_citations" not in state["path_state"]
    assert "react_unread_refused" not in state["path_state"]
    assert "final_response" not in state["path_state"]
    assert state["path_state"]["target_db"] == "shop"


def test_stream_result_delivers_checked_citations_without_transcript_text(
    main: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from auto_ontology.retrieval.evidence import Citations
    from auto_ontology.retrieval.text_to_sql.react import agent as agent_module
    from auto_ontology.retrieval.text_to_sql.react import conversation as conv_module
    from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
    from auto_ontology.retrieval.text_to_sql.react.loop import (
        EpisodeResult,
        Submission,
    )

    secret_turn = "TOP SECRET TURN TEXT 987654"
    secret_note = "  - TOP SECRET NOTE SUMMARY. (turn 33)"

    def fake_search(*_a: object, **_k: object) -> object:
        return SimpleNamespace(
            note=secret_note,
            turns=[
                SimpleNamespace(
                    conversation_id="c1",
                    turn_index=1,
                    session_index=1,
                    time_anchor=None,
                    question="q1",
                    answer=secret_turn,
                    distance=0.1,
                ),
                SimpleNamespace(
                    conversation_id="c1",
                    turn_index=2,
                    session_index=1,
                    time_anchor=None,
                    question="q2",
                    answer="a2",
                    distance=0.2,
                ),
                SimpleNamespace(
                    conversation_id="c1",
                    turn_index=3,
                    session_index=1,
                    time_anchor=None,
                    question="q3",
                    answer="a3",
                    distance=0.3,
                ),
                SimpleNamespace(
                    conversation_id="c1",
                    turn_index=4,
                    session_index=1,
                    time_anchor=None,
                    question="previewed question only",
                    answer="HIDDEN ANSWER",
                    distance=0.9,
                ),
            ],
            by_relevance=[("c1", 1), ("c1", 2), ("c1", 3)],
            nodes=[{"conversation_id": "c1"}],
            withheld_turns=set(),
            withheld_entries=0,
        )

    monkeypatch.setattr(conv_module, "search_semantic", fake_search)

    def episode(_llm: object, ctx: ToolContext, **_k: object) -> EpisodeResult:
        conv_module.conversation(ctx, "rate limit")
        ctx.citations = conv_module.citations(
            ctx,
            ["c1#1", "c1#33", "c1#4", "c1#99", "The fictional booking moved to Elm."],
        )
        assert isinstance(ctx.citations, Citations)
        return EpisodeResult(
            Submission("", "The cap is 4,800.", "", None), "submitted", 2, []
        )

    monkeypatch.setattr(agent_module, "run_episode", episode)

    events = list(
        main.stream_agent_response(
            cast(
                TextToSQLPayload,
                {
                    "question": "What cap did we agree?",
                    "calculation": False,
                    "information": False,
                    "conversation": True,
                    "target_db": "shop",
                    "user_id": "u1",
                },
            )
        )
    )

    result_event = events[-1]
    assert result_event["type"] == "result"
    citations = result_event["answer"]["citations"]
    assert citations == {
        "cited": ["c1#1", "c1#33", "c1#4", "c1#99"],
        "read": ["c1#1"],
        "noted": ["c1#33"],
        "unread": ["c1#4"],
        "unseen": ["c1#99"],
    }
    serialized = str(citations)
    assert secret_turn not in serialized
    assert "TOP SECRET" not in serialized
    assert "HIDDEN ANSWER" not in serialized


def test_stream_clears_stale_citations_even_when_initial_state_carried_them(
    main: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    stale_citations = {
        "cited": ("old#1",),
        "read": ("old#1",),
        "unread": (),
        "unseen": (),
        "noted": (),
    }
    monkeypatch.setattr(
        main,
        "_build_state",
        lambda _payload: {"path_state": {"react_citations": stale_citations}},
    )
    monkeypatch.setattr(
        main,
        "run_steps",
        lambda _state, _steps: _stream_items(
            [
                _answer_step("SELECT 42"),
                {
                    "format_and_respond": {
                        "path_state": {
                            "final_response": {
                                "response": "42",
                                "sql_code": "SELECT 42",
                            }
                        }
                    }
                },
            ]
        ),
    )

    events = list(
        main.stream_agent_response(cast(TextToSQLPayload, {"question": "how many?"}))
    )

    assert events[-1]["type"] == "result"
    assert "citations" not in events[-1]["answer"]


def test_failed_partial_and_unconstructable_streams_never_emit_citations(
    main: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Unconstructable step even when react_sql_agent recorded refused citations.
    events = _run(
        main,
        monkeypatch,
        [
            {
                "react_sql_agent": {
                    "decision": "unconstructable",
                    "path_state": {
                        "react_citations": {
                            "cited": ("c1#15",),
                            "read": (),
                            "unread": ("c1#15",),
                            "unseen": (),
                            "noted": (),
                        }
                    },
                }
            },
            {
                "unconstructable_sql_response": {
                    "path_state": {"final_response": {"response": "Could not answer."}}
                }
            },
        ],
    )
    assert events[-1]["type"] == "result"
    assert "citations" not in events[-1]["answer"]

    # 2. format_and_respond recorded an error via handle_error (no final_response).
    errored = _run(
        main,
        monkeypatch,
        [
            {
                "react_sql_agent": {
                    "decision": "valid_sql",
                    "path_state": {
                        "sql_code": "SELECT 1",
                        "react_citations": {
                            "cited": ("c1#14",),
                            "read": ("c1#14",),
                            "unread": (),
                            "unseen": (),
                            "noted": (),
                        },
                    },
                }
            },
            {
                "format_and_respond": {
                    "path_state": {"error": {"type": "RuntimeError", "message": "boom"}}
                }
            },
        ],
    )
    assert errored[-1]["type"] == "result"
    assert "citations" not in errored[-1]["answer"]

    # 3. Unhandled exception mid-stream -> error event with partial_answer has no citations.
    def fail_mid_stream(_state: Any, _steps: Any) -> Iterator[tuple[str, str, Any]]:
        yield ("start", "react_sql_agent", None)
        yield (
            "end",
            "react_sql_agent",
            {
                "decision": "valid_sql",
                "path_state": {
                    "sql_code": "SELECT 1",
                    "react_citations": {
                        "cited": ("c1#14",),
                        "read": ("c1#14",),
                        "unread": (),
                        "unseen": (),
                        "noted": (),
                    },
                },
            },
        )
        raise RuntimeError("downstream crash")

    _use_stream(main, monkeypatch, fail_mid_stream(None, None))
    error_events = list(
        main.stream_agent_response(cast(TextToSQLPayload, {"question": "q"}))
    )
    assert error_events[-1]["type"] == "error"
    assert "citations" not in error_events[-1]
    assert "citations" not in error_events[-1]["partial_answer"]


def test_get_agent_response_with_state_drops_stale_citations_on_new_turn(
    main: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    stale = {
        "cited": ("old#1",),
        "read": ("old#1",),
        "unread": (),
        "unseen": (),
        "noted": (),
    }
    monkeypatch.setattr(
        main,
        "_build_state",
        lambda _payload: {"path_state": {"react_citations": stale}},
    )
    monkeypatch.setattr(
        main,
        "run_steps",
        lambda _state, _steps: _stream_items(
            [
                _answer_step("SELECT 1"),
                {
                    "format_and_respond": {
                        "path_state": {
                            "final_response": {"response": "1", "sql_code": "SELECT 1"}
                        }
                    }
                },
            ]
        ),
    )

    result = main.get_agent_response_with_state(
        cast(TextToSQLPayload, {"question": "how many?"})
    )

    assert "citations" not in result
    assert "react_citations" not in result["path_state"]


def test_predicted_reply_with_refused_citations_emits_no_citations(
    main: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    events = _run(
        main,
        monkeypatch,
        [
            {
                "react_sql_agent": {
                    "decision": "predicted",
                    "path_state": {
                        "react_citations": {
                            "cited": ("c1#14",),
                            "read": ("c1#14",),
                            "unread": (),
                            "unseen": (),
                            "noted": (),
                        },
                        "final_response": {
                            "response": "Predicted 12.",
                            "sql_code": "",
                            "citations": {
                                "cited": ["c1#14"],
                                "read": ["c1#14"],
                                "noted": [],
                                "unread": [],
                                "unseen": [],
                            },
                        },
                    },
                }
            }
        ],
    )

    assert events[-1]["type"] == "result"
    assert "citations" not in events[-1]["answer"]


def test_stream_result_delivers_the_assumptions_of_the_answer(
    main: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ``result`` event is what the chat UI, REST callers and the MCP
    server read, so the assumptions have to be in its ``answer`` (#1410)."""

    assumptions = "Open means no payment names the bill."
    final_response = {
        "response": "5,776.50 is still due.",
        "sql_code": "SELECT 5776.5",
        "assumptions": assumptions,
    }
    steps = [
        {
            "react_sql_agent": {
                "path_state": {
                    "sql_code": "SELECT 5776.5",
                    "react_assumptions": assumptions,
                },
                "decision": "valid_sql",
            }
        },
        {"format_and_respond": {"path_state": {"final_response": final_response}}},
    ]

    events = _run(main, monkeypatch, steps)

    assert events[-1]["type"] == "result"
    assert events[-1]["answer"]["assumptions"] == assumptions

    _use_stream(main, monkeypatch, _stream_items(steps))
    result = main.get_agent_response_with_state(
        cast(TextToSQLPayload, {"question": "how much is still due?"})
    )
    assert result["assumptions"] == assumptions


def test_stale_assumptions_never_reach_a_new_turn(
    main: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    stale = "An old reading of the question."
    state = main._build_state(
        cast(
            TextToSQLPayload,
            {
                "question": "How many orders?",
                "connectors": [SimpleNamespace(dialect="sqlite", database_name="shop")],
                "path_state": {
                    "target_db": "shop",
                    "react_assumptions": stale,
                    "final_response": {"response": "Old", "assumptions": stale},
                },
            },
        )
    )
    assert "react_assumptions" not in state["path_state"]
    assert "final_response" not in state["path_state"]

    # Carried in anyway, it is dropped when the agent's step does not set it.
    monkeypatch.setattr(
        main,
        "_build_state",
        lambda _payload: {"path_state": {"react_assumptions": stale}},
    )
    monkeypatch.setattr(
        main,
        "run_steps",
        lambda _state, _steps: _stream_items(
            [
                _answer_step("SELECT 1"),
                {
                    "format_and_respond": {
                        "path_state": {
                            "final_response": {"response": "1", "sql_code": "SELECT 1"}
                        }
                    }
                },
            ]
        ),
    )
    result = main.get_agent_response_with_state(
        cast(TextToSQLPayload, {"question": "how many?"})
    )
    assert "assumptions" not in result
    assert "react_assumptions" not in result["path_state"]
