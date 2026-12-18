# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for bounded conversational follow-up resolution."""

from types import SimpleNamespace

from pytest import MonkeyPatch

from auto_ontology.retrieval.text_to_sql import follow_up

_HISTORY = [
    {
        "question": "Show revenue for July",
        "response": "Revenue is aggregated by month.",
        "sql_code": "SELECT SUM(revenue) FROM sales WHERE month = 'July'",
    }
]


def test_no_history_skips_the_llm(monkeypatch: MonkeyPatch) -> None:
    def fail_if_called(*args, **kwargs):
        raise AssertionError("resolver should not be invoked")

    monkeypatch.setattr(follow_up, "invoke_with_structured_output", fail_if_called)

    assert follow_up.resolve_follow_up(
        question="Show revenue", history=[], llm=object()
    ) == (False, "Show revenue")


def test_independent_question_is_never_rewritten(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setattr(
        follow_up,
        "invoke_with_structured_output",
        lambda *args, **kwargs: SimpleNamespace(
            is_follow_up=False,
            standalone_question="A model-mutated question",
        ),
    )

    assert follow_up.resolve_follow_up(
        question="Count customers", history=_HISTORY, llm=object()
    ) == (False, "Count customers")


def test_follow_up_uses_standalone_question(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setattr(
        follow_up,
        "invoke_with_structured_output",
        lambda *args, **kwargs: SimpleNamespace(
            is_follow_up=True,
            standalone_question="Show revenue for August",
        ),
    )

    assert follow_up.resolve_follow_up(
        question="What about August?", history=_HISTORY, llm=object()
    ) == (True, "Show revenue for August")


def test_resolver_failure_falls_back_to_original(monkeypatch: MonkeyPatch) -> None:
    def raise_error(*args, **kwargs):
        raise RuntimeError("LLM unavailable")

    monkeypatch.setattr(follow_up, "invoke_with_structured_output", raise_error)

    assert follow_up.resolve_follow_up(
        question="What about August?", history=_HISTORY, llm=object()
    ) == (False, "What about August?")


def test_only_cross_database_turns_carry_a_rewrite_caution() -> None:
    previous = {**_HISTORY[0], "database_context": "different"}
    mixed = follow_up._format_history([previous, _HISTORY[0]])
    old, current = mixed.split("Turn 2")
    assert "different database" in old
    assert "recheck" in old
    assert "different database" not in current
    assert current == follow_up._format_history(_HISTORY).removeprefix("Turn 1")
    assert "Final SQL:" in old


def test_switch_keeps_an_explicit_comparison_in_the_rewrite_prompt(
    monkeypatch: MonkeyPatch,
) -> None:
    from typing import Any

    question = "Compare that July total with Finance, excluding refunds this time."
    history = [{**_HISTORY[0], "database_context": "different"}]
    prompts: list[str] = []

    def capture(_llm: Any, messages: list[Any], _model: Any) -> SimpleNamespace:
        prompts.append(messages[0].content)
        return SimpleNamespace(is_follow_up=True, standalone_question=question)

    monkeypatch.setattr(follow_up, "invoke_with_structured_output", capture)
    assert follow_up.resolve_follow_up(
        question=question, history=history, llm=object()
    ) == (True, question)
    (prompt,) = prompts
    assert question in prompt
    assert "Show revenue for July" in prompt
    assert "unless the user explicitly" in prompt
    assert "compare" in prompt
