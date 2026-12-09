# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import MagicMock

from auto_ontology.retrieval.interactive.merge import merge_clarification

# Controlled merge fixtures for the confirmed-predicate regression: the user
# first confirmed a stored-density cutoff (>3 g/cm³) and a null policy
# (exclude missing density); the turns below are the later replies.
_CURRENT_QUESTION = (
    "List the Super-Earth planets whose stored density is greater than "
    "3 g/cm³, excluding planets with missing density."
)
_QUESTION = "Should the density cutoff stay as part of the definition?"

_VAGUE_TURN = {
    "q": _QUESTION,
    "a": "I do not use that name, and I do not have a precise cutoff in mind.",
}
_REPLACEMENT_TURN = {
    "q": _QUESTION,
    "a": "Replace my prior cutoff with stored density >4.",
}
_RETRACTION_TURN = {
    "q": _QUESTION,
    "a": "Drop the density cutoff entirely, and include planets with "
    "missing density too.",
}


def _rendered_prompt(turn: dict) -> str:
    """Run merge_clarification with a stub LLM and return the prompt it saw,
    with whitespace collapsed so line wrapping in the template is irrelevant."""
    llm = MagicMock()
    llm.invoke.return_value.content = "merged question"
    merge_clarification(_CURRENT_QUESTION, turn, llm)
    # safe_invoke_text wraps the prompt as [HumanMessage(content=prompt)].
    messages = llm.invoke.call_args[0][0]
    return " ".join(messages[0].content.split())


def test_merge_returns_stripped_llm_output() -> None:
    llm = MagicMock()
    llm.invoke.return_value.content = "  merged question \n"
    result = merge_clarification(_CURRENT_QUESTION, _VAGUE_TURN, llm)
    assert result == "merged question"


def test_merge_prompt_passes_confirmed_predicate_and_answer() -> None:
    prompt = _rendered_prompt(_VAGUE_TURN)
    assert "stored density is greater than 3 g/cm³" in prompt
    assert "excluding planets with missing density" in prompt
    assert _VAGUE_TURN["a"] in prompt


def test_merge_prompt_wording_keeps_predicate_unless_explicitly_superseded() -> None:
    """Wording pin: a non-specific later reply must not erase a confirmed
    predicate — the prompt may only let an explicit replacement or retraction
    supersede it, with field, operator, threshold, units, and null policy
    carried over."""
    prompt = _rendered_prompt(_VAGUE_TURN)
    assert (
        "is superseded only when the new answer explicitly replaces it "
        "with a different value or explicitly retracts it" in prompt
    )
    assert (
        "field, operator, threshold, units, and null policy all stay "
        "exactly as confirmed" in prompt
    )
    assert "Expressing uncertainty is not a replacement or a retraction" in prompt
    assert (
        "objects to a category or term name, or says the user has no precise "
        "value in mind leaves every confirmed predicate in force" in prompt
    )


def test_merge_prompt_wording_honours_explicit_replacement() -> None:
    """Wording pin: an explicit correction to >4 replaces the >3 cutoff, and
    the replaced predicate must not stay active alongside its replacement."""
    prompt = _rendered_prompt(_REPLACEMENT_TURN)
    assert _REPLACEMENT_TURN["a"] in prompt
    assert (
        "do not retain the replaced predicate as an active constraint "
        "alongside its replacement" in prompt
    )


def test_merge_prompt_wording_honours_explicit_retraction() -> None:
    """Wording pin: an explicit removal drops the predicate entirely."""
    prompt = _rendered_prompt(_RETRACTION_TURN)
    assert _RETRACTION_TURN["a"] in prompt
    assert "When it explicitly retracts one, remove it" in prompt


def test_merge_prompt_wording_keeps_predicate_on_unresolved_conflict() -> None:
    """Wording pin: a reply that conflicts without resolving the conflict
    must not cause a silent rewrite of the confirmed predicate, and an
    explicit contradiction counts as a replacement, not a conflict."""
    prompt = _rendered_prompt(_VAGUE_TURN)
    assert (
        "keep the confirmed predicate as-is instead of silently rewriting it" in prompt
    )
    assert (
        "An explicit contradiction of a confirmed predicate counts as a "
        "replacement (or a retraction), not an unresolved conflict" in prompt
    )


def test_merge_prompt_wording_misunderstanding_rule_cannot_alter_predicate() -> None:
    """Wording pin: the rule that lets a vague answer, or one indicating a
    misunderstanding, be reflected in the user's words is scoped so it
    cannot alter a confirmed predicate — except when the answer
    explicitly replaces or retracts it, which the explicit-change rules
    above already require."""
    prompt = _rendered_prompt(_VAGUE_TURN)
    assert "but never alter a confirmed predicate" in prompt
    assert "unless the answer explicitly replaces or retracts it" in prompt
