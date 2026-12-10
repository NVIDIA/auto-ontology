# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import re
import time
from unittest.mock import MagicMock, patch

import pytest

from auto_ontology.retrieval.interactive.coordinator import (
    _accepts_any_value,
    _apply_debug_seed,
    _apply_follow_up_seed,
    _currency_before,
    _fields_before_thresholds,
    _format_user_clarifications,
    _lost_thresholds,
    _merge_dropped_confirmed_threshold,
    _numeric_thresholds,
    _run_sql_generation,
    _threshold_spans,
    apply_user_answer,
    create_session,
    step,
)
from auto_ontology.retrieval.interactive.types import (
    InteractivePhase,
    SubmitSQLAction,
    TurnType,
)
from auto_ontology.retrieval.interactive.state import InteractiveSessionState


def _make_session(**kwargs):
    defaults = dict(
        session_id="s1",
        task_id="t1",
        db_name="alien",
        db_schema="TABLE aliens ...",
        external_kb="[]",
        original_question="test question",
        working_question="test question",
    )
    defaults.update(kwargs)
    return InteractiveSessionState(**defaults)


def test_step_requires_turn_type():
    """The coordinator no longer classifies turns itself — callers must
    supply turn_type from their own protocol state."""
    sess = _make_session()
    with pytest.raises(TypeError):
        step(sess)  # missing required keyword-only argument


def test_step_rejects_none_turn_type():
    sess = _make_session()
    with pytest.raises(ValueError):
        step(sess, turn_type=None)


def test_debug_seed_sets_error():
    sess = _make_session()
    _apply_debug_seed(sess, debug_error="column X does not exist")
    assert sess.path_state["error"] == "column X does not exist"


def test_debug_seed_no_error_injects_wrong_result_hint():
    sess = _make_session()
    _apply_debug_seed(sess, debug_error=None)
    assert "SQL produced incorrect results" in sess.path_state["error"]


def test_step_routes_exec_error_through_debug_path():
    """End-to-end (no live DB/orchestrator): a caller that already extracted
    the DB error from its own submit response (see coordinator.step's
    turn_type/debug_error params) drives it through the real
    coordinator.step() and gets the real error seeded, not the generic
    wrong-result hint."""
    sess = _make_session()
    sess.path_state["sql_code"] = (
        "SELECT bad_column FROM aliens"  # prior failed attempt
    )

    actual_error = 'column "bad_column" does not exist'

    with patch(
        "auto_ontology.retrieval.interactive.coordinator._run_sql_generation",
        return_value="SELECT column FROM aliens",
    ) as mock_gen:
        action = step(sess, turn_type=TurnType.DEBUG, debug_error=actual_error)

    mock_gen.assert_called_once()
    assert isinstance(action, SubmitSQLAction)
    assert action.sql == "SELECT column FROM aliens"
    assert sess.path_state["error"] == actual_error


def test_follow_up_seed_sets_working_question():
    sess = _make_session()
    _apply_follow_up_seed(sess, follow_up_question="Show totals for 2023.")
    assert sess.working_question == "Show totals for 2023."


def test_follow_up_seed_falls_back_to_existing_question_when_empty():
    sess = _make_session(working_question="prior question")
    _apply_follow_up_seed(sess, follow_up_question="")
    assert sess.working_question == "prior question"


def test_follow_up_seed_clears_sql_keys():
    sess = _make_session()
    sess.path_state["sql_code"] = "SELECT 1"
    sess.path_state["normalized_question"] = "old"
    sess.path_state["sql_is_snapshot"] = True
    sess.last_submitted_sql = "SELECT 1"
    _apply_follow_up_seed(sess, follow_up_question="Show totals.")
    assert "sql_code" not in sess.path_state
    assert sess.last_submitted_sql == ""
    assert "normalized_question" not in sess.path_state
    assert "sql_is_snapshot" not in sess.path_state


def test_step_initial_sets_question():
    sess = _make_session(original_question="", working_question="")
    with (
        patch(
            "auto_ontology.retrieval.interactive.coordinator._run_sql_generation",
            return_value="SELECT 1",
        ),
        patch(
            "auto_ontology.retrieval.interactive.coordinator.should_clarify",
            return_value=(False, None),
        ),
    ):
        step(sess, turn_type=TurnType.INITIAL, initial_question="How many aliens?")
    assert sess.working_question == "How many aliens?"
    assert sess.original_question == "How many aliens?"


def test_apply_user_answer_merges_question():
    sess = _make_session()
    sess._pending_question = "Which year?"
    mock_llm = MagicMock()
    mock_llm.invoke.return_value.content = "How many aliens were observed in 2023?"
    with (
        patch(
            "auto_ontology.retrieval.interactive.coordinator._get_llm",
            return_value=mock_llm,
        ),
        # merge_clarification is called with _get_fast_llm(), not _get_llm() —
        # both must be mocked or the real (unmocked) LLM client gets used instead.
        patch(
            "auto_ontology.retrieval.interactive.coordinator._get_fast_llm",
            return_value=mock_llm,
        ),
    ):
        apply_user_answer(sess, "2023")
    assert sess.working_question == "How many aliens were observed in 2023?"
    assert len(sess.clarify_history) == 1
    assert sess.clarify_history[0] == {"q": "Which year?", "a": "2023"}
    assert sess._pending_question is None


def test_apply_user_answer_no_pending_still_merges():
    """Even with no pending question, apply_user_answer should not crash."""
    sess = _make_session()
    sess._pending_question = None
    mock_llm = MagicMock()
    mock_llm.invoke.return_value.content = "test question"
    with patch(
        "auto_ontology.retrieval.interactive.coordinator._get_llm",
        return_value=mock_llm,
    ):
        apply_user_answer(sess, "some answer")  # should not raise


# ── Confirmed-predicate guard ─────────────────────────────────────────────
#
# Regression fixtures for the merge dropping a confirmed predicate: the user
# confirmed a stored-density cutoff (>3 g/cm³) and a null policy (exclude
# missing density); the merge model is stubbed to return a question with the
# density filter dropped.

_DENSITY_QUESTION = (
    "List the Super-Earth planets whose stored density is greater than "
    "3 g/cm³, excluding planets with missing density."
)
_DROPPED_MERGE = "List the Super-Earth planets."


def _answer_with_stubbed_merge(
    merged_text: str, answer: str
) -> InteractiveSessionState:
    sess = _make_session(
        original_question=_DENSITY_QUESTION, working_question=_DENSITY_QUESTION
    )
    sess._pending_question = "Should the density cutoff stay as part of the definition?"
    mock_llm = MagicMock()
    mock_llm.invoke.return_value.content = merged_text
    with (
        patch(
            "auto_ontology.retrieval.interactive.coordinator._get_llm",
            return_value=mock_llm,
        ),
        patch(
            "auto_ontology.retrieval.interactive.coordinator._get_fast_llm",
            return_value=mock_llm,
        ),
    ):
        apply_user_answer(sess, answer)
    return sess


def test_merge_guard_keeps_previous_question_on_vague_answer() -> None:
    """A merge that drops the confirmed >3 threshold after a non-specific
    reply (no number, no replacement/retraction language) is rejected: the
    previous question, predicate included, is kept."""
    sess = _answer_with_stubbed_merge(
        _DROPPED_MERGE,
        "I do not use that name, and I do not have a precise cutoff in mind.",
    )
    assert sess.working_question == _DENSITY_QUESTION


def test_merge_guard_keeps_previous_question_for_negated_value_replies() -> None:
    """Regression (CodeRabbit #996): a negated number ("The cutoff is not
    four.") and a negated any-value phrase ("I am not saying any density
    is acceptable.") reject the candidate, they do not supply it — the
    merge that drops the confirmed >3 threshold is rejected and the
    previous question is kept."""
    for answer in (
        "The cutoff is not four.",
        "I am not saying any density is acceptable.",
    ):
        sess = _answer_with_stubbed_merge(_DROPPED_MERGE, answer)
        assert sess.working_question == _DENSITY_QUESTION, answer


def test_merge_guard_accepts_affirmative_retraction_after_negated_phrase() -> None:
    """Regression (CodeRabbit #996): a negated any-value phrase early in
    the answer does not end the check — a later affirmative retraction
    ("...; any density is acceptable now.") grants the permission, so
    the merge that drops the confirmed >3 threshold is accepted. The
    paired control — an answer with only the negated phrase — stays
    rejected, as the negated-replies test above pins."""
    sess = _answer_with_stubbed_merge(
        _DROPPED_MERGE,
        "I did not say any density is acceptable earlier; "
        "any density is acceptable now.",
    )
    assert sess.working_question == _DROPPED_MERGE


# ── A negation governs an or-joined list of any-value phrases ─────────────
#
# Regression (CodeRabbit #996): the second phrase in "I'm not saying
# any density is acceptable, or any value is fine" has no negation in
# its own look-back window — the backward scan stops at the comma — so
# it counted as permission and the guard stood down. The negation now
# carries forward across a purely connective gap.


def test_accepts_any_value_negation_governs_or_joined_list() -> None:
    """One negation can govern a list of any-value phrases: in "I'm not
    saying any density is acceptable, or any value is fine" the second
    phrase's own look-back window holds no negation, but the gap
    between the matches is purely connective, so the negation carries
    forward and neither phrase counts. The line is drawn at pure
    connectives: the semicolon retraction pinned above ("...acceptable
    earlier; any density is acceptable now") starts a fresh statement
    and counts."""
    lost = _lost_thresholds(_DENSITY_QUESTION, _DROPPED_MERGE)
    assert not _accepts_any_value(
        "I'm not saying any density is acceptable, or any value is fine",
        lost,
    )
    assert not _accepts_any_value(
        "I'm not saying any density is acceptable or any value is fine",
        lost,
    )
    # A third phrase chained onto the same list is governed too.
    assert not _accepts_any_value(
        "I'm not saying any density is acceptable, or any value is "
        "fine, or any cutoff is ok",
        lost,
    )


def test_merge_guard_keeps_previous_question_for_or_joined_negation() -> None:
    """End to end through the guard: the or-joined negation grants no
    permission, so the merge that drops the confirmed >3 threshold is
    silent and the previous question is kept."""
    sess = _answer_with_stubbed_merge(
        _DROPPED_MERGE,
        "I'm not saying any density is acceptable, or any value is fine",
    )
    assert sess.working_question == _DENSITY_QUESTION


def test_merge_guard_keeps_previous_question_for_quoted_negated_phrase() -> None:
    """Regression (CodeRabbit #996): a quoted phrase is still negated —
    in "I never really said 'any density is acceptable'" the quotation
    mark is not a word, so "never" stays inside the look-back window
    and the merge that drops the confirmed >3 threshold is rejected."""
    sess = _answer_with_stubbed_merge(
        _DROPPED_MERGE,
        "I never really said 'any density is acceptable'",
    )
    assert sess.working_question == _DENSITY_QUESTION


def test_merge_guard_keeps_previous_question_for_double_contraction() -> None:
    """Regression (CodeRabbit #996): a double contraction is still a
    negation — in "I wouldn't've said any density is acceptable" the
    look-back must group the contraction as "wouldn't" (as the word
    pattern does), so the merge that drops the confirmed >3 threshold
    is rejected."""
    sess = _answer_with_stubbed_merge(
        _DROPPED_MERGE,
        "I wouldn't've said any density is acceptable",
    )
    assert sess.working_question == _DENSITY_QUESTION


def test_merge_guard_repeated_negated_candidates_stay_fast() -> None:
    """Regression (CodeRabbit #996): the negation look-back used to split
    the whole answer prefix for every candidate, so an answer repeating
    a negated candidate ("not four grams; " over and over) was
    quadratic — seconds at 64k chars. The look-back now stays inside
    its word window; the answer still supplies nothing, so the guard
    still fires."""
    answer = "not four grams; " * 4000
    start = time.perf_counter()
    assert _merge_dropped_confirmed_threshold(_DENSITY_QUESTION, _DROPPED_MERGE, answer)
    assert time.perf_counter() - start < 2.0


def test_merge_guard_many_lost_thresholds_stay_fast() -> None:
    """Regression (CodeRabbit #996): the field walk-back used to
    re-tokenize the whole question before every lost threshold, so an
    answer naming no field cost a full scan per threshold — seconds
    once a long question dropped hundreds of them. The fields are now
    computed from a single tokenization; the answer still names no
    field, so the guard still fires."""
    question = (
        "List things "
        + "filler text " * 12000
        + "where "
        + ", ".join(f"field{i} greater than {i}" for i in range(600))
        + "."
    )
    start = time.perf_counter()
    assert _merge_dropped_confirmed_threshold(
        question, "List things.", "Any name is fine."
    )
    assert time.perf_counter() - start < 2.0
    # Chained bounds ("density > 1 and > 2 and ...") must stay fast
    # too: the range carry is shape-bound to one connective and one
    # previous bound, so no walk crosses the whole chain — and the
    # chain's elliptical bounds have no attributable field, so the
    # guard still fires fail-safe.
    chained = "density " + " and ".join(f"> {i}" for i in range(1, 4001)) + "."
    start = time.perf_counter()
    assert _merge_dropped_confirmed_threshold(
        chained, "List things.", "Any density is acceptable."
    )
    assert time.perf_counter() - start < 2.0
    # The same chain joined by commas ("density > 1, > 2, ..."): symbol
    # operators are not word tokens, so the value phase must take one
    # number only — otherwise each walk crosses the whole digit run.
    comma_chained = "density " + ", ".join(f"> {i}" for i in range(1, 4001)) + "."
    start = time.perf_counter()
    assert _merge_dropped_confirmed_threshold(
        comma_chained, "List things.", "Any density is acceptable."
    )
    assert time.perf_counter() - start < 2.0


def test_merge_guard_accepts_affirmative_replies_after_clause_punctuation() -> None:
    """A negation in an earlier clause does not negate the phrase that
    follows it: "I don't care, any density is fine." grants the
    permission, and "Don't worry, greater than four." supplies the value
    — the merge that drops the confirmed >3 threshold is accepted."""
    for answer in (
        "I don't care, any density is fine.",
        "Not sure. Any density is fine.",
        "Doesn't matter, any density is acceptable.",
        "Don't worry, greater than four.",
        "No, not that. Four grams per cubic centimetre.",
        "I don't care - any density is fine.",
        "I don't care \u2013 any density is fine.",
    ):
        sess = _answer_with_stubbed_merge(_DROPPED_MERGE, answer)
        assert sess.working_question == _DROPPED_MERGE, answer


def test_merge_guard_accepts_merge_after_explicit_replacement() -> None:
    """Control: the user supplies a new cutoff, so a merge that replaces >3
    with >4 is accepted even though the old threshold is gone."""
    merged = (
        "List the Super-Earth planets whose stored density is greater than "
        "4 g/cm³, excluding planets with missing density."
    )
    sess = _answer_with_stubbed_merge(
        merged, "Replace my prior cutoff with stored density >4."
    )
    assert sess.working_question == merged


def test_merge_guard_accepts_merge_after_explicit_retraction() -> None:
    """Control: the user explicitly drops the cutoff, so a merge without it
    is accepted."""
    sess = _answer_with_stubbed_merge(
        _DROPPED_MERGE,
        "Drop the density cutoff entirely, and include planets with "
        "missing density too.",
    )
    assert sess.working_question == _DROPPED_MERGE


def test_merge_guard_accepts_merge_that_keeps_threshold() -> None:
    """Control: a merge that carries the >3 threshold over (reworded) after
    a vague reply is accepted — the guard only fires on a lost threshold."""
    merged = (
        "List the Super-Earth planets with stored density greater than "
        "3 g/cm³, excluding planets with missing density."
    )
    sess = _answer_with_stubbed_merge(
        merged,
        "I do not use that name, and I do not have a precise cutoff in mind.",
    )
    assert sess.working_question == merged


def test_merge_guard_accepts_merge_after_keyword_free_retraction() -> None:
    """Regression: "There should be no density cutoff" retracts the cutoff
    without any retraction keyword and without a digit. The merge that
    drops it must be accepted — the guard must not resurrect a predicate
    the user explicitly removed."""
    sess = _answer_with_stubbed_merge(
        _DROPPED_MERGE,
        "There should be no density cutoff.",
    )
    assert sess.working_question == _DROPPED_MERGE


def test_merge_guard_accepts_merge_rewording_threshold_as_exceeding() -> None:
    """A merge that rewords ">3" as "exceeding 3" after a vague reply keeps
    the threshold — the guard compares (operator, value) pairs, and
    "exceeding" canonicalizes to ">"."""
    merged = (
        "List the Super-Earth planets with stored density exceeding "
        "3 g/cm³, excluding planets with missing density."
    )
    sess = _answer_with_stubbed_merge(
        merged,
        "I do not use that name, and I do not have a precise cutoff in mind.",
    )
    assert sess.working_question == merged


def test_merge_guard_keeps_previous_question_when_operator_flips() -> None:
    """The threshold is stored with its operator, so a merge that flips
    ">3" to "<3" after a vague reply counts as losing the confirmed
    threshold and is rejected."""
    merged = (
        "List the Super-Earth planets whose stored density is less than "
        "3 g/cm³, excluding planets with missing density."
    )
    sess = _answer_with_stubbed_merge(
        merged,
        "I do not use that name, and I do not have a precise cutoff in mind.",
    )
    assert sess.working_question == _DENSITY_QUESTION


def test_merge_guard_stands_down_for_instead_name_objection() -> None:
    """Known limitation, pinned: a name objection phrased with "instead"
    reads as retraction language, so the guard stands down and a merge
    that drops the threshold is accepted. Only the merge prompt's rules
    defend the predicate here — see the guard's header comment."""
    sess = _answer_with_stubbed_merge(
        _DROPPED_MERGE,
        "Call them 'rocky planets' instead, that name works better.",
    )
    assert sess.working_question == _DROPPED_MERGE


def test_merge_guard_recognises_retraction_phrasings() -> None:
    """Direct pins for the answer-side matching: retractions phrased with
    inflected keywords ("removing", "dropped", "deleted") or with no
    keyword at all must stand the guard down, while the vague reply from
    the issue must not."""
    retractions = (
        "I am removing the density cutoff.",
        "We removed it, actually.",
        "Consider it dropped.",
        "That filter was deleted.",
        "There should be no density cutoff.",
        "Don't filter by density.",
        "Do not filter by density.",
        "Don’t filter by density.",
        "Don't use a cutoff.",
        "Don't use a density cutoff.",
        "I don't want any density filter.",
        "Don't apply the density filter.",
        "Don't apply the filter.",
        "Do not want a cutoff.",
        "I don't need the cutoff.",
        "Omit the cutoff.",
        "Leave out the cutoff.",
        "Take out the cutoff.",
        "Include all planets regardless of density.",
        "Never mind the cutoff.",
        "The cutoff isn't needed.",
        "No need for a cutoff.",
        "List them without the cutoff.",
        "Just skip the cutoff.",
        "Skip filtering by density.",
        "Get rid of it, please.",
        "The cutoff should be four grams per cubic centimetre.",
        "Four grams per cubic centimetre.",
        "The cutoff should be four.",
        "Density should be greater than four.",
        "Any density above four is fine.",
        "Any density is acceptable.",
        "Any value is fine.",
    )
    for answer in retractions:
        assert not _merge_dropped_confirmed_threshold(
            _DENSITY_QUESTION, _DROPPED_MERGE, answer
        ), answer
    vague_replies = (
        "I do not use that name, and I do not have a precise cutoff in mind.",
        "I have no precise cutoff in mind.",
        "I have no clear cutoff in mind.",
        "I forgot the exact number.",
        "Just skip this question.",
        "I can't say without more info.",
        "Pick one of the two options.",
        "Give me one second to think.",
        "Give me two days to check.",
        "I have two points to make about the name.",
        "The cutoff is one of the things I don't understand.",
        "The cutoff slipped my mind, just one question.",
        "The number one problem is the name.",
        "Any name is fine.",
        "Any is fine.",
        "Any one is fine.",
        # Negated candidates do not supply the value. A negated bound
        # ("should not be greater than four") states a bound, not a
        # rejection, but it still fails safe and keeps the old question.
        # A correction after a negation ("not three but four") is not
        # picked up either — known limitation, also fails safe, as is a
        # "not" before a comma-separated aside ("I would not, honestly,
        # say any density is acceptable."), which the clause cutoff
        # leaves outside the look-back.
        "The cutoff is not four.",
        "Density isn't four grams.",
        "Density is not four grams per cubic centimetre.",
        "Density should not be greater than four.",
        "The cutoff is not three but four.",
        "I am not saying any density is acceptable.",
        "I am not saying that any density is acceptable.",
    )
    for answer in vague_replies:
        assert _merge_dropped_confirmed_threshold(
            _DENSITY_QUESTION, _DROPPED_MERGE, answer
        ), answer


def test_merge_guard_accepts_merge_after_word_form_replacement() -> None:
    """A digit-free replacement stated in words ("four grams per cubic
    centimetre") is a value, not vagueness: a merge that changes >3 to
    >4 is accepted."""
    merged = (
        "List the Super-Earth planets whose stored density is greater than "
        "4 g/cm³, excluding planets with missing density."
    )
    sess = _answer_with_stubbed_merge(
        merged, "The cutoff should be four grams per cubic centimetre."
    )
    assert sess.working_question == merged


def test_merge_guard_accepts_merge_after_any_value_removal() -> None:
    """A digit-free removal stated in words ("Any density is acceptable")
    drops the constraint on a field named in the previous question, so
    a merge without the cutoff is accepted."""
    sess = _answer_with_stubbed_merge(_DROPPED_MERGE, "Any density is acceptable.")
    assert sess.working_question == _DROPPED_MERGE


def test_merge_guard_accepts_merge_after_word_form_comparison() -> None:
    """A digit-free replacement stated as a comparison in words
    ("Density should be greater than four.") is a value, not vagueness:
    a merge that changes >3 to >4 is accepted."""
    merged = (
        "List the Super-Earth planets whose stored density is greater than "
        "4 g/cm³, excluding planets with missing density."
    )
    sess = _answer_with_stubbed_merge(merged, "Density should be greater than four.")
    assert sess.working_question == merged


def test_merge_guard_keeps_previous_question_for_any_name_when_question_names_it() -> (
    None
):
    """The "any <field> is acceptable" stand-down is anchored to the lost
    threshold: the field must be the first content word walking back
    from the lost threshold's operator, so "Any name is fine." and "Any
    planet is fine." must still fire when the question mentions a name
    or the planet entity outside the predicate."""
    previous = (
        "List the name of each planet whose density is greater than "
        "3 g/cm³, ordered by name, excluding planets with missing density."
    )
    assert _merge_dropped_confirmed_threshold(
        previous, _DROPPED_MERGE, "Any name is fine."
    )
    assert _merge_dropped_confirmed_threshold(
        "List the name of planets with density > 3 g/cm³.",
        _DROPPED_MERGE,
        "Any name is fine.",
    )
    assert _merge_dropped_confirmed_threshold(
        "Which planet has density greater than 3?",
        _DROPPED_MERGE,
        "Any planet is fine.",
    )


def test_merge_guard_accepts_valid_removal_after_unrelated_phrase() -> None:
    """Regression (CodeRabbit #996): the any-value scan must not stop
    at the first phrase that names no lost threshold — "Any name is
    fine; any density is acceptable." still removes the density cutoff,
    and a function-word phrase ("Any is fine.") before it does not stop
    the scan either. The paired control — "Any name is fine." on its
    own — still fires, as the test above pins."""
    for answer in (
        "Any name is fine; any density is acceptable.",
        "Any is fine; any density is acceptable.",
    ):
        sess = _answer_with_stubbed_merge(_DROPPED_MERGE, answer)
        assert sess.working_question == _DROPPED_MERGE, answer


_TWO_THRESHOLD_QUESTION = (
    "List planets with density greater than 3 g/cm³ and mass greater "
    "than 10 kg, excluding planets with missing density."
)
_TWO_THRESHOLD_DROPPED = "List planets."


def test_merge_guard_requires_permission_for_each_lost_threshold() -> None:
    """Regression (CodeRabbit #996): permission to retract one field's
    threshold covers only that field — "Any density is acceptable."
    does not stand the guard down when the merge also drops a confirmed
    mass cutoff, and the same holds naming mass alone. Naming both
    fields, or the threshold itself ("Any value is fine."), still
    accepts the merge."""
    assert _merge_dropped_confirmed_threshold(
        _TWO_THRESHOLD_QUESTION,
        _TWO_THRESHOLD_DROPPED,
        "Any density is acceptable.",
    )
    assert _merge_dropped_confirmed_threshold(
        _TWO_THRESHOLD_QUESTION,
        _TWO_THRESHOLD_DROPPED,
        "Any mass is acceptable.",
    )
    assert not _merge_dropped_confirmed_threshold(
        _TWO_THRESHOLD_QUESTION,
        _TWO_THRESHOLD_DROPPED,
        "Any density is acceptable; any mass is acceptable.",
    )
    assert not _merge_dropped_confirmed_threshold(
        _TWO_THRESHOLD_QUESTION,
        _TWO_THRESHOLD_DROPPED,
        "Any value is fine.",
    )


def test_merge_guard_accepts_two_bound_range_after_any_value_removal() -> None:
    """Regression (Opus review of the #996 fix): a two-bound range on
    one field is one permission, not two — the second bound's operator
    is preceded by the first bound's tail ("and 3", "and at most"),
    so the field walk-back must carry through connectives, the first
    bound's value, and its operator words to the shared field.
    Naming a different field still fires."""
    for previous, answer, other in (
        (
            "List planets with density greater than 3 and less than 5 g/cm³.",
            "Any density is acceptable.",
            "Any mass is acceptable.",
        ),
        (
            "List planets with density > 3 and < 5 g/cm³.",
            "Any density is acceptable.",
            "Any mass is acceptable.",
        ),
        (
            "List planets with density at least 3 and at most 5 g/cm³.",
            "Any density is acceptable.",
            "Any mass is acceptable.",
        ),
        (
            "List planets with density above 3 but below 5 g/cm³.",
            "Any density is acceptable.",
            "Any mass is acceptable.",
        ),
        # A unit after the first bound is part of its tail, not the
        # field: the carry must skip it on the way to the shared field.
        (
            "List planets with density greater than 3 g/cm³ and less than 5 g/cm³.",
            "Any density is acceptable.",
            "Any mass is acceptable.",
        ),
        (
            "List planets with mass over 10 kg and under 50 kg.",
            "Any mass is acceptable.",
            "Any density is acceptable.",
        ),
    ):
        assert not _merge_dropped_confirmed_threshold(
            previous, "List planets.", answer
        ), previous
        assert _merge_dropped_confirmed_threshold(previous, "List planets.", other), (
            previous
        )


def test_merge_guard_field_less_threshold_needs_threshold_noun() -> None:
    """Pinned boundary (Opus review of the #996 fix): a lost threshold
    whose operator opens the question has no field word before it, so
    no named field covers it — the guard fails safe and only a
    threshold noun ("Any value is fine.") releases it."""
    previous = "Greater than 3 g/cm³ is the density cutoff."
    assert _merge_dropped_confirmed_threshold(
        previous, "List the planets.", "Any density is acceptable."
    )
    assert not _merge_dropped_confirmed_threshold(
        previous, "List the planets.", "Any value is fine."
    )


def test_merge_guard_mixed_negation_after_affirmative_phrase() -> None:
    """Regression (Opus review of the #996 fix): an affirmative phrase
    for one field does not cover a second field whose phrase is
    negated — "Any density is acceptable, but I am not saying any mass
    is fine." leaves the mass cutoff unexplained, so the guard fires."""
    assert _merge_dropped_confirmed_threshold(
        _TWO_THRESHOLD_QUESTION,
        _TWO_THRESHOLD_DROPPED,
        "Any density is acceptable, but I am not saying any mass is fine.",
    )


def test_merge_guard_following_field_threshold_stays_guarded() -> None:
    """Regression (Opus review of the #996 fix): the range carry must
    not hand a threshold the previous bound's field when the threshold
    has a field of its own after its number — "more than 3 moons"
    constrains moons, not mass or density, however the earlier bound
    reads. A trailing threshold ("5 or more moons") is the same: its
    field follows the number, so naming the earlier field must still
    fire the guard."""
    for previous, answer in (
        (
            "List planets with mass over 10 and more than 3 moons.",
            "Any mass is acceptable.",
        ),
        (
            "List planets with density greater than 3 and 5 or more moons.",
            "Any density is acceptable.",
        ),
        (
            "List planets with density above 3 or 5+ moons.",
            "Any density is acceptable.",
        ),
        (
            "Density above 3. 5 or more moons.",
            "Any density is acceptable.",
        ),
        # A "between" range after another bound: its own field follows
        # the range's second number, so the earlier field must not
        # cover it.
        (
            "List planets with mass over 10 and between 3 and 5 moons.",
            "Any mass is acceptable.",
        ),
        # A second bound after a connective: its field follows its own
        # number, so the earlier field must not cover the first bound
        # either — even when the merge keeps the second bound.
        (
            "mass over 10 and more than 3 and fewer than 5 moons.",
            "Any mass is acceptable.",
        ),
        # A row count is a field, not a unit: naming the earlier field
        # must not release it.
        (
            "tables with size over 10 and more than 3 rows",
            "Any size is acceptable.",
        ),
        # A clause separator after the first bound's number does not
        # end the check either: the second bound after it still has
        # its own field, so the earlier field must not cover the
        # first bound.
        (
            "mass over 10 and more than 3 , but fewer than 5 moons.",
            "Any mass is acceptable.",
        ),
        (
            "mass over 10 and more than 3; but fewer than 5 moons.",
            "Any mass is acceptable.",
        ),
        (
            "mass over 10 and more than 3. Less than 5 moons.",
            "Any mass is acceptable.",
        ),
        # "no"/"not" before the second bound's operator: the second
        # bound still follows, so its field still belongs to it.
        (
            "mass over 10 and more than 3 but no more than 5 moons.",
            "Any mass is acceptable.",
        ),
        (
            "mass over 10 and more than 3 and not more than 5 moons.",
            "Any mass is acceptable.",
        ),
        # A "$" before the second bound's number, and a trailing
        # suffix ("5 or fewer"): both still follow the second bound
        # to its field.
        (
            "mass over $10 and more than $3 and less than $5 moons.",
            "Any mass is acceptable.",
        ),
        (
            "mass over 10 and more than 3 and 5 or fewer moons.",
            "Any mass is acceptable.",
        ),
    ):
        assert _merge_dropped_confirmed_threshold(previous, "List planets.", answer), (
            previous
        )
    # The second-bound row above, with the merge keeping the second
    # bound: only the first bound and the mass cutoff are lost, and the
    # first bound's field is still not mass.
    assert _merge_dropped_confirmed_threshold(
        "mass over 10 and more than 3 and fewer than 5 moons",
        "List planets with fewer than 5 moons.",
        "Any mass is acceptable.",
    )
    # Same, with a comma before the second bound (Opus review of the
    # #996 fix): the number regex swallows the comma, so the gap after
    # "3" is a plain space and the connective peek already followed
    # the second bound — pin that it stays guarded.
    assert _merge_dropped_confirmed_threshold(
        "mass over 10 and more than 3, but fewer than 5 moons",
        "List planets with fewer than 5 moons.",
        "Any mass is acceptable.",
    )
    # Same, with a space before the comma: the separator peek must
    # follow the second bound to its field.
    assert _merge_dropped_confirmed_threshold(
        "mass over 10 and more than 3 , but fewer than 5 moons",
        "List planets with fewer than 5 moons.",
        "Any mass is acceptable.",
    )
    # Same, for the "$" and "5 or fewer" second bounds.
    assert _merge_dropped_confirmed_threshold(
        "mass over $10 and more than $3 and less than $5 moons",
        "List planets with less than $5 moons.",
        "Any mass is acceptable.",
    )
    assert _merge_dropped_confirmed_threshold(
        "mass over 10 and more than 3 and 5 or fewer moons",
        "List planets with 5 or fewer moons.",
        "Any mass is acceptable.",
    )


def test_merge_guard_degree_field_is_a_known_limit() -> None:
    """Pinned boundary (Opus review of the #996 fix): "degree" is kept
    as a unit because temperature ranges ("above 3 degrees and below
    5") are far more common than a field literally named "degree" — so
    a degree range still fails safe on "Any degree is acceptable."
    rather than standing the guard down."""
    assert _merge_dropped_confirmed_threshold(
        "nodes with degree above 3 and below 5",
        "List nodes.",
        "Any degree is acceptable.",
    )


def test_merge_guard_accepts_range_before_sort_clause_after_comma() -> None:
    """Regression (CodeRabbit #996): a comma after a bound is a clause
    separator, not part of the number — "density > 3 and < 5, sorted
    by name" is a density range plus a sort clause, so "Any density
    is acceptable." releases it. Naming another field still fires,
    and a second bound after the comma still belongs to that bound
    ("more than 3, but fewer than 5 moons" stays guarded, as pinned
    in test_merge_guard_following_field_threshold_stays_guarded)."""
    previous = "List planets with density > 3 and < 5, sorted by name."
    assert not _merge_dropped_confirmed_threshold(
        previous, "List planets.", "Any density is acceptable."
    )
    assert _merge_dropped_confirmed_threshold(
        previous, "List planets.", "Any mass is acceptable."
    )
    assert not _merge_dropped_confirmed_threshold(
        "List planets with density greater than 3 and less than 5, ordered by name.",
        "List planets.",
        "Any density is acceptable.",
    )


def test_merge_guard_price_permission_does_not_release_weight_cutoff() -> None:
    """Regression (CodeRabbit #996): a permission covers only
    thresholds that measure the permitted field — "Any price is
    acceptable." does not release a "3 kg" bound the range carry had
    attributed to price. Same-unit ranges still stand down on their
    own field's permission, in either currency or mass."""
    previous = (
        "List products with price over $10 and more than 3 kg and less than 5 kg."
    )
    assert _merge_dropped_confirmed_threshold(
        previous,
        "List products with price over $10 and less than 5 kg.",
        "Any price is acceptable.",
    )
    assert not _merge_dropped_confirmed_threshold(
        "List products with mass over 10 kg and under 50 kg.",
        "List products.",
        "Any mass is acceptable.",
    )
    assert not _merge_dropped_confirmed_threshold(
        "List products with price over $10 and less than $5.",
        "List products.",
        "Any price is acceptable.",
    )


def test_merge_guard_accepts_range_with_attached_units() -> None:
    """Regression (CodeRabbit #996): a unit glued to the first bound's
    number ("10kg") is that number plus its unit, not a field word —
    "mass over 10kg and under 50kg" is a mass range, so "Any mass is
    acceptable." releases it. Naming another field still fires."""
    previous = "List planets with mass over 10kg and under 50kg."
    spans = _threshold_spans(previous)
    assert _fields_before_thresholds(previous, [s for _, _, s in spans]) == [
        "mass",
        "mass",
    ]
    assert not _merge_dropped_confirmed_threshold(
        previous, "List planets.", "Any mass is acceptable."
    )
    assert _merge_dropped_confirmed_threshold(
        previous, "List planets.", "Any density is acceptable."
    )


def test_merge_guard_tracks_lost_thresholds_by_field() -> None:
    """Regression (CodeRabbit #996): a lost threshold is tracked by
    field, not by (operator, value) pair — a merge that keeps only
    "mass > 3" still loses the density cutoff, so a radius permission
    does not cover it. Naming both lost fields, or the threshold
    itself, still accepts the merge; and dropping only one field's
    threshold with that field's permission still stands down."""
    previous = (
        "List planets with density greater than 3, mass greater than 3, "
        "and radius greater than 7."
    )
    merged = "List planets with mass greater than 3."
    assert _merge_dropped_confirmed_threshold(
        previous, merged, "Any radius is acceptable."
    )
    assert not _merge_dropped_confirmed_threshold(
        previous, merged, "Any density is acceptable; any radius is acceptable."
    )
    assert not _merge_dropped_confirmed_threshold(
        previous, merged, "Any value is fine."
    )
    assert not _merge_dropped_confirmed_threshold(
        previous,
        "List planets with density greater than 3 and radius greater than 7.",
        "Any mass is acceptable.",
    )
    # A field rename that keeps the pair's count is still a rewording,
    # not a loss — the guard's documented boundary, kept alongside
    # the field-keyed loss.
    assert not _merge_dropped_confirmed_threshold(
        "List the Super-Earth planets whose stored density is greater than 3 g/cm³.",
        "List the Super-Earth planets whose stored mass is greater than 3 g/cm³.",
        "I do not have a precise cutoff in mind.",
    )


def test_merge_guard_range_carry_currency_and_shared_units() -> None:
    """Regression (Opus review of the #996 fix, round 2): the
    unit-family check must not be bypassed by phrasing variants — a
    comma-joined first bound ("price > $10, more than 3 kg"), a
    currency symbol other than $ ("€10", "£10"), or a unit written
    once after the second bound ("more than 3 and less than 5 kg")
    still keeps a price permission from releasing a weight cutoff. A
    "$10m" first bound is ten million dollars, not ten metres. The
    same shapes on one field still stand down, and a comma after a
    between range or after a bound is a clause separator, so a sort
    clause ("ordered by name") or a counting clause ("counting
    moons") after it ends the check carried."""
    # Comma-joined first bound: the "$" must still be seen.
    for previous in (
        "List products with price > $10, more than 3 kg.",
        "List products with price over $10, more than 3 kg.",
    ):
        assert _merge_dropped_confirmed_threshold(
            previous, "List products with price over $10.", "Any price is acceptable."
        ), previous
    # Currency symbols other than $ are tracked too, in either
    # direction: a € first bound must not release a weight cutoff,
    # and a mass first bound must not release a € second bound.
    assert (">", 10.0) in _numeric_thresholds("price over €10")
    assert (">", 10.0) in _numeric_thresholds("price over £10")
    for symbol in ("€", "£"):
        assert _merge_dropped_confirmed_threshold(
            f"List products with price over {symbol}10 and more than 3 kg.",
            f"List products with price over {symbol}10 and less than 5 kg.",
            "Any price is acceptable.",
        ), symbol
        assert _merge_dropped_confirmed_threshold(
            f"List products with mass over 10 kg and less than {symbol}5.",
            "List products with mass over 10 kg.",
            "Any mass is acceptable.",
        ), symbol
    assert _merge_dropped_confirmed_threshold(
        "List products with mass over 10 kg and between €5 and €7.",
        "List products with mass over 10 kg.",
        "Any mass is acceptable.",
    )
    # A unit written once after the second bound is shared by both.
    assert _merge_dropped_confirmed_threshold(
        "List products with price over $10 and more than 3 and less than 5 kg.",
        "List products with price over $10 and less than 5 kg.",
        "Any price is acceptable.",
    )
    assert not _merge_dropped_confirmed_threshold(
        "List products with mass over 10 kg and more than 3 and less than 5 kg.",
        "List products with mass over 10 kg and less than 5 kg.",
        "Any mass is acceptable.",
    )
    # "$10m" is money, not metres.
    assert _merge_dropped_confirmed_threshold(
        "List products with price over $10m and less than 5 m.",
        "List products.",
        "Any price is acceptable.",
    )
    assert _merge_dropped_confirmed_threshold(
        "List cables with length over 10 m and under $5m.",
        "List cables.",
        "Any length is acceptable.",
    )
    assert _merge_dropped_confirmed_threshold(
        "List cables with length over 10 m and under $5 m.",
        "List cables.",
        "Any length is acceptable.",
    )
    # A currency symbol before the second bound's number is shared
    # the same way as a unit after it: "more than 3 and less than
    # $5" is a price range even when the first bound is mass.
    assert _merge_dropped_confirmed_threshold(
        "List products with mass over 10 kg and more than 3 and less than $5.",
        "List products with mass over 10 kg and less than $5.",
        "Any mass is acceptable.",
    )
    # The same, when the second bound starts with its number
    # ("$5 or more" as well as "less than $5").
    assert _merge_dropped_confirmed_threshold(
        "List products with mass over 10 kg and more than 3 and $5 or more.",
        "List products with mass over 10 kg and $5 or more.",
        "Any mass is acceptable.",
    )
    # But a "$" first bound with a "$" second bound still carries.
    assert not _merge_dropped_confirmed_threshold(
        "List products with price over $10 and more than 3 and less than $5.",
        "List products with price over $10 and less than $5.",
        "Any price is acceptable.",
    )
    # "under $5 kg" is currency only, so it still carries for price.
    assert not _merge_dropped_confirmed_threshold(
        "List products with price over $10 and under $5 kg.",
        "List products.",
        "Any price is acceptable.",
    )
    # Whitespace between the symbol and the number still counts.
    assert not _merge_dropped_confirmed_threshold(
        "List products with price over $\t10 and less than $5.",
        "List products.",
        "Any price is acceptable.",
    )
    # A currency symbol is only read when one actually precedes the
    # number: an empty or whitespace-only prefix is not currency.
    assert not _currency_before("10", 0)
    assert not _currency_before("  10", 2)
    # A comma after a between range, or after a bound, is a clause
    # separator: a sort or counting clause after it ends the check
    # carried, so the field's permission releases the range.
    for previous, answer in (
        (
            "List planets with density over 2 and between 3 and 5, sorted by name.",
            "Any density is acceptable.",
        ),
        (
            "List planets with density greater than 3 and less than 5, ordered by name.",
            "Any density is acceptable.",
        ),
        (
            "List planets with mass over 10 and more than 3, counting moons.",
            "Any mass is acceptable.",
        ),
    ):
        assert not _merge_dropped_confirmed_threshold(
            previous, "List planets.", answer
        ), previous
    # A unit between the first bound's number and a comma-joined
    # second bound ("10 kg, under", "10kg, under") still carries.
    for previous in (
        "List planets with mass over 10kg, under 50kg.",
        "List planets with mass over 10 kg, under 50 kg.",
    ):
        assert not _merge_dropped_confirmed_threshold(
            previous, "List planets.", "Any mass is acceptable."
        ), previous


def test_accepts_any_value_needs_a_lost_threshold() -> None:
    """With nothing lost there is nothing to permit: a named field
    does not stand the guard down on an empty lost set."""
    assert not _accepts_any_value("Any density is acceptable.", set())


def test_merge_guard_accepts_between_reworded_as_at_least_at_most() -> None:
    """A merge that rewords "between 3 and 5" as "at least 3 and at most
    5" keeps both bounds, so the guard does not report a lost threshold."""
    previous = "List the Super-Earth planets with density between 3 and 5 g/cm³."
    merged = "List the Super-Earth planets with density at least 3 and at most 5 g/cm³."
    assert not _merge_dropped_confirmed_threshold(
        previous,
        merged,
        "I do not have a precise cutoff in mind.",
    )


def test_merge_guard_keeps_previous_question_when_between_bound_moves() -> None:
    """Normalising "between" bounds to >= / <= must not hide a real
    change: moving the lower bound from 3 to 4 still counts as a loss."""
    previous = "List the Super-Earth planets with density between 3 and 5 g/cm³."
    merged = "List the Super-Earth planets with density between 4 and 5 g/cm³."
    assert _merge_dropped_confirmed_threshold(
        previous,
        merged,
        "I do not have a precise cutoff in mind.",
    )


def test_numeric_thresholds_pairs_operator_with_value() -> None:
    """Extraction pins: the operator travels with the value, negative
    thresholds are seen, and "between N and M" yields its bounds as
    >= / <=, so rewording a range as "at least N and at most M" extracts
    the same pairs."""
    assert (">", -3.0) in _numeric_thresholds("density greater than -3 g/cm³")
    assert (">", 3.0) in _numeric_thresholds("density exceeding 3 g/cm³")
    assert (">", 3.0) in _numeric_thresholds("density denser than 3 g/cm³")
    assert (">=", 3.0) in _numeric_thresholds("a density of 3 or greater")
    assert (">=", 3.0) in _numeric_thresholds("a density of 3 or more")
    between = _numeric_thresholds("density between 3 and 5 g/cm³")
    assert (">=", 3.0) in between
    assert ("<=", 5.0) in between
    assert _numeric_thresholds(
        "density at least 3 and at most 5 g/cm³"
    ) == _numeric_thresholds("density between 3 and 5 g/cm³")


def test_fields_before_thresholds_walk_back() -> None:
    """Pins _fields_before_thresholds, the single-tokenization walk-back
    behind the any-value check: both bounds of a range share the field,
    a token glued to its number contributes only the part before the
    offset, an operator at the start of the question has no field, and
    "between" yields the same field for both bounds."""
    question = "List planets with density greater than 3 and less than 5 g/cm³."
    spans = _threshold_spans(question)
    assert _fields_before_thresholds(question, [s for _, _, s in spans]) == [
        "density",
        "density",
    ]
    question = "abc123 or more"
    spans = _threshold_spans(question)
    assert _fields_before_thresholds(question, [s for _, _, s in spans]) == ["abc"]
    question = "> 3 is the cutoff"
    spans = _threshold_spans(question)
    assert _fields_before_thresholds(question, [s for _, _, s in spans]) == [None]
    question = "density between 3 and 5 g/cm³"
    spans = _threshold_spans(question)
    assert _fields_before_thresholds(question, [s for _, _, s in spans]) == [
        "density",
        "density",
    ]
    # A "between" range after another bound: the first bound keeps
    # its field, but the range's own field follows its second number,
    # so both between bounds are unknown.
    question = "mass over 10 and between 3 and 5 moons"
    spans = _threshold_spans(question)
    assert _fields_before_thresholds(question, [s for _, _, s in spans]) == [
        "mass",
        None,
        None,
    ]


def test_threshold_spans_long_digit_run_stays_fast() -> None:
    """Regression (CodeRabbit #996): the trailing-threshold matcher
    re-scanned a digit run from every digit inside it, so a long run
    of digits with no threshold suffix was quadratic — tens of seconds
    at 20k digits. The number match now cannot start inside a digit
    run, so the scan stays linear and finds no threshold."""
    start = time.perf_counter()
    assert _threshold_spans("density " + "1" * 20000 + " g/cm³") == []
    assert time.perf_counter() - start < 2.0
    start = time.perf_counter()
    assert _threshold_spans("density " + "1," * 8000 + "1 g/cm³") == []
    assert time.perf_counter() - start < 2.0
    # Positive controls: the lookbehind must not stop real trailing
    # thresholds from being found — grouped and negative numbers, and a
    # number directly after a comma that follows a word.
    assert _numeric_thresholds("mass of 1,000 or more") == {(">=", 1000.0)}
    assert _numeric_thresholds("density -3 or more") == {(">=", -3.0)}
    assert (">=", 5.0) in _numeric_thresholds("mass >10 kg,5 or more moons")


# ── Predicate preservation, piece by piece ───────────────────────────────
#
# The deterministic guard compares (field, operator, value) triples, so
# it can check the operator and the value individually (the operator
# flip is pinned by test_merge_guard_keeps_previous_question_when_operator_flips
# above; the value change is pinned below) — and, since the #996 fix,
# the field too, when a threshold disappears while the same pair
# survives on another field (pinned by
# test_merge_guard_tracks_lost_thresholds_by_field below). It cannot
# check the units or the null policy individually, and a field rename
# that keeps the pair's count is read as a rewording, not a loss:
# renaming the field (density -> mass), restating the units (g/cm³ ->
# kg/m³), or dropping only the missing-density exclusion all leave the
# (operator, value) pair untouched, so the guard accepts those merges
# — pinned below as the guard's documented boundary. Those pieces are
# defended by the merge prompt's carry-over rules, and the null policy
# is covered end to end by the paired SQL test further down: when a
# merge drops the whole predicate (the #984 failure shape), the guard
# rejects it and the exclusion rides along with the kept question into
# both SQL paths.


def test_merge_guard_keeps_previous_question_when_value_changes() -> None:
    """A merge that swaps the confirmed value (>3 -> >5) after a vague
    reply loses the (operator, value) pair and is rejected."""
    merged = (
        "List the Super-Earth planets whose stored density is greater than "
        "5 g/cm³, excluding planets with missing density."
    )
    sess = _answer_with_stubbed_merge(
        merged,
        "I do not use that name, and I do not have a precise cutoff in mind.",
    )
    assert sess.working_question == _DENSITY_QUESTION


def test_merge_guard_boundary_field_units_and_null_policy_only_changes() -> None:
    """Known boundary, pinned: a merge that changes only the field, only
    the units, or only the null policy keeps the (operator, value) pair,
    so the deterministic guard accepts it. See the section comment."""
    vague = "I do not use that name, and I do not have a precise cutoff in mind."
    for merged in (
        # Field renamed, threshold untouched.
        "List the Super-Earth planets whose stored mass is greater than "
        "3 g/cm³, excluding planets with missing density.",
        # Units restated, threshold untouched.
        "List the Super-Earth planets whose stored density is greater than "
        "3 kg/m³, excluding planets with missing density.",
        # Null policy dropped, threshold untouched.
        "List the Super-Earth planets whose stored density is greater than 3 g/cm³.",
    ):
        sess = _answer_with_stubbed_merge(merged, vague)
        assert sess.working_question == merged, merged


# ── Held-out paired SQL test for the #984 density scenario ───────────────
#
# The merge guard alone only proves the working question kept the
# predicate. This test drives the real coordinator the rest of the way:
# the vague follow-up and the predicate-dropping merge happen through
# apply_user_answer, then BOTH SQL-generation paths that consume the
# merged question — the initial submit (step INITIAL) and the
# debug/retry submit (step DEBUG) — run the real _run_sql_generation
# with the text-to-SQL agent stubbed by a faithful generator: it emits
# a density filter exactly when the question/evidence it is handed
# still carries the confirmed predicate, and the missing-density
# exclusion exactly when the text still states it. The assertions are
# on the resulting WHERE scope (the set of conditions), not on one
# exact SQL string, and each captured payload's evidence is checked
# directly, so the pair cannot pass by the stub inventing filters the
# coordinator never passed on.


def _faithful_density_agent(captured: list) -> object:
    def _agent(payload):
        captured.append(payload)
        text = payload["question"] + "\n" + payload["evidence"]
        sql = "SELECT name FROM planets WHERE category = 'Super-Earth'"
        # The filter keys on the natural-language predicate only, not
        # on SQL syntax: on the debug path the evidence echoes the
        # first attempt's SQL ("density > 3") under "Previous Attempt",
        # and matching that would let the initial step's output feed
        # the debug step's assertion.
        if re.search(
            r"density\s+(?:is\s+)?(?:greater than|exceeding|above)\s+3\b",
            text,
        ):
            sql += " AND density > 3"
        if "missing density" in text and "exclud" in text:
            sql += " AND density IS NOT NULL"
        return {"sql_code": sql, "path_state": {}}

    return _agent


def _where_conditions(sql: str) -> set:
    return {part.strip() for part in sql.split(" WHERE ", 1)[1].split(" AND ")}


def _density_session_after_vague_reply(answer: str) -> InteractiveSessionState:
    """A session whose user confirmed the density predicate, then gave
    *answer* to a follow-up while the stubbed merge model dropped the
    whole predicate (the #984 failure shape)."""
    sess = _make_session(
        original_question="List the Super-Earth planets.",
        working_question=_DENSITY_QUESTION,
    )
    sess._pending_question = "Should the density cutoff stay as part of the definition?"
    mock_llm = MagicMock()
    mock_llm.invoke.return_value.content = _DROPPED_MERGE
    with (
        patch(
            "auto_ontology.retrieval.interactive.coordinator._get_llm",
            return_value=mock_llm,
        ),
        patch(
            "auto_ontology.retrieval.interactive.coordinator._get_fast_llm",
            return_value=mock_llm,
        ),
    ):
        apply_user_answer(sess, answer)
    # Grounding for this exact question is already done, so SQL
    # generation does not need the KB or another LLM call.
    sess._grounded_knowledge_for = sess.working_question
    return sess


def _run_both_sql_paths(sess: InteractiveSessionState) -> tuple:
    captured: list = []
    with (
        patch(
            "auto_ontology.retrieval.text_to_sql.main.get_agent_response_with_state",
            side_effect=_faithful_density_agent(captured),
        ),
        patch(
            "auto_ontology.retrieval.interactive.coordinator.should_clarify",
            return_value=(False, None),
        ),
        # step() evaluates _get_llm() as should_clarify's argument even
        # when should_clarify itself is stubbed.
        patch(
            "auto_ontology.retrieval.interactive.coordinator._get_llm",
            return_value=MagicMock(),
        ),
    ):
        initial = step(sess, turn_type=TurnType.INITIAL)
        debug = step(
            sess,
            turn_type=TurnType.DEBUG,
            debug_error='column "name" does not exist',
        )
    return initial, debug, captured


def test_confirmed_density_predicate_survives_into_both_sql_paths() -> None:
    """#984 held-out scenario: after the vague follow-up, the initial
    SQL and the debug/retry SQL both still filter density > 3 AND
    exclude missing density — the confirmed predicate survived the
    merge into both generation paths."""
    sess = _density_session_after_vague_reply(
        "I do not use that name, and I do not have a precise cutoff in mind."
    )
    assert sess.working_question == _DENSITY_QUESTION

    initial, debug, captured = _run_both_sql_paths(sess)

    expected = {"category = 'Super-Earth'", "density > 3", "density IS NOT NULL"}
    for action in (initial, debug):
        assert isinstance(action, SubmitSQLAction)
        assert _where_conditions(action.sql) == expected
    # Both payloads carried the predicate in the expanded question the
    # coordinator put into evidence; the debug payload also carried the
    # rejected first attempt, which is what makes it the debug path.
    assert len(captured) == 2
    for payload in captured:
        assert "greater than 3" in payload["evidence"]
        assert "excluding planets with missing density" in payload["evidence"]
    assert "Previous Attempt" in captured[1]["evidence"]


def test_sql_paths_drop_predicate_after_explicit_retraction() -> None:
    """Control: when the user explicitly retracts the cutoff, the merge
    stands and the generated SQL really does lose both conditions on
    both paths — so the paired test above can tell the difference."""
    sess = _density_session_after_vague_reply(
        "Drop the density cutoff entirely, and include planets with "
        "missing density too."
    )
    assert sess.working_question == _DROPPED_MERGE

    initial, debug, captured = _run_both_sql_paths(sess)

    for action in (initial, debug):
        assert isinstance(action, SubmitSQLAction)
        assert _where_conditions(action.sql) == {"category = 'Super-Earth'"}
    assert len(captured) == 2
    for payload in captured:
        assert "greater than 3" not in payload["evidence"]


def test_format_user_clarifications_concatenates_usable_answers():
    sess = _make_session()
    sess.clarify_history = [
        {"q": "Which year?", "a": "2023"},
        {"q": "Which status?", "a": "Use completed, ignoring case."},
    ]

    evidence = _format_user_clarifications(sess)

    assert "## User Clarifications (verbatim — authoritative)" in evidence
    assert "Clarification 1:\nQuestion: Which year?\nAnswer: 2023" in evidence
    assert (
        "Clarification 2:\n"
        "Question: Which status?\n"
        "Answer: Use completed, ignoring case."
    ) in evidence


def test_format_user_clarifications_excludes_unusable_answers():
    sess = _make_session()
    sess.clarify_history = [
        {"q": "Which formula?", "a": "Sorry, this question is out of scope."},
        {"q": "Which year?", "a": "2024"},
        {"q": "Which region?", "a": ""},
    ]

    evidence = _format_user_clarifications(sess)

    assert "out of scope" not in evidence
    assert "Which region?" not in evidence
    assert "Question: Which year?\nAnswer: 2024" in evidence


def test_sql_generation_includes_raw_clarifications_in_evidence():
    sess = _make_session(
        original_question="original question",
        working_question="expanded merged question",
        data_retriever=MagicMock(),
        semantic_retriever=MagicMock(),
        connectors=[],
    )
    sess._grounded_knowledge_for = sess.working_question
    sess.clarify_history = [
        {"q": "Which formula?", "a": "Divide cost by revenue."},
        {"q": "Anything else?", "a": "Sorry, this question is out of scope."},
    ]

    with (
        patch(
            "auto_ontology.retrieval.interactive.coordinator.generate_evidence",
            return_value="generated evidence",
        ),
        patch(
            "auto_ontology.retrieval.text_to_sql.main.get_agent_response_with_state",
            return_value={"sql_code": "SELECT 1"},
        ) as mock_generate,
    ):
        sql = _run_sql_generation(sess)

    payload = mock_generate.call_args.args[0]
    assert sql == "SELECT 1"
    assert payload["question"] == "original question"
    assert "## Expanded Question" in payload["evidence"]
    assert (
        "Question: Which formula?\nAnswer: Divide cost by revenue."
        in payload["evidence"]
    )
    assert "out of scope" not in payload["evidence"]
    assert "generated evidence" in payload["evidence"]
    assert payload["shorten_answer"] is False


def test_sql_generation_passes_shorten_answer_through():
    sess = _make_session(connectors=[], shorten_answer=True)

    with (
        patch(
            "auto_ontology.retrieval.interactive.coordinator.generate_evidence",
            return_value="",
        ),
        patch(
            "auto_ontology.retrieval.interactive.coordinator.ground_external_knowledge",
            return_value="",
        ),
        patch(
            "auto_ontology.retrieval.text_to_sql.main.get_agent_response_with_state",
            return_value={"sql_code": "SELECT 1"},
        ) as mock_generate,
    ):
        _run_sql_generation(sess)

    assert mock_generate.call_args.args[0]["shorten_answer"] is True


# ── numeric type retry on a wrong-answer debug turn ─────────────────────────


class _Connector:
    dialect = "postgres"
    database_name = "alien"

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.executed: list[str] = []

    def execute(self, sql: str, **_):
        self.executed.append(sql)
        if self.fail:
            raise RuntimeError("boom")
        import pandas as pd

        return pd.DataFrame({"v": [1.5]})


def _debug_session(
    connector,
    *,
    first_kind="decimal",
    kinds=("float",),
    first_values_digest="same-values",
    retry_values_digest="same-values",
):
    sess = _make_session(connectors=[connector], numeric_type_alignment=True)
    sess.first_submit_numeric_kind = first_kind
    sess.first_submit_values_digest = first_values_digest
    sess.path_state["result_values_digest"] = retry_values_digest
    sess.path_state["relevant_tables"] = []
    sql = "SELECT AVG(x) AS v FROM aliens"
    sess.path_state["result_numeric_kinds"] = list(kinds)
    sess.path_state["result_numeric_kinds_sql"] = sql
    return sess, sql


def _step_debug(sess, sql, **kwargs):
    with (
        patch(
            "auto_ontology.retrieval.interactive.coordinator._run_sql_generation",
            return_value=sql,
        ),
        patch(
            "auto_ontology.retrieval.interactive.coordinator.resolve_connector_from_tables",
            side_effect=lambda tables, connectors: connectors[0],
        ),
    ):
        return step(sess, turn_type=TurnType.DEBUG, **kwargs)


def test_wrong_answer_debug_resubmits_the_opposite_numeric_type():
    connector = _Connector()
    sess, sql = _debug_session(connector, first_kind="float", kinds=("float",))

    action = _step_debug(sess, sql)

    assert action.sql == "SELECT CAST(AVG(x) AS DECIMAL) AS v FROM aliens"
    assert connector.executed == [action.sql]  # verified before it is submitted
    assert sess.last_submitted_sql == action.sql


def test_decimal_first_submit_retries_as_double_precision():
    connector = _Connector()
    sess, sql = _debug_session(connector, first_kind="decimal", kinds=("decimal",))

    action = _step_debug(sess, sql)

    assert action.sql == "SELECT CAST(AVG(x) AS DOUBLE PRECISION) AS v FROM aliens"


def test_debug_that_changed_the_answer_keeps_its_own_types():
    connector = _Connector()
    sess, sql = _debug_session(
        connector,
        first_kind="float",
        first_values_digest="old-values",
        retry_values_digest="new-values",
    )

    action = _step_debug(sess, sql)

    assert action.sql == sql
    assert connector.executed == []


def test_no_flip_without_a_first_submit_values_digest():
    connector = _Connector()
    sess, sql = _debug_session(connector, first_kind="float", first_values_digest=None)

    assert _step_debug(sess, sql).sql == sql
    assert connector.executed == []


def test_execution_error_debug_never_flips_types():
    connector = _Connector()
    sess, sql = _debug_session(connector, first_kind="float")

    action = _step_debug(sess, sql, debug_error='column "x" does not exist')

    assert action.sql == sql
    assert connector.executed == []


def test_flip_that_does_not_run_falls_back_to_the_generated_sql():
    connector = _Connector(fail=True)
    sess, sql = _debug_session(connector, first_kind="float")

    assert _step_debug(sess, sql).sql == sql


def test_stale_kinds_for_other_sql_are_not_used():
    connector = _Connector()
    sess, _ = _debug_session(connector, first_kind="float")

    action = _step_debug(sess, "SELECT SUM(y) AS v FROM aliens")

    assert action.sql == "SELECT SUM(y) AS v FROM aliens"
    assert connector.executed == []


def test_no_flip_when_the_first_submit_had_no_fractional_numbers():
    connector = _Connector()
    sess, sql = _debug_session(connector, first_kind=None)

    assert _step_debug(sess, sql).sql == sql


def test_debug_without_a_recorded_type_retries_decimal_as_double():
    connector = _Connector()
    sess, sql = _debug_session(
        connector,
        first_kind=None,
        kinds=("decimal",),
        first_values_digest=None,
    )

    action = _step_debug(sess, sql)

    assert action.sql == "SELECT CAST(AVG(x) AS DOUBLE PRECISION) AS v FROM aliens"
    assert connector.executed == [action.sql]


def test_integer_first_submit_keeps_a_new_decimal_debug_answer():
    connector = _Connector()
    sess, sql = _debug_session(
        connector,
        first_kind=None,
        kinds=("decimal",),
        first_values_digest="integer-rows",
    )

    action = _step_debug(sess, sql)

    assert action.sql == sql
    assert connector.executed == []


def test_untyped_decimal_retry_falls_back_when_it_does_not_run():
    connector = _Connector(fail=True)
    sess, sql = _debug_session(
        connector,
        first_kind=None,
        kinds=("decimal",),
        first_values_digest=None,
    )

    assert _step_debug(sess, sql).sql == sql


def test_phase1_debug_sorts_by_the_leading_aggregate():
    connector = _Connector()
    sess = _make_session(connectors=[connector], numeric_type_alignment=True)
    sess.path_state["relevant_tables"] = []
    sql = (
        "SELECT c.series_id, COUNT(DISTINCT c.content_key) AS show_count, "
        "COUNT(DISTINCT r.tiertype) AS distribution_setup_count "
        "FROM core c GROUP BY c.series_id "
        "ORDER BY COUNT(DISTINCT r.tiertype) DESC, c.series_id"
    )

    action = _step_debug(sess, sql)

    order_by = action.sql.upper().split("ORDER BY", 1)[1]
    assert order_by.strip().startswith("SHOW_COUNT DESC")
    assert "SERIES_ID" not in order_by
    assert connector.executed  # the rewritten order was executed before submit


def test_phase2_debug_keeps_a_later_aggregate_order():
    connector = _Connector()
    sess = _make_session(connectors=[connector], numeric_type_alignment=True)
    sess.phase = InteractivePhase.ROUND2_CLARIFY
    sess.path_state["relevant_tables"] = []
    sql = (
        "SELECT c.series_id, COUNT(DISTINCT c.content_key) AS show_count, "
        "COUNT(DISTINCT r.tiertype) AS distribution_setup_count "
        "FROM core c GROUP BY c.series_id "
        "ORDER BY COUNT(DISTINCT r.tiertype) DESC, c.series_id"
    )

    action = _step_debug(sess, sql)

    assert action.sql == sql
    assert connector.executed == []


def test_alignment_is_off_unless_the_session_asks_for_it():
    connector = _Connector()
    sess, sql = _debug_session(connector, first_kind="float")
    sess.numeric_type_alignment = False

    assert _step_debug(sess, sql).sql == sql
    assert connector.executed == []


def _new_session(**kwargs):
    return create_session(
        session_id="s1",
        task_id="t1",
        db_name="alien",
        db_schema="",
        external_kb="[]",
        question="q",
        data_retriever=None,
        semantic_retriever=None,
        connectors=[],
        **kwargs,
    )


def test_create_session_leaves_alignment_off_by_default():
    assert _new_session().numeric_type_alignment is False


def test_create_session_can_opt_in_to_alignment():
    assert _new_session(numeric_type_alignment=True).numeric_type_alignment is True


def test_create_session_leaves_shorten_answer_off_by_default():
    assert _new_session().shorten_answer is False


def test_create_session_can_opt_in_to_shorten_answer():
    assert _new_session(shorten_answer=True).shorten_answer is True


def test_first_submit_records_which_numeric_type_it_returned():
    sess = _make_session(numeric_type_alignment=True)
    sql = "SELECT AVG(x) FROM aliens"
    sess.path_state["result_numeric_kinds"] = ["float", None]
    sess.path_state["result_numeric_kinds_sql"] = sql
    sess.path_state["result_values_digest"] = "digest"

    with patch(
        "auto_ontology.retrieval.interactive.coordinator._run_sql_generation",
        return_value=sql,
    ):
        step(sess, turn_type=TurnType.FOLLOW_UP, follow_up_question="and now?")

    assert sess.first_submit_numeric_kind == "float"
    assert sess.first_submit_values_digest == "digest"


def test_first_submit_aligns_mixed_decimal_and_float_columns():
    from decimal import Decimal
    import pandas as pd

    class _MixedConnector:
        dialect = "postgres"
        database_name = "alien"

        def __init__(self) -> None:
            self.executed: list[str] = []

        def execute(self, sql: str, **_):
            self.executed.append(sql)
            return pd.DataFrame({"a": [Decimal("1.50")], "b": [Decimal("2.50")]})

    connector = _MixedConnector()
    sess = _make_session(connectors=[connector], numeric_type_alignment=True)
    sql = "SELECT a, b FROM aliens"
    sess.path_state["result_numeric_kinds"] = ["decimal", "float"]
    sess.path_state["result_numeric_kinds_sql"] = sql
    sess.path_state["result_values_digest"] = "digest"
    sess.path_state["relevant_tables"] = []

    with (
        patch(
            "auto_ontology.retrieval.interactive.coordinator._run_sql_generation",
            return_value=sql,
        ),
        patch(
            "auto_ontology.retrieval.interactive.coordinator.resolve_connector_from_tables",
            side_effect=lambda tables, connectors: connectors[0],
        ),
    ):
        action = step(sess, turn_type=TurnType.FOLLOW_UP, follow_up_question="and now?")

    assert action.sql == "SELECT a, CAST(b AS DECIMAL) FROM aliens"
    assert sess.first_submit_numeric_kind == "decimal"
    assert sess.path_state["result_numeric_kinds"] == ["decimal", "decimal"]


def test_first_submit_kind_follows_the_stabilized_integer_sum():
    from decimal import Decimal

    import pandas as pd

    class _SumConnector:
        dialect = "postgres"
        database_name = "alien"

        def execute(self, sql: str, **_):
            if "INT" in sql.upper():
                return pd.DataFrame({"total": [12]})
            return pd.DataFrame({"total": [Decimal("12.00")]})

    sess = _make_session(connectors=[_SumConnector()], numeric_type_alignment=True)
    sql = "SELECT SUM(CAST(amount AS NUMERIC)) AS total FROM sales"
    sess.path_state["result_numeric_kinds"] = ["decimal"]
    sess.path_state["result_numeric_kinds_sql"] = sql
    sess.path_state["result_values_digest"] = "pre-stabilize"
    sess.path_state["relevant_tables"] = []

    with (
        patch(
            "auto_ontology.retrieval.interactive.coordinator._run_sql_generation",
            return_value=sql,
        ),
        patch(
            "auto_ontology.retrieval.interactive.coordinator.resolve_connector_from_tables",
            side_effect=lambda tables, connectors: connectors[0],
        ),
    ):
        action = step(sess, turn_type=TurnType.FOLLOW_UP, follow_up_question="and now?")

    assert "INT" in action.sql.upper()
    assert sess.first_submit_numeric_kind is None
    assert sess.first_submit_values_digest == "pre-stabilize"


def test_fractional_sum_keeps_the_decimal_cast():
    from decimal import Decimal

    import pandas as pd

    class _SumConnector:
        dialect = "postgres"
        database_name = "alien"

        def execute(self, sql: str, **_):
            if "INT" in sql.upper():
                return pd.DataFrame({"total": [4]})
            return pd.DataFrame({"total": [Decimal("3.20")]})

    sess = _make_session(connectors=[_SumConnector()], numeric_type_alignment=True)
    sql = "SELECT SUM(CAST(amount AS DECIMAL(10, 2))) AS total FROM sales"
    sess.path_state["result_numeric_kinds"] = ["decimal"]
    sess.path_state["result_numeric_kinds_sql"] = sql
    sess.path_state["result_values_digest"] = "pre-stabilize"
    sess.path_state["relevant_tables"] = []

    with (
        patch(
            "auto_ontology.retrieval.interactive.coordinator._run_sql_generation",
            return_value=sql,
        ),
        patch(
            "auto_ontology.retrieval.interactive.coordinator.resolve_connector_from_tables",
            side_effect=lambda tables, connectors: connectors[0],
        ),
    ):
        action = step(sess, turn_type=TurnType.FOLLOW_UP, follow_up_question="and now?")

    assert action.sql == sql
    assert sess.first_submit_numeric_kind == "decimal"
    assert sess.first_submit_values_digest == "pre-stabilize"


def test_integer_sum_that_does_not_run_keeps_the_decimal_cast():
    from decimal import Decimal

    import pandas as pd

    class _SumConnector:
        dialect = "postgres"
        database_name = "alien"

        def execute(self, sql: str, **_):
            if "INT" in sql.upper():
                raise RuntimeError("invalid input syntax for type integer")
            return pd.DataFrame({"total": [Decimal("2.5")]})

    sess = _make_session(connectors=[_SumConnector()], numeric_type_alignment=True)
    sql = "SELECT SUM(CAST(episodes AS NUMERIC)) AS total FROM shows"
    sess.path_state["result_numeric_kinds"] = ["decimal"]
    sess.path_state["result_numeric_kinds_sql"] = sql
    sess.path_state["result_values_digest"] = "pre-stabilize"
    sess.path_state["relevant_tables"] = []

    with (
        patch(
            "auto_ontology.retrieval.interactive.coordinator._run_sql_generation",
            return_value=sql,
        ),
        patch(
            "auto_ontology.retrieval.interactive.coordinator.resolve_connector_from_tables",
            side_effect=lambda tables, connectors: connectors[0],
        ),
    ):
        action = step(sess, turn_type=TurnType.FOLLOW_UP, follow_up_question="and now?")

    assert action.sql == sql
    assert sess.first_submit_numeric_kind == "decimal"


def test_first_submit_kind_follows_a_stabilized_numeric_average():
    from decimal import Decimal

    import pandas as pd

    class _PeriodConnector:
        dialect = "postgres"
        database_name = "alien"

        def execute(self, sql: str, **_):
            return pd.DataFrame(
                {
                    "audit_month": ["2024-01"],
                    "avg_afs": [Decimal("1.50")],
                    "severity_rank": [1],
                }
            )

    sess = _make_session(connectors=[_PeriodConnector()], numeric_type_alignment=True)
    sql = (
        "SELECT audit_month, CAST(avg_afs AS DOUBLE PRECISION), severity_rank "
        "FROM ranked ORDER BY severity_rank, audit_month"
    )
    sess.path_state["result_numeric_kinds"] = ["float"]
    sess.path_state["result_numeric_kinds_sql"] = sql
    sess.path_state["result_values_digest"] = "pre-stabilize"
    sess.path_state["relevant_tables"] = []

    with (
        patch(
            "auto_ontology.retrieval.interactive.coordinator._run_sql_generation",
            return_value=sql,
        ),
        patch(
            "auto_ontology.retrieval.interactive.coordinator.resolve_connector_from_tables",
            side_effect=lambda tables, connectors: connectors[0],
        ),
    ):
        action = step(sess, turn_type=TurnType.FOLLOW_UP, follow_up_question="and now?")

    assert "DOUBLE PRECISION" not in action.sql.upper()
    assert sess.first_submit_numeric_kind == "decimal"
    assert sess.first_submit_values_digest == "pre-stabilize"
