# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import patch

from auto_ontology.retrieval.interactive.clarify import _kb_covers_term, should_clarify
from auto_ontology.retrieval.interactive.state import InteractiveSessionState

DRIVER_AGE_KB = (
    "- Driver Age\n"
    "  Description: A driver's age in whole years.\n"
    "  Definition: floor((current date - birth date) / 365.25)"
)


def _make_session(**kwargs):
    defaults = dict(
        session_id="s1",
        task_id="t1",
        db_name="sports_events",
        db_schema="TABLE drivers (drv_main, driver_identity)",
        external_kb="[]",
        original_question="Average age of all winners at the time they won.",
        working_question="Average age of all winners at the time they won.",
    )
    defaults.update(kwargs)
    sess = InteractiveSessionState(**defaults)
    # Skip entity extraction and the turn-0 completeness scan.
    sess._cached_unresolvable_for = sess.working_question
    sess._cached_unresolvable = []
    sess.clarify_history = [{"q": "Which races count?", "a": "Sprint races."}]
    return sess


def test_term_matched_to_a_kb_entry_is_covered():
    sess = _make_session()
    sess._ever_kb_covered_norms.add("driver age")

    assert _kb_covers_term(sess, "driver age")


def test_term_naming_a_kb_entry_is_covered():
    sess = _make_session(cumulative_grounded_knowledge=DRIVER_AGE_KB)

    assert _kb_covers_term(sess, "Driver Age at time of win / whole-number output")


def test_kb_entry_name_must_match_whole_words():
    sess = _make_session(
        cumulative_grounded_knowledge="- Age\n  Definition: years since birth"
    )

    assert not _kb_covers_term(sess, "average winner count")


def _clarify_with_proceed(sess):
    with (
        patch(
            "auto_ontology.retrieval.interactive.clarify.safe_invoke_text",
            return_value="PROCEED",
        ),
        patch(
            "auto_ontology.retrieval.interactive.clarify._generate_forced_question",
            return_value="How should the age be rounded?",
        ) as forced,
    ):
        return should_clarify(sess, llm=object()), forced


def test_kb_covered_incomplete_term_is_not_force_asked():
    sess = _make_session(cumulative_grounded_knowledge=DRIVER_AGE_KB)
    sess.incomplete_formula_terms = [
        ("Driver Age at time of win", "rounding is not stated")
    ]

    (should_ask, question), forced = _clarify_with_proceed(sess)

    assert (should_ask, question) == (False, None)
    forced.assert_not_called()


def test_uncovered_incomplete_term_is_still_force_asked():
    sess = _make_session(cumulative_grounded_knowledge=DRIVER_AGE_KB)
    sess.incomplete_formula_terms = [("whole-number output", "rounding is not stated")]

    (should_ask, question), forced = _clarify_with_proceed(sess)

    assert (should_ask, question) == (True, "How should the age be rounded?")
    forced.assert_called_once()
