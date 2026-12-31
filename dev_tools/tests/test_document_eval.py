# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The checks a before/after run of the document questions is scored by."""

from __future__ import annotations

import json
import re

import pytest

from dev_tools import document_eval


@pytest.mark.parametrize(
    ("text", "value", "stated"),
    [
        ("There are 1,000 films.", 1000, True),
        ("The total is $2,502.01.", 2502.01, True),
        ("The total is 294.00", 294, True),
        ("There are 12940 rentals", 294, False),
        ("Rated PG-13", 1000, False),
    ],
)
def test_a_number_is_found_however_it_is_written(
    text: str, value: float, stated: bool
) -> None:
    assert document_eval.holds_number(text, value) is stated


def test_the_result_rows_can_state_the_number() -> None:
    answer = {
        "response": "Adds up every payment.",
        "sql_response_from_db": [{"t": "7.5"}],
    }

    assert document_eval.failures({}, answer, 7.5) == []
    assert document_eval.failures({}, answer, 8) == ["does not state 8"]


def test_citations_are_checked_both_ways() -> None:
    answer = {"document_citations": [{"label": "a.md, section X, Y"}]}

    assert document_eval.citation_failures({"cites": ["a.md"]}, answer) == []
    assert document_eval.citation_failures({"cites": []}, answer) == ["cites a.md"]
    assert document_eval.citation_failures({"cites": ["b.md"]}, answer) == [
        "does not cite b.md"
    ]


def test_the_question_set_is_well_formed() -> None:
    files = document_eval.DEFAULT_QUESTIONS.parent / "files"
    questions = json.loads(document_eval.DEFAULT_QUESTIONS.read_text())["questions"]

    assert len({q["id"] for q in questions}) == len(questions)
    assert {q["kind"] for q in questions} == set(document_eval.KINDS)
    for question in questions:
        assert question.get("answer_sql") or question.get("contains")
        assert all((files / name).is_file() for name in question["cites"])
        for pattern in question.get("contains", []) + question.get("excludes", []):
            re.compile(pattern)


@pytest.mark.parametrize(
    ("response", "passes"),
    [
        (
            "No, they don't match. The Q3 review says 1,050 films, but the "
            "public.film table in the database has 1,000. That's 50 fewer.",
            True,
        ),
        ("They differ: 1,000 in the database, 1,050 in the review.", True),
        # Each number with the wrong source.
        ("They differ. The database has 1050 films; the review reports 1000.", False),
        ("No, the database has 1050 films while the review says 1000.", False),
        ("No: 1,050 in the database, 1,000 in the review.", False),
        # Both right, and the disagreement never mentioned.
        ("The review says 1050 and the database has 1000 films.", False),
    ],
)
def test_the_conflicting_counts_are_checked_against_their_sources(
    response: str, passes: bool
) -> None:
    questions = json.loads(document_eval.DEFAULT_QUESTIONS.read_text())["questions"]
    conflict = next(q for q in questions if q["id"] == "both-conflict")

    found = document_eval.failures(conflict, {"response": response}, None)

    assert (found == []) is passes
