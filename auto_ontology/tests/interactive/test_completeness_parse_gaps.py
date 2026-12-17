# SPDX-FileCopyrightText: Copyright (c) 2026, dante01yoon.
# SPDX-License-Identifier: Apache-2.0

import pytest

from auto_ontology.retrieval.interactive.completeness import _parse_gaps


@pytest.mark.parametrize("prefix", ["  ", "- ", "* "])
def test_every_gap_is_read_when_lines_are_indented_or_bulleted(prefix: str) -> None:
    # The prompts show the expected lines indented, and the caller strips only
    # the response as a whole, so every line after the first keeps its prefix.
    response = (
        f"{prefix}INCOMPLETE: churn rate | denominator unknown\n"
        f"{prefix}INCOMPLETE: active user | threshold missing"
    ).strip()

    assert _parse_gaps(response, []) == [
        ("churn rate", "denominator unknown"),
        ("active user", "threshold missing"),
    ]


def test_complete_still_clears_the_gaps() -> None:
    assert _parse_gaps("COMPLETE", [("churn rate", "denominator unknown")]) == []


def test_a_bulleted_complete_clears_the_gaps() -> None:
    assert _parse_gaps("- COMPLETE", [("churn rate", "denominator unknown")]) == []
