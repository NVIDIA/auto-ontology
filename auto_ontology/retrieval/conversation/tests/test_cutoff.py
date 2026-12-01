# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for recorded-time cutoff parsing and turn filtering (#786).

A question may carry an explicit evidence scope: "using only entries
recorded through May 19, 2025". The cutoff parser extracts the date and
the filter removes turns whose ``time_anchor`` is after it.
"""

from __future__ import annotations

from datetime import date

from auto_ontology.retrieval.conversation.cutoff import (
    filter_turns_by_cutoff,
    parse_recorded_cutoff,
)
from auto_ontology.retrieval.conversation.search import TurnHit


def _hit(
    turn_index: int,
    time_anchor: str | None,
    *,
    conversation_id: str = "conv1",
) -> TurnHit:
    return TurnHit(
        conversation_id=conversation_id,
        turn_index=turn_index,
        session_index=None,
        time_anchor=time_anchor,
        question=f"question {turn_index}",
        answer=f"answer {turn_index}",
        distance=0.5,
    )


# ── Parsing ─────────────────────────────────────────────────────────────


def test_no_cutoff_returns_empty():
    result = parse_recorded_cutoff("What was the booking status on May 19?")
    assert not result.found
    assert not result.ambiguous


def test_through_date_is_parsed():
    result = parse_recorded_cutoff(
        "Using only entries recorded through May 19, 2025, would the booking "
        "have appeared active?"
    )
    assert result.found
    assert result.cutoff == date(2025, 5, 19)


def test_up_to_date_is_parsed():
    result = parse_recorded_cutoff("using only records available up to May 19, 2025")
    assert result.found
    assert result.cutoff == date(2025, 5, 19)


def test_iso_date_is_parsed():
    result = parse_recorded_cutoff("using only records recorded through 2025-05-19")
    assert result.found
    assert result.cutoff == date(2025, 5, 19)


def test_us_slash_date_is_parsed():
    result = parse_recorded_cutoff("using entries available through 05/19/2025")
    assert result.found
    assert result.cutoff == date(2025, 5, 19)


def test_before_date_is_parsed():
    result = parse_recorded_cutoff("using only records recorded before May 20, 2025")
    assert result.found
    assert result.cutoff == date(2025, 5, 20)


def test_ambiguous_phrase_is_flagged():
    result = parse_recorded_cutoff(
        "using only entries recorded through someday, would the booking "
        "have appeared active?"
    )
    assert not result.found
    assert result.ambiguous
    assert result.phrase is not None


def test_empty_query_returns_empty():
    result = parse_recorded_cutoff("")
    assert not result.found
    assert not result.ambiguous


def test_trailing_question_text_does_not_break_parsing():
    result = parse_recorded_cutoff(
        "Using only entries recorded through May 19, 2025 would the Cedar "
        "workshop booking have appeared active on May 19?"
    )
    assert result.found
    assert result.cutoff == date(2025, 5, 19)


# ── Filtering ───────────────────────────────────────────────────────────


def test_turns_after_cutoff_are_dropped():
    turns = [
        _hit(1, "May 10, 2025"),
        _hit(2, "May 12, 2025"),
        _hit(3, "May 20, 2025"),
    ]
    kept, dropped, undated = filter_turns_by_cutoff(turns, date(2025, 5, 19))
    assert [t.turn_index for t in kept] == [1, 2]
    assert dropped == 1
    assert undated == 0


def test_cutoff_is_inclusive():
    turns = [
        _hit(1, "May 19, 2025"),
        _hit(2, "May 20, 2025"),
    ]
    kept, dropped, undated = filter_turns_by_cutoff(turns, date(2025, 5, 19))
    assert [t.turn_index for t in kept] == [1]
    assert dropped == 1


def test_undated_turns_are_kept():
    turns = [
        _hit(1, None),
        _hit(2, "May 20, 2025"),
    ]
    kept, dropped, undated = filter_turns_by_cutoff(turns, date(2025, 5, 19))
    assert [t.turn_index for t in kept] == [1]
    assert dropped == 1
    assert undated == 1


def test_unparseable_anchor_is_treated_as_undated():
    turns = [
        _hit(1, "not a date"),
        _hit(2, "May 20, 2025"),
    ]
    kept, dropped, undated = filter_turns_by_cutoff(turns, date(2025, 5, 19))
    assert [t.turn_index for t in kept] == [1]
    assert dropped == 1
    assert undated == 1


def test_all_turns_before_cutoff_are_kept():
    turns = [
        _hit(1, "May 10, 2025"),
        _hit(2, "May 12, 2025"),
    ]
    kept, dropped, undated = filter_turns_by_cutoff(turns, date(2025, 5, 19))
    assert [t.turn_index for t in kept] == [1, 2]
    assert dropped == 0


def test_empty_turns_list():
    kept, dropped, undated = filter_turns_by_cutoff([], date(2025, 5, 19))
    assert kept == []
    assert dropped == 0
    assert undated == 0
