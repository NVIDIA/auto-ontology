# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Any

import pytest

from auto_ontology.retrieval.conversation import requests
from auto_ontology.retrieval.conversation.requests import (
    format_standing_requests,
    standing_requests,
)

HEADING = "Standing requests."


def test_each_request_is_one_line_with_the_turn_it_was_said_in() -> None:
    rows = [
        {
            "description": "Wants dates as MM/DD/YYYY\n when asking about schedules.",
            "turn_indexes": [90, 84],
        },
        {"description": "Prefers Trello.", "turn_indexes": []},
    ]

    assert format_standing_requests(rows, HEADING, 1000) == (
        "Standing requests.\n"
        "- Wants dates as MM/DD/YYYY when asking about schedules. (turn 84)\n"
        "- Prefers Trello."
    )


def test_over_the_limit_the_list_is_cut_at_a_whole_line() -> None:
    rows = [
        {"description": "a" * 40, "turn_indexes": [1]},
        {"description": "b" * 40, "turn_indexes": [2]},
    ]

    text = format_standing_requests(rows, HEADING, len(HEADING) + 60)

    # The newest stays: a later request often replaces an earlier one.
    assert "b" * 40 in text
    assert "a" not in text.removeprefix(HEADING)


def test_what_fits_keeps_the_order_it_was_said_in() -> None:
    rows = [
        {"description": "Dates as MM/DD/YYYY.", "turn_indexes": [1]},
        {"description": "Short bullet points.", "turn_indexes": [5]},
        {"description": "Dates as DD/MM/YYYY.", "turn_indexes": [9]},
    ]

    text = format_standing_requests(rows, HEADING, len(HEADING) + 70)

    assert text == (
        "Standing requests.\n"
        "- Short bullet points. (turn 5)\n"
        "- Dates as DD/MM/YYYY. (turn 9)"
    )


def test_no_requests_is_no_section() -> None:
    assert format_standing_requests([{"description": "  "}], HEADING, 1000) == ""
    assert format_standing_requests([], HEADING, 1000) == ""


def test_across_transcripts_each_line_names_its_conversation() -> None:
    rows = [
        {"conversation_id": "1", "description": "Dates as MM/DD.", "turn_indexes": [4]},
        {"conversation_id": "2", "description": "Short answers.", "turn_indexes": []},
    ]

    assert format_standing_requests(rows, HEADING, 1000) == (
        "Standing requests.\n"
        "- Dates as MM/DD. (conversation 1, turn 4)\n"
        "- Short answers. (conversation 2)"
    )


class _Store:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows
        self.queries: list[Any] = []

    def query_read(self, query: Any) -> list[dict[str, Any]]:
        self.queries.append(query)
        return self.rows


def test_requests_come_in_the_order_they_were_said(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [
        {"conversation_id": "s10", "description": "c", "turn_indexes": [1]},
        {"conversation_id": "s2", "description": "b", "turn_indexes": [30]},
        {"conversation_id": "s2", "description": "a", "turn_indexes": [7, 40]},
    ]
    monkeypatch.setattr(requests, "store", lambda: _Store(rows))

    said = standing_requests("shop", owner="u1")

    assert [row["description"] for row in said] == ["a", "b", "c"]


def test_requests_said_in_slack_channels_are_left_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A Slack channel is people talking to each other, not to the agent.
    fake = _Store([])
    monkeypatch.setattr(requests, "store", lambda: fake)

    standing_requests("shop", owner="u1")

    sql = str(fake.queries[0].compile(compile_kwargs={"literal_binds": True}))
    assert "NOT (EXISTS" in sql
    assert "origin = 'slack'" in sql
