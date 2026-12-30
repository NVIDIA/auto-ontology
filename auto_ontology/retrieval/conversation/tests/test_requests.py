# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from auto_ontology.retrieval.conversation.requests import format_standing_requests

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

    assert "a" * 40 in text
    assert "b" not in text.removeprefix(HEADING)


def test_no_requests_is_no_section() -> None:
    assert format_standing_requests([{"description": "  "}], HEADING, 1000) == ""
    assert format_standing_requests([], HEADING, 1000) == ""
