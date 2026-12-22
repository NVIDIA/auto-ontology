# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for shaping persisted messages into safe agent context."""

from auto_ontology.server.chat.conversation_dal import (
    _has_stored_answer,
    _rows_to_history,
)


def _row(
    role: str,
    content: str,
    *,
    sql_code: str | None = None,
    sql_response: str | None = None,
) -> dict:
    return {
        "role": role,
        "content": content,
        "sql_code": sql_code,
        "sql_response": sql_response,
    }


def test_history_excludes_results_charts_and_errors() -> None:
    rows = [
        _row("user", "Show revenue"),
        _row(
            "assistant",
            "Revenue query",
            sql_code="SELECT SUM(revenue) FROM sales",
        ),
        _row("assistant", "", sql_response='[{"revenue": 10}]'),
        _row("assistant", "```chart\n{}\n```"),
        _row("user", "Broken request"),
        _row("assistant", "Agent failed: unavailable"),
    ]

    history = _rows_to_history(rows)

    assert len(history) == 1
    assert history[0].question == "Show revenue"
    assert history[0].sql_code == "SELECT SUM(revenue) FROM sales"


def test_history_keeps_only_latest_five_completed_turns() -> None:
    rows = []
    for index in range(7):
        rows.extend(
            [
                _row("user", f"question {index}"),
                _row("assistant", f"answer {index}"),
            ]
        )

    history = _rows_to_history(rows)

    assert [turn.question for turn in history] == [
        "question 2",
        "question 3",
        "question 4",
        "question 5",
        "question 6",
    ]


def test_new_user_message_replaces_unanswered_pending_turn() -> None:
    rows = [
        _row("user", "cancelled question"),
        _row("user", "completed question"),
        _row("assistant", "completed answer"),
    ]

    history = _rows_to_history(rows)

    assert len(history) == 1
    assert history[0].question == "completed question"


def test_one_large_turn_is_bounded() -> None:
    history = _rows_to_history(
        [
            _row("user", "q" * 10_000),
            _row("assistant", "a" * 10_000, sql_code="s" * 10_000),
        ]
    )

    turn = history[0]
    assert len(turn.question) + len(turn.response) + len(turn.sql_code or "") <= 12_000


def test_history_does_not_duplicate_turn_with_explanation_bubble() -> None:
    rows = [
        _row("user", "Top revenue regions?"),
        _row(
            "assistant", "Top 2 are North and South.", sql_code="SELECT region FROM t"
        ),
        _row("assistant", "", sql_response='[{"region": "North"}]'),
        _row("assistant", "**Result explanation:**\n- North leads."),
        _row("user", "How about South?"),
    ]

    history = _rows_to_history(rows)

    assert len(history) == 1
    assert history[0].question == "Top revenue regions?"
    assert history[0].response == "Top 2 are North and South."


def test_a_chart_or_table_row_is_not_the_stored_answer() -> None:
    chart = ("assistant", "```chart\n{}\n```", None, None)
    table = ("assistant", "", None, '[{"x": 1}]')
    answer = ("assistant", "x = 1.", "SELECT 1 AS x", None)

    assert not _has_stored_answer([])
    assert not _has_stored_answer([chart, table])
    assert _has_stored_answer([answer, chart])
