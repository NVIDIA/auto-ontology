# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from auto_ontology.retrieval.conversation.outline import OutlineEntry, format_outline


def _entry(turn: int, session: int, name: str, **kw) -> OutlineEntry:
    return OutlineEntry(
        conversation_id=kw.pop("conversation_id", "c1"),
        turn_index=turn,
        session_index=session,
        time_anchor=kw.pop("time_anchor", None),
        name=name,
        **kw,
    )


ENTRIES = [
    _entry(0, 0, "Meeting at 09:00 CET", time_anchor="March 15, 2024"),
    _entry(0, 0, "Use a time zone converter", time_anchor="March 15, 2024"),
    _entry(
        2,
        0,
        "Tkinter palette code" + " with shades" * 20,
        time_anchor="March 15, 2024",
        proposed=True,
    ),
    _entry(7, 1, "Debugging CSS box model", time_anchor="April 2, 2024"),
]


def test_statements_are_grouped_by_session_and_turn_in_order() -> None:
    text = format_outline(ENTRIES, 10_000)

    assert "Session 1 (March 15, 2024):\n- turn 0: Meeting at 09:00 CET; Use a" in text
    assert "- turn 2: Tkinter palette code" in text
    assert "Session 2 (April 2, 2024):\n- turn 7: Debugging CSS box model" in text
    assert text.index("turn 0") < text.index("turn 2") < text.index("turn 7")
    assert "Conversation c1" not in text


def test_several_conversations_are_named() -> None:
    other = _entry(1, 0, "Flask backend", conversation_id="c2")

    assert "Conversation c2, session 1:" in format_outline([*ENTRIES, other], 10_000)


def test_over_the_limit_proposals_go_first_and_it_says_so() -> None:
    full = format_outline(ENTRIES, 10_000)

    text = format_outline(ENTRIES, len(full) - 1)

    assert len(text) < len(full)
    assert "Tkinter" not in text
    assert "Debugging CSS box model" in text
    assert "proposed are left out" in text


def test_still_over_it_is_cut_at_a_turn_and_says_where() -> None:
    many = [_entry(i, 0, f"statement number {i}") for i in range(200)]

    text = format_outline(many, 2_000)

    assert len(text) <= 2_000
    assert "later turns are not listed" in text
    last = text.split("Cut after turn ", 1)[1].split(" ", 1)[0]
    assert f"- turn {last}: statement number {last}" in text
    assert f"- turn {int(last) + 1}:" not in text


def test_an_empty_graph_says_there_is_nothing() -> None:
    assert format_outline([], 10_000).startswith("No statements are recorded")
