# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for how Supplement notes read beside a description."""

from __future__ import annotations

from auto_ontology.semantic.supplement_notes import (
    MAX_NOTES_CHARS,
    NOTES_HEADER,
    notes_block,
    with_notes,
)

_TABLE_NOTE = {"column_id": None, "column_name": None, "text": "One row per hour."}
_COLUMN_NOTE = {"column_id": "c1", "column_name": "High", "text": "A paid tier."}


def test_notes_follow_the_description_under_their_header() -> None:
    assert with_notes("Seats wanted.", [_TABLE_NOTE, _COLUMN_NOTE], "  ") == "\n".join(
        [
            "Seats wanted.",
            f"  {NOTES_HEADER}",
            "  - One row per hour.",
            "  - High: A paid tier.",
        ]
    )


def test_no_notes_leave_the_description_as_it_is() -> None:
    blank = {**_TABLE_NOTE, "text": "  "}
    assert with_notes("Seats wanted.", []) == "Seats wanted."
    assert with_notes("Seats wanted.", [blank]) == "Seats wanted."


def test_a_note_two_supplements_give_is_shown_once() -> None:
    assert with_notes("", [_TABLE_NOTE, dict(_TABLE_NOTE)]) == (
        f"{NOTES_HEADER}\n- One row per hour."
    )


def test_the_notes_are_cut_to_their_cap() -> None:
    notes = [{"column_name": None, "text": f"{i} " + "x" * 200} for i in range(20)]

    text = with_notes("D.", notes)

    assert text.endswith("\n- …")
    assert len(text) < len("D.") + len(NOTES_HEADER) + MAX_NOTES_CHARS + 20


def test_the_term_extractor_is_told_not_to_restate_the_notes() -> None:
    block = notes_block([_COLUMN_NOTE])

    assert "do not restate them" in block and "- High: A paid tier." in block
