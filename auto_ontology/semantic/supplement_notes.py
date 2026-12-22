# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""How Supplement notes read in a description prompt.

The digest (``auto_ontology.semantic.supplements``) stores what a Supplement
says a table or column means; the Term extractor and the attribute describer
hand those notes to the model through :func:`notes_block`.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

_HEADER = "Definitions from the data owner (they override what the names suggest; state them in the descriptions):"


def note_line(note: dict[str, Any]) -> str:
    """``- column: text`` for a column note, ``- text`` for a table note."""
    column = note.get("column_name")
    return f"- {column}: {note['text']}" if column else f"- {note['text']}"


def notes_block(notes: Iterable[dict[str, Any]]) -> str:
    """The notes as a prompt section, or ``""`` when there are none."""
    lines = [note_line(note) for note in notes if (note.get("text") or "").strip()]
    if not lines:
        return ""
    return "\n" + _HEADER + "\n" + "\n".join(lines) + "\n"
