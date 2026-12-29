# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""How Supplement notes read beside a description.

The digest (``auto_ontology.semantic.supplements``) stores what a Supplement
says a table or column means. The notes never rewrite a description: they are
shown after it, by :func:`with_notes`, wherever the description is embedded or
shown to the SQL agent. The Term extractor gets them through
:func:`notes_block`, to choose Terms and names by them.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

_HEADER = (
    "Definitions from the data owner (use them to choose the Terms and names; "
    "they are shown beside the descriptions, so do not restate them there):"
)
NOTES_HEADER = "Definitions from the data owner (take precedence):"
#: The most note text :func:`with_notes` adds; the rest is cut.
MAX_NOTES_CHARS = 1500


def note_line(note: dict[str, Any]) -> str:
    """``- column: text`` for a column note, ``- text`` for a table note."""
    column = note.get("column_name")
    return f"- {column}: {note['text']}" if column else f"- {note['text']}"


def _lines(notes: Iterable[dict[str, Any]]) -> list[str]:
    """The notes' lines, without repeats or blank notes."""
    return list(
        dict.fromkeys(
            note_line(note) for note in notes if (note.get("text") or "").strip()
        )
    )


def notes_block(notes: Iterable[dict[str, Any]]) -> str:
    """The notes as a prompt section, or ``""`` when there are none."""
    lines = _lines(notes)
    if not lines:
        return ""
    return "\n" + _HEADER + "\n" + "\n".join(lines) + "\n"


def with_notes(
    description: str, notes: Iterable[dict[str, Any]], indent: str = ""
) -> str:
    """*description* followed by the notes, each line after the first indented by *indent*.

    The notes add at most :data:`MAX_NOTES_CHARS` characters; *description*
    alone when there are none.
    """
    lines, size = [], 0
    for line in _lines(notes):
        if size + len(line) > MAX_NOTES_CHARS:
            lines.append("- …")
            break
        lines.append(line)
        size += len(line) + 1
    if not lines:
        return description
    block = [NOTES_HEADER, *lines]
    head = [description] if description else []
    return f"\n{indent}".join(head + block)
