# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parse an explicit recorded-time cutoff from a question and filter turns.

A user may scope a question to the evidence available at a point in time:
"using only entries recorded through May 19, 2025" asks for an answer built
from turns whose recording date is on or before May 19. Without this filter,
retrieval surfaces every matching turn regardless of when it was recorded,
so a correction entered on May 20 can appear in an answer that was meant to
ignore it.

This module parses the cutoff phrase and filters :class:`TurnHit` objects by
their ``time_anchor`` — the date the speaker treated as "now", which is the
recording date of the turn.

The cutoff is **inclusive**: "through May 19" keeps turns recorded on May 19.
Date-only cutoffs are treated as inclusive of the entire day, so a turn
recorded at any time on May 19 survives a "through May 19" cutoff.
"""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from auto_ontology.retrieval.conversation.search import TurnHit

__all__ = [
    "CutoffResult",
    "filter_turns_by_cutoff",
    "parse_recorded_cutoff",
]

# Anchor formats already used by the conversation ingestion path (see
# ``auto_ontology.conversations.embedding_rows._ANCHOR_FORMATS``). Reusing
# them keeps the cutoff and the anchor on the same calendar.
_DATE_FORMATS = (
    "%B %d, %Y",  # "May 19, 2025"
    "%B %d %Y",  # "May 19 2025"
    "%b %d, %Y",  # "May 19, 2025" (abbreviated month)
    "%b %d %Y",  # "May 19 2025" (abbreviated month)
    "%Y-%m-%d",  # "2025-05-19"
    "%m/%d/%Y",  # "05/19/2025"
    "%B-%d-%Y",  # "May-19-2025"
    "%b-%d-%Y",  # "May-19-2025" (abbreviated month)
    "%d %B %Y",  # "19 May 2025"
    "%d %b %Y",  # "19 May 2025" (abbreviated month)
)

#: A standalone date expression that can appear after a cutoff keyword.
#: Month names are case-insensitive via ``re.IGNORECASE`` on the compiled
#: pattern. The alternatives cover every format in ``_DATE_FORMATS``.
_DATE_RE = re.compile(
    r"("
    r"[A-Z]{3,9}\s+\d{1,2},?\s+\d{4}"  # "May 19, 2025" / "May 19 2025"
    r"|\d{4}-\d{2}-\d{2}"  # "2025-05-19"
    r"|\d{1,2}/\d{1,2}/\d{4}"  # "05/19/2025"
    r"|[A-Z]{3,9}-\d{1,2}-\d{4}"  # "May-19-2025"
    r"|\d{1,2}\s+[A-Z]{3,9}\s+\d{4}"  # "19 May 2025"
    r")",
    re.IGNORECASE,
)

#: Phrases that introduce an evidence cutoff. When one of these is present,
#: the next date expression in the query is the cutoff date.
_SCOPING_RE = re.compile(
    r"(?:using\s+only|use\s+only|only\s+using"
    r"|records?\s+(?:available|recorded)\s+(?:through|up\s+to|before|by)"
    r"|entries?\s+(?:available|recorded)\s+(?:through|up\s+to|before|by)"
    r"|available\s+(?:through|up\s+to|before|by)"
    r"|recorded\s+(?:through|up\s+to|before|by)"
    r"|(?:through|up\s+to|until|till)\s+"
    r")",
    re.IGNORECASE,
)


class CutoffResult:
    """The outcome of parsing a cutoff from a question.

    *cutoff* is the parsed date, or ``None`` when no cutoff was found or the
    date could not be parsed. *ambiguous* is set when a cutoff phrase was
    detected but the date could not be resolved, so the caller can report the
    limitation rather than silently answering without the filter.
    """

    __slots__ = ("cutoff", "ambiguous", "phrase")

    def __init__(
        self,
        cutoff: date | None = None,
        ambiguous: bool = False,
        phrase: str | None = None,
    ) -> None:
        self.cutoff = cutoff
        self.ambiguous = ambiguous
        self.phrase = phrase

    @property
    def found(self) -> bool:
        return self.cutoff is not None


def _try_parse_date(text: str) -> date | None:
    """Parse *text* as a date using the known anchor formats."""
    text = text.strip().rstrip(".")
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def parse_recorded_cutoff(query: str) -> CutoffResult:
    """Extract an inclusive recorded-time cutoff from *query*.

    Returns a :class:`CutoffResult` whose ``cutoff`` is the parsed date when
    a cutoff phrase and a parseable date were found, ``ambiguous`` when a
    phrase was detected but the date could not be resolved, and ``found`` is
    ``False`` when no cutoff phrase was present at all.
    """
    stripped = (query or "").strip()
    if not stripped:
        return CutoffResult()

    scoping = _SCOPING_RE.search(stripped)
    if scoping is None:
        return CutoffResult()

    # Search for a date in the text after the scoping phrase.
    after = stripped[scoping.end() :]
    date_match = _DATE_RE.search(after)
    if date_match is None:
        return CutoffResult(ambiguous=True, phrase=scoping.group(0).strip())

    cutoff = _try_parse_date(date_match.group(1))
    if cutoff is not None:
        return CutoffResult(cutoff=cutoff, phrase=scoping.group(0).strip())

    return CutoffResult(ambiguous=True, phrase=scoping.group(0).strip())


def _anchor_date(turn: "TurnHit") -> date | None:
    """Parse the turn's ``time_anchor`` as a date, or ``None``."""
    if not turn.time_anchor:
        return None
    return _try_parse_date(turn.time_anchor)


def filter_turns_by_cutoff(
    turns: list["TurnHit"], cutoff: date
) -> tuple[list["TurnHit"], int, int]:
    """Filter *turns* to those recorded on or before *cutoff*.

    Returns ``(kept, dropped, undated)`` where *dropped* is the count of turns
    whose recording date is after the cutoff and *undated* is the count of
    turns whose ``time_anchor`` is missing or unparseable. Undated turns are
    kept: dropping them would silently remove evidence whose date is simply
    unknown, and the caller should report the limitation instead.
    """
    kept: list["TurnHit"] = []
    dropped = 0
    undated = 0
    for turn in turns:
        anchor = _anchor_date(turn)
        if anchor is None:
            undated += 1
            kept.append(turn)
        elif anchor <= cutoff:
            kept.append(turn)
        else:
            dropped += 1
    return kept, dropped, undated
