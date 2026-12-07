# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A limit on when evidence was recorded, as the user stated it.

"Using only what was recorded through May 19" restricts the evidence, not the
events: a booking made on May 18 and cancelled on May 20 was still a booking
on the evidence allowed. The limit is on each turn's ``time_anchor`` -- when it
was said -- and never on a date the turn mentions.

The model states the limit as an argument and the library applies it. Read
from the question instead, every word that can precede a date becomes a
trigger: "walk me through", "Slack messages after May 20", a range. The model
reads the sentence; this reads only the date it was given.

Two arguments rather than one with a flag, because the question already says
which it is: "through May 19" includes the day and "before May 20" does not,
and asking for a separate inclusive/exclusive choice invites the two to
disagree.

A date that cannot be read is an error, not "no limit". Treated as no limit it
returns everything, including the turns the user excluded, and the answer says
nothing about it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime

__all__ = [
    "RecordedCutoff",
    "admits_nothing",
    "parse_cutoff",
    "read_recorded",
    "recorded_by",
]

#: ISO, and the style stored turns are dated in, which the model reads in every
#: turn it is shown and may copy back. Both name one day; "05/06/2024" and
#: "May 19" do not, and are refused rather than guessed.
_FORMATS = ("%Y-%m-%d", "%B-%d-%Y")

#: The stored dates a cutoff trusts. The embedding text also reads
#: "05/06/2024", as May 6; a source writing day first means June 5, and
#: under a cutoff that reading would admit a turn from after it.
_RECORDED_FORMATS = ("%B-%d-%Y", "%b-%d-%Y", "%B %d, %Y", "%Y-%m-%d")


def read_recorded(value: str | None) -> date | None:
    """A turn's stored ``time_anchor`` as a day, or ``None`` if it names no one day."""
    text = (value or "").strip()
    for fmt in _RECORDED_FORMATS:
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


@dataclass(frozen=True)
class RecordedCutoff:
    """The last day evidence may be from, or the first day it may not."""

    day: date
    inclusive: bool

    def admits(self, recorded: date | None) -> bool:
        """Whether evidence recorded on *recorded* is within the limit.

        Undated evidence is not: nothing shows it was recorded in time.
        """
        if recorded is None:
            return False
        return recorded <= self.day if self.inclusive else recorded < self.day

    def phrase(self) -> str:
        """The limit as the model stated it, for messages about it."""
        word = "through" if self.inclusive else "before"
        return f"recorded {word} {self.day.isoformat()}"


def recorded_by(
    anchors: Mapping[tuple[str, int], str | None],
) -> dict[tuple[str, int], date | None]:
    """The latest day each turn can have been said on, keyed as *anchors* is.

    A dated turn was said on its date. An undated one was said before every
    turn that follows it in its transcript, so the earliest date among those
    bounds it: a turn with no date followed by one dated May 10 was said by
    May 10, and a cutoff of May 19 admits it. Only a turn with no dated turn
    after it is unbounded, and ``None``.

    The earliest later date rather than the next one, so that a transcript
    whose dates do not rise in order still gives a bound that holds.
    """
    bounds: dict[tuple[str, int], date | None] = {}
    later: dict[str, date | None] = {}
    for key in sorted(anchors, key=lambda k: (k[0], k[1]), reverse=True):
        conversation_id = key[0]
        own = read_recorded(anchors[key])
        bound = later.get(conversation_id)
        bounds[key] = own if own is not None else bound
        if own is not None and (bound is None or own < bound):
            later[conversation_id] = own
    return bounds


def admits_nothing(
    cutoff: RecordedCutoff, bounds: Mapping[tuple[str, int], date | None]
) -> str | None:
    """An error when *cutoff* leaves no turn of the memory, else ``None``.

    A limit before every recorded turn is usually a misread year, and answered
    from it would look like a careful answer from nothing. It is still the
    limit the user may have meant, so the caller keeps it and the message
    says how to correct it rather than how to drop it. A limit after every
    turn leaves everything in, so it is let through. *bounds* is
    :func:`recorded_by`'s result; with no dated turn at all there is no range
    to check against.
    """
    days = [day for day in bounds.values() if day is not None]
    if not days or any(cutoff.admits(day) for day in days):
        return None
    return (
        f"Error: no turn in this memory was {cutoff.phrase()}; turns run from "
        f"{min(days).isoformat()} to {max(days).isoformat()}. The limit stays: "
        "if its year is wrong, search again with the corrected date; if it is "
        "right, nothing in this memory falls within it."
    )


def _read(value: str) -> date | None:
    for fmt in _FORMATS:
        try:
            return datetime.strptime(value, fmt).date()
        except ValueError:
            continue
    return None


def parse_cutoff(
    recorded_through: str | None = None, recorded_before: str | None = None
) -> RecordedCutoff | None | str:
    """The cutoff the arguments state, ``None`` for none, or an error message.

    The error is the text to return to the model, so it can restate the date
    and call again.
    """
    through = (recorded_through or "").strip()
    before = (recorded_before or "").strip()
    if through and before:
        return (
            "Error: give recorded_through or recorded_before, not both. "
            "Through includes the day; before does not."
        )
    value = through or before
    if not value:
        return None
    day = _read(value)
    if day is None:
        name = "recorded_through" if through else "recorded_before"
        return (
            f"Error: {name} must be one day, written YYYY-MM-DD, got {value!r}. "
            "Work out the year from the dates on the turns; if the question "
            "does not settle the day, say so instead of searching."
        )
    return RecordedCutoff(day=day, inclusive=bool(through))
