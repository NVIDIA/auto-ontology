# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dated notes on what happened in each stretch of a transcript.

Every route into the graph and the turn vectors starts from a search, and a
search finds pieces. A question about the conversation itself -- summarise
how the project went, which topics came up in what order -- needs the whole
of it, and an agent assembling that from searches leaves out whatever it did
not think to look for. ``list_subjects`` narrowed the gap and the outline of
statement names narrowed it further; both are names, and a name does not say
what happened.

These notes do. A model reads a span of turns in order and writes what
happened in it, as dated lines that keep the concrete facts -- figures,
versions, names, dates, what changed and why. It is the idea behind Mastra's
Observational Memory, built once per span instead of rewritten as the
conversation grows: the transcript here is complete before anything is asked
of it, so there is nothing to keep up to date.

A span is a slice of one session rather than a whole one. A BEAM session runs
to 290,000 characters, past where a model reads every turn with equal care,
and a note that skipped the middle would read as complete.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from sqlalchemy import and_, delete, insert, select

from auto_ontology.conversations.embedding_rows import _parse_anchor
from auto_ontology.conversations.store import fetch_turns
from auto_ontology.dal import schema as s
from auto_ontology.dal.session import store, write_transaction

logger = logging.getLogger(__name__)

__all__ = [
    "Digest",
    "Span",
    "build_digests",
    "build_levels",
    "deepest_fitting",
    "digest_listing",
    "fetch_digests",
    "format_digests",
    "groups_of",
    "levels_above",
    "spans_of",
    "within",
]

#: Longest span, in characters of turn text, given to the model at once.
SPAN_CHARS = 80_000

_SYSTEM = """\
You are writing notes on part of a conversation between a user and an \
assistant, so that someone who never reads the transcript can later answer \
questions about it: summarise it, say what happened in what order, say what \
the user decided, changed or asked for.

Write at most one line per turn, in order, each starting with the turn \
number in brackets and no longer than about 30 words, e.g. "[12] User \
switched the autocomplete to the Geocoding API with a 300ms debounce." The \
whole set stays under {budget} characters, so a turn that adds nothing new \
gets no line.

Lead each line with what the user did, decided, reported or asked for, and \
keep the concrete facts that a later question could ask about: numbers, \
versions, names of people and tools, dates and deadlines, scores and \
measurements. What the assistant suggested gets a few words, not its code. \
When something replaces or contradicts an earlier statement, say so on its \
line. Do not add judgements, advice or anything the turns do not say. Write \
the lines and nothing else."""

#: Characters asked of each note. A BEAM 100K transcript is about nine spans,
#: and the notes for all of them have to fit one conversation observation.
NOTE_CHARS = 2_000

#: The conversation observation the notes are built to fit, the default of
#: ``max_conversation_observation_chars``.
LISTING_CHARS = 24_000

#: How far a listing may shorten its notes before a level above them reads
#: better: cut to half, a note still says what happened in each part; cut to a
#: quarter, as every note on a year of Slack threads would be, it does not.
#: BEAM 100K's longest set of notes is cut to 0.94, so it gets no level above.
STRETCH = 2

#: Characters asked of a condensed note. Asked for :data:`NOTE_CHARS`, the
#: model writes some 10% over, and a level of them no longer fits uncut.
CONDENSED_CHARS = 1_600

_CONDENSE = """\
You are condensing notes on a conversation into one note on a longer stretch \
of it, so that someone who reads only this note can summarise the stretch, \
say what happened in what order, and know which days to look at for more.

Write the events in order, one line each, each starting with its date and \
the turns it came from in brackets, e.g. "[March-15-2024, turns 12-18] User \
switched the autocomplete to the Geocoding API." Lead with what was done, \
decided, changed or reported, and keep the figures, versions, names, dates \
and outcomes a later question could ask about. Join lines that follow one \
piece of work into one, and say when something replaced an earlier \
statement. The whole note stays under {budget} characters. Do not add \
anything the notes do not say. Write the lines and nothing else."""


@dataclass(frozen=True)
class Span:
    """Consecutive turns of one session, small enough to read at once."""

    conversation_id: str
    session_index: int | None
    time_anchor: str | None
    turns: tuple[dict[str, Any], ...]

    @property
    def first_turn(self) -> int:
        return int(self.turns[0]["turn_index"])

    @property
    def last_turn(self) -> int:
        return int(self.turns[-1]["turn_index"])

    def text(self) -> str:
        return "\n\n".join(
            f"[{t['turn_index']}] USER: {t['question']}\nASSISTANT: {t['answer']}"
            for t in self.turns
        )


@dataclass(frozen=True)
class Digest:
    """The note written for one span, or condensed from the notes below it.

    A note at *level* 0 is on turns. One at a higher level condenses
    consecutive notes of the level below and runs from *time_anchor* through
    *until_anchor*.
    """

    conversation_id: str
    session_index: int | None
    first_turn: int
    last_turn: int
    time_anchor: str | None
    note: str
    until_anchor: str | None = None
    level: int = 0


def _size(turn: dict[str, Any]) -> int:
    return len(turn["question"]) + len(turn["answer"])


def spans_of(turns: Sequence[dict[str, Any]], limit: int = SPAN_CHARS) -> list[Span]:
    """*turns*, in transcript order, cut into spans that never cross a session.

    A span closes before the turn that would take it past *limit*; one turn
    over the limit on its own is still a span, since splitting a turn would
    separate a question from its answer.
    """
    spans: list[Span] = []
    current: list[dict[str, Any]] = []
    size = 0

    def close() -> None:
        if current:
            first = current[0]
            spans.append(
                Span(
                    conversation_id=str(first["conversation_id"]),
                    session_index=first.get("session_index"),
                    time_anchor=first.get("time_anchor"),
                    turns=tuple(current),
                )
            )

    for turn in turns:
        same = current and (
            turn["conversation_id"] == current[0]["conversation_id"]
            and turn.get("session_index") == current[0].get("session_index")
        )
        if current and (not same or size + _size(turn) > limit):
            close()
            current, size = [], 0
        current.append(turn)
        size += _size(turn)
    close()
    return spans


def _write_note(span: Span) -> Digest:
    from auto_ontology.utils.llm_invoke import get_llm_client, invoke_with_retry

    when = f" It took place on {span.time_anchor}." if span.time_anchor else ""
    response = invoke_with_retry(
        get_llm_client(temperature=0.0, max_tokens=4096),
        [
            SystemMessage(content=_SYSTEM.format(budget=f"{NOTE_CHARS:,}")),
            HumanMessage(
                content=(
                    f"Turns {span.first_turn} to {span.last_turn}.{when}\n\n"
                    f"{span.text()}"
                )
            ),
        ],
    )
    return Digest(
        conversation_id=span.conversation_id,
        session_index=span.session_index,
        first_turn=span.first_turn,
        last_turn=span.last_turn,
        time_anchor=span.time_anchor,
        note=str(response.content).strip(),
    )


def _block(d: Digest, several: bool = False) -> tuple[str, str]:
    """*d*'s heading -- where it is, which turns, which days -- and its note."""
    where = f"Conversation {d.conversation_id}, " if several else ""
    session = f"session {d.session_index + 1}, " if d.session_index is not None else ""
    if d.time_anchor and d.until_anchor and d.until_anchor != d.time_anchor:
        when = f" ({d.time_anchor} to {d.until_anchor})"
    else:
        when = f" ({d.time_anchor})" if d.time_anchor else ""
    heading = f"{where}{session}turns {d.first_turn}-{d.last_turn}{when}:"
    return heading[0].upper() + heading[1:], d.note


def _listing_size(digests: Sequence[Digest]) -> int:
    return sum(len(h) + len(n) + 3 for h, n in map(_block, digests))


def groups_of(
    digests: Sequence[Digest], budget: int = LISTING_CHARS
) -> list[list[Digest]]:
    """*digests*, one conversation's notes in order, cut into runs to condense.

    As many runs as condensed notes fit *budget*, so one level above is
    usually enough; a run still closes at :data:`SPAN_CHARS`, the most a model
    is given at once, and always holds at least two notes so a level shrinks.
    """
    per = max(2, -(-len(digests) // max(1, budget // NOTE_CHARS)))
    runs: list[list[Digest]] = []
    current: list[Digest] = []
    size = 0
    for d in digests:
        if current and (len(current) == per or size + len(d.note) > SPAN_CHARS):
            if len(current) > 1:
                runs.append(current)
                current, size = [], 0
        current.append(d)
        size += len(d.note)
    if len(current) == 1 and runs:
        runs[-1].extend(current)
    elif current:
        runs.append(current)
    return runs


def _condense(run: Sequence[Digest]) -> Digest:
    from auto_ontology.utils.llm_invoke import get_llm_client, invoke_with_retry

    response = invoke_with_retry(
        get_llm_client(temperature=0.0, max_tokens=4096),
        [
            SystemMessage(content=_CONDENSE.format(budget=f"{CONDENSED_CHARS:,}")),
            HumanMessage(content="\n\n".join(f"{h}\n{n}" for h, n in map(_block, run))),
        ],
    )
    first, last = run[0], run[-1]
    sessions = {d.session_index for d in run}
    earliest, latest = _span_of_days(run)
    return Digest(
        conversation_id=first.conversation_id,
        session_index=first.session_index if len(sessions) == 1 else None,
        first_turn=first.first_turn,
        last_turn=last.last_turn,
        time_anchor=earliest,
        note=str(response.content).strip(),
        until_anchor=latest,
        level=first.level + 1,
    )


def _span_of_days(run: Sequence[Digest]) -> tuple[str | None, str | None]:
    """The earliest and latest day *run* covers, as written in its anchors.

    Not its first and last note's: a thread replied to weeks later puts a
    late day among early ones.
    """
    days = [
        (day, anchor)
        for d in run
        for anchor in (d.time_anchor, d.until_anchor)
        if anchor and (day := _parse_anchor(anchor)) is not None
    ]
    if not days:
        return run[0].time_anchor, run[-1].until_anchor or run[-1].time_anchor
    return min(days)[1], max(days)[1]


def levels_above(
    digests: Sequence[Digest], *, budget: int = LISTING_CHARS, workers: int = 4
) -> list[Digest]:
    """The notes condensed from *digests*, level by level, until one level fits.

    *digests* are one level of notes; each conversation is condensed on its
    own. A level whose notes would be shortened past :data:`STRETCH` gets one
    above it, so a set that fits as it is gets none.
    """
    above: list[Digest] = []
    by_conversation: dict[str, list[Digest]] = {}
    for d in digests:
        by_conversation.setdefault(d.conversation_id, []).append(d)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for current in by_conversation.values():
            while len(current) > 1 and _listing_size(current) > budget * STRETCH:
                current = list(pool.map(_condense, groups_of(current, budget)))
                above.extend(current)
    return above


def build_digests(
    database_name: str,
    *,
    conversation_ids: Sequence[str] | None = None,
    workers: int = 4,
) -> int:
    """Write the notes for *database_name*'s transcripts, replacing any before.

    Returns the number of notes written, the levels above included. All of a
    conversation's notes are written in one transaction after every one of
    them is back, so a failed call leaves the previous notes in place rather
    than half of a new set.
    """
    turns = fetch_turns(database_name)
    if conversation_ids is not None:
        wanted = {str(c) for c in conversation_ids}
        turns = [t for t in turns if str(t["conversation_id"]) in wanted]
    spans = spans_of(turns)
    if not spans:
        return 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        digests = list(pool.map(_write_note, spans))
    digests += levels_above(digests, workers=workers)
    _store(database_name, digests)
    logger.info("Wrote %d notes for %s", len(digests), database_name)
    return len(digests)


def build_levels(database_name: str, *, workers: int = 4) -> int:
    """Rewrite the levels above *database_name*'s notes on turns, keeping those.

    Returns the number of notes written above the turns.
    """
    turns = [d for d in fetch_digests(database_name) if d.level == 0]
    above = levels_above(turns, workers=workers)
    _store(
        database_name,
        above,
        from_level=1,
        conversation_ids={d.conversation_id for d in turns},
    )
    logger.info("Wrote %d notes above the turns for %s", len(above), database_name)
    return len(above)


def _store(
    database_name: str,
    digests: Sequence[Digest],
    *,
    from_level: int = 0,
    conversation_ids: Iterable[str] = (),
) -> None:
    """Replace the notes from *from_level* up for the conversations in *digests*
    and in *conversation_ids*, the latter for ones left with none there."""
    d = s.conversation_digest
    with write_transaction():
        handle = store()
        rows = handle.query_read(
            select(s.catalog_database.c.id).where(
                s.catalog_database.c.name == database_name
            )
        )
        if not rows:
            raise ValueError(f"no database named {database_name!r}")
        database_id = str(rows[0]["id"])
        conversations = {x.conversation_id for x in digests} | set(conversation_ids)
        for conversation_id in conversations:
            handle.query_write(
                delete(d).where(
                    and_(
                        d.c.database_id == database_id,
                        d.c.conversation_id == conversation_id,
                        d.c.level >= from_level,
                    )
                )
            )
        for digest in digests:
            handle.query_write(
                insert(d).values(
                    database_id=database_id,
                    conversation_id=digest.conversation_id,
                    session_index=digest.session_index,
                    first_turn=digest.first_turn,
                    last_turn=digest.last_turn,
                    time_anchor=digest.time_anchor,
                    until_anchor=digest.until_anchor,
                    level=digest.level,
                    note=digest.note,
                )
            )


def fetch_digests(database_name: str) -> list[Digest]:
    """*database_name*'s notes, level by level, each level in transcript order."""
    d = s.conversation_digest
    rows = store().query_read(
        select(
            d.c.conversation_id,
            d.c.session_index,
            d.c.first_turn,
            d.c.last_turn,
            d.c.time_anchor,
            d.c.until_anchor,
            d.c.level,
            d.c.note,
        )
        .select_from(
            d.join(s.catalog_database, s.catalog_database.c.id == d.c.database_id)
        )
        .where(s.catalog_database.c.name == database_name)
        .order_by(d.c.level, d.c.conversation_id, d.c.first_turn)
    )
    return [
        Digest(
            conversation_id=str(r["conversation_id"]),
            session_index=r["session_index"],
            first_turn=int(r["first_turn"]),
            last_turn=int(r["last_turn"]),
            time_anchor=r["time_anchor"],
            note=str(r["note"]),
            until_anchor=r["until_anchor"],
            level=int(r["level"]),
        )
        for r in rows
    ]


_HEADING = (
    "Notes on what happened in these past conversations, in order. Each line "
    "starts with the turn it came from; read that turn when an answer rests "
    "    on its exact wording or figures."
)

_CONDENSED = (
    "Each of these notes condenses many shorter ones. Pass a note's dates as "
    "start and end to read the notes under it."
)


def format_digests(digests: Sequence[Digest], limit: int) -> str:
    """*digests* as one observation of at most about *limit* characters.

    Over the limit, every note is shortened by the same share rather than the
    late ones dropped: a question about how something ended needs the end as
    much as one about how it began needs the start.
    """
    if not digests:
        return (
            "No notes are recorded for this database's past conversations. "
            "Search with purpose=conversation instead."
        )
    several = len({d.conversation_id for d in digests}) > 1
    blocks = [_block(d, several) for d in digests]
    heading = _HEADING
    if any(d.level for d in digests):
        heading = f"{_HEADING} {_CONDENSED}"
    total = len(heading) + sum(len(h) + len(n) + 3 for h, n in blocks)
    if total > limit:
        share = max(0.0, (limit - len(heading) - 200) / total)
        blocks = [
            (h, n[: int(len(n) * share)].rsplit("\n", 1)[0] + "\n[...]")
            for h, n in blocks
        ]
    body = "\n\n".join(f"{h}\n{n}" for h, n in blocks)
    return f"{heading}\n\n{body}"


def within(
    digests: Sequence[Digest], start: date | None, end: date | None
) -> list[Digest]:
    """The *digests* whose days overlap *start* through *end*, both included.

    An undated note is left out of any range, since nothing says it is in it.
    """
    kept = []
    for d in digests:
        first = _parse_anchor(d.time_anchor)
        if first is None:
            continue
        last = _parse_anchor(d.until_anchor) or first
        if (start is None or last >= start) and (end is None or first <= end):
            kept.append(d)
    return kept


def deepest_fitting(digests: Sequence[Digest], limit: int) -> list[Digest]:
    """The lowest level of *digests* that a listing of *limit* shortens by no
    more than :data:`STRETCH`, or the highest level when none is that short."""
    levels: dict[int, list[Digest]] = {}
    for d in digests:
        levels.setdefault(d.level, []).append(d)
    for level in sorted(levels):
        if _listing_size(levels[level]) <= limit * STRETCH:
            return levels[level]
    return levels[max(levels)] if levels else []


def _out_of_range(digests: Sequence[Digest], start: str, end: str) -> str:
    days = sorted(
        day for d in digests if (day := _parse_anchor(d.time_anchor)) is not None
    )
    asked = f"from {start or 'the start'} through {end or 'the end'}"
    if not days:
        return f"No notes are dated {asked}: the notes carry no dates."
    return (
        f"No notes are dated {asked}; the notes run from {days[0].isoformat()} "
        f"to {days[-1].isoformat()}. Check the year, or call again without dates."
    )


def digest_listing(
    database_name: str, limit: int, *, start: str = "", end: str = ""
) -> str:
    """:func:`fetch_digests` as one tool observation; empty on a failed read.

    *start* and *end* are the days the model asked for, either may be blank;
    an unreadable one comes back as an error to restate rather than as every
    note, which would read as an answer to the range. Of the notes in range,
    the listing holds the most detailed level that fits it: :func:`deepest_fitting`.
    """
    start, end = (start or "").strip(), (end or "").strip()
    bounds = {"start": start, "end": end}
    days: dict[str, date | None] = {}
    for name, value in bounds.items():
        days[name] = _parse_anchor(value) if value else None
        if value and days[name] is None:
            return f"Error: {name} must be one day, written YYYY-MM-DD, got {value!r}."
    try:
        digests = fetch_digests(database_name)
    except Exception:  # noqa: BLE001 - notes are never worth an episode
        logger.exception("Could not read the notes for %s", database_name)
        digests = []
    if digests and (start or end):
        chosen = within(digests, days["start"], days["end"])
        if not chosen:
            return _out_of_range(digests, start, end)
        digests = chosen
    return format_digests(deepest_fitting(digests, limit), limit)


def main(argv: Sequence[str] | None = None) -> None:
    """Build the notes for the databases named on the command line."""
    import argparse

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("databases", nargs="+")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--levels-only",
        action="store_true",
        help="keep the notes on turns and rewrite only the levels above them",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    build = build_levels if args.levels_only else build_digests
    for name in args.databases:
        print(name, build(name, workers=args.workers))


if __name__ == "__main__":
    main()
