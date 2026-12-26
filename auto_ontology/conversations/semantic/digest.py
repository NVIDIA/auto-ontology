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
conversation grows. A transcript that grew is built again, and a note on turns
that did not change can be kept (*reuse_notes* of :func:`build_digests`).

A span is a slice of one session rather than a whole one. A BEAM session runs
to 290,000 characters, past where a model reads every turn with equal care,
and a note that skipped the middle would read as complete.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from itertools import groupby
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from sqlalchemy import and_, delete, insert, select

from auto_ontology.conversations.embedding_rows import parse_anchor
from auto_ontology.conversations.store import (
    EVERYONE,
    Owner,
    fetch_turns,
    in_memory,
    last_turns,
    owned_by,
    transcript_column,
)
from auto_ontology.dal import schema as s
from auto_ontology.dal.session import store, write_transaction

logger = logging.getLogger(__name__)

__all__ = [
    "HEADINGS_ONLY",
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
    until_anchor: str | None = None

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
            earliest, latest = _earliest_and_latest(
                [t.get("time_anchor") for t in current]
            )
            earliest = earliest or first.get("time_anchor")
            spans.append(
                Span(
                    conversation_id=str(first["conversation_id"]),
                    session_index=first.get("session_index"),
                    time_anchor=earliest,
                    turns=tuple(current),
                    until_anchor=latest if latest != earliest else None,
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

    if span.until_anchor:
        when = f" It took place from {span.time_anchor} to {span.until_anchor}."
    else:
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
        until_anchor=span.until_anchor,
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
    """The earliest and latest day *run* covers, as written in its anchors."""
    found = _earliest_and_latest(
        [a for d in run for a in (d.time_anchor, d.until_anchor)]
    )
    if found == (None, None):
        return run[0].time_anchor, run[-1].until_anchor or run[-1].time_anchor
    return found


def _earliest_and_latest(
    anchors: Sequence[str | None],
) -> tuple[str | None, str | None]:
    """The earliest and latest of *anchors* by day, as written.

    Not the first and last: a thread replied to weeks later puts a late day
    among early ones. ``(None, None)`` when none is a readable day.
    """
    days = [
        (day, anchor)
        for anchor in anchors
        if anchor and (day := parse_anchor(anchor)) is not None
    ]
    if not days:
        return None, None
    return min(days)[1], max(days)[1]


def levels_above(
    digests: Sequence[Digest],
    *,
    budget: int = LISTING_CHARS,
    workers: int = 4,
    others: int = 0,
) -> list[Digest]:
    """The notes condensed from *digests*, level by level, until they fit together.

    *digests* are one level of notes, of one conversation or several. Each
    conversation is condensed on its own, but against the budget they share:
    while the top notes of all of them would be shortened past
    :data:`STRETCH`, the largest that can still shrink gets a level above, so
    a set that fits as it is gets none. *others* is the listing size of
    conversations listed beside these and not rebuilt with them.
    """
    above: list[Digest] = []
    tops: dict[str, list[Digest]] = {}
    for d in digests:
        tops.setdefault(d.conversation_id, []).append(d)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        while (
            total := others + sum(map(_listing_size, tops.values()))
        ) > budget * STRETCH:
            shrinkable = [c for c, top in tops.items() if len(top) > 1]
            if not shrinkable:
                break
            largest = max(shrinkable, key=lambda c: _listing_size(tops[c]))
            share = budget * _listing_size(tops[largest]) // total
            tops[largest] = list(
                pool.map(_condense, groups_of(tops[largest], max(1, share)))
            )
            above.extend(tops[largest])
    return above


def build_digests(
    database_name: str,
    *,
    conversation_ids: Sequence[str] | None = None,
    workers: int = 4,
    still_ours: Callable[[], bool] | None = None,
    reuse_notes: bool = False,
) -> int:
    """Write the notes for *database_name*'s transcripts, replacing any before.

    Returns the number of notes written, the levels above included. Without
    *conversation_ids* every note of the database is replaced, a transcript
    that has no turns left included; with them, only theirs, and their levels
    are sized against the stored top notes of the rest, which they are listed
    beside. All the notes are written in one
    transaction after every one of them is back, so a failed call leaves the
    previous notes in place rather than half of a new set. A transcript whose
    turns changed or first came while they were written is left out, its stored
    notes untouched: they, or the build its upload queued, are on newer turns.

    *still_ours*, when given, is asked inside that transaction and the write
    is skipped, returning 0, once it answers ``False``.

    *reuse_notes* keeps a stored note on exactly the turns and days of a span,
    and asks the model only for the rest. Its turns are the ones it was written
    from: ingest deletes the notes of a transcript whose stored turns changed,
    and notes on turns that changed while they were written are not stored.
    What wrote a note is not recorded, so a kept one may be an older model's or
    prompt's until the notes are built without it. The levels above are always
    condensed again, since one more note can change every group of them.
    """
    database_id = _database_id(database_name)
    windows = (
        None
        if conversation_ids is None
        else [(str(c), -(2**31), 2**31 - 1) for c in conversation_ids]
    )

    def read() -> list[dict[str, Any]]:
        return fetch_turns(database_name, owner=EVERYONE, spans=windows)

    turns = read()
    spans = spans_of(turns)
    stored = _notes_on_turns(database_name) if reuse_notes else {}
    kept = [stored.get(_covers(span)) for span in spans]
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        fresh = pool.map(_write_note, [x for x, note in zip(spans, kept) if not note])
        digests = [note or next(fresh) for note in kept]
    others = 0 if conversation_ids is None else _others_size(database_name, windows)
    digests += levels_above(digests, workers=workers, others=others)
    changed: set[str] = set()

    def left_out() -> set[str]:
        changed.update(_changed(turns, read()))
        return changed

    written = _store(
        database_id,
        database_name,
        digests,
        conversation_ids=conversation_ids or (),
        everything=conversation_ids is None,
        still_ours=still_ours,
        left_out=left_out,
    )
    if not written:
        return 0
    digests = [d for d in digests if d.conversation_id not in changed]
    logger.info(
        "Wrote %d notes for %s, %d of them kept from before",
        len(digests),
        database_name,
        sum(n is not None and n.conversation_id not in changed for n in kept),
    )
    return len(digests)


def _covers(of: Span | Digest) -> tuple[object, ...]:
    """Which turns *of* is on, and the rest of what the model is told of them."""
    return (
        of.conversation_id,
        of.session_index,
        of.first_turn,
        of.last_turn,
        of.time_anchor,
        of.until_anchor,
    )


def _notes_on_turns(database_name: str) -> dict[tuple[object, ...], Digest]:
    """The stored level-0 notes by what they cover, without any left blank."""
    return {
        _covers(d): d
        for d in fetch_digests(database_name, owner=EVERYONE)
        if d.level == 0 and d.note
    }


def _changed(
    turns: Sequence[dict[str, Any]], now: Sequence[dict[str, Any]]
) -> set[str]:
    """The transcripts that do not start *now* with their *turns*, as they were read."""
    was, are = (
        {c: list(said) for c, said in groupby(x, lambda t: str(t["conversation_id"]))}
        for x in (turns, now)
    )
    return {
        c for c in was | are if c not in was or are.get(c, [])[: len(was[c])] != was[c]
    }


def _others_size(
    database_name: str, rebuilt: Sequence[tuple[str, int, int]] | None
) -> int:
    """The listing size of the stored top notes of conversations not in *rebuilt*."""
    skip = {c for c, _, _ in rebuilt or ()}
    tops: dict[str, list[Digest]] = {}
    for d in fetch_digests(database_name, owner=EVERYONE):
        if d.conversation_id in skip:
            continue
        top = tops.get(d.conversation_id)
        if top is None or d.level > top[0].level:
            tops[d.conversation_id] = [d]
        elif d.level == top[0].level:
            top.append(d)
    return sum(map(_listing_size, tops.values()))


def build_levels(database_name: str, *, workers: int = 4) -> int:
    """Rewrite the levels above *database_name*'s notes on turns, keeping those.

    Returns the number of notes written above the turns. A transcript whose
    notes on turns went or were replaced meanwhile is left out: a level above
    the old ones would repeat what they said.
    """
    database_id = _database_id(database_name)

    def read() -> list[Digest]:
        notes = fetch_digests(database_name, owner=EVERYONE)
        return [d for d in notes if d.level == 0]

    turns = read()
    above = levels_above(turns, workers=workers)
    changed: set[str] = set()

    def left_out() -> set[str]:
        changed.update(d.conversation_id for d in set(turns) ^ set(read()))
        return changed

    _store(
        database_id,
        database_name,
        above,
        from_level=1,
        everything=True,
        left_out=left_out,
    )
    above = [d for d in above if d.conversation_id not in changed]
    logger.info("Wrote %d notes above the turns for %s", len(above), database_name)
    return len(above)


def _database_id(database_name: str) -> str:
    rows = store().query_read(
        select(s.catalog_database.c.id).where(
            s.catalog_database.c.name == database_name
        )
    )
    if not rows:
        raise ValueError(f"no database named {database_name!r}")
    return str(rows[0]["id"])


def _store(
    database_id: str,
    database_name: str,
    digests: Sequence[Digest],
    *,
    from_level: int = 0,
    conversation_ids: Iterable[str] = (),
    everything: bool = False,
    still_ours: Callable[[], bool] | None = None,
    left_out: Callable[[], set[str]] | None = None,
) -> bool:
    """Replace the notes from *from_level* up, under the database read at the start.

    Replaced for the conversations in *digests* and in *conversation_ids*, the
    latter for ones left with none, or for every conversation with
    *everything*. Raises when the database is no longer the one read, renamed
    or replaced while the notes were written. *left_out* names conversations
    to leave as they are, and is asked once the database row is locked: an
    edit takes that lock to delete its notes, so it is either seen by the
    answer or deletes what is written here. Returns whether it wrote.
    """
    d = s.conversation_digest
    with write_transaction():
        handle = store()
        if still_ours is not None and not still_ours():
            logger.info("Not writing the notes for %s: superseded", database_name)
            return False
        same = handle.query_read(
            select(s.catalog_database.c.id)
            .where(
                s.catalog_database.c.id == database_id,
                s.catalog_database.c.name == database_name,
            )
            .with_for_update()
        )
        if not same:
            raise ValueError(
                f"database {database_name!r} was renamed or replaced while its "
                "notes were written; build them again"
            )
        skip = left_out() if left_out is not None else set()
        if skip:
            logger.warning(
                "Left out the notes for %s of %s: changed while they were written",
                ", ".join(sorted(skip)),
                database_name,
            )
        digests = [x for x in digests if x.conversation_id not in skip]
        if everything:
            handle.query_write(
                delete(d).where(
                    and_(
                        d.c.database_id == database_id,
                        d.c.level >= from_level,
                        d.c.conversation_id.notin_(skip),
                    )
                )
            )
        else:
            conversations = {x.conversation_id for x in digests}
            conversations |= set(conversation_ids) - skip
            for conversation_id in sorted(conversations):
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
    return True


def fetch_digests(database_name: str | None, *, owner: Owner) -> list[Digest]:
    """*owner*'s notes in *database_name*, level by level, each in transcript order.

    A note is written from one transcript, so it is that transcript's owner's.
    *database_name* of ``None`` reads every memory, naming each transcript as
    :func:`~auto_ontology.conversations.store.transcript_id` writes it.
    """
    d = s.conversation_digest
    conversation = transcript_column(database_name, d.c.conversation_id)
    rows = store().query_read(
        in_memory(
            select(
                conversation.label("conversation_id"),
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
            .where(owned_by(owner, d))
            .order_by(d.c.level, conversation, d.c.first_turn),
            database_name,
        )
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
    "on its exact wording or figures."
)

_CUT = "\n[...]"

#: The least a note is cut to before a listing gives headings instead: about
#: two lines, below which a note no longer says what happened.
MIN_NOTE_CHARS = 200

#: Opens the line a listing ends with when it holds headings and no note text.
HEADINGS_ONLY = "[Left out the text of every note"

_CONDENSED = (
    "Each of these notes condenses many shorter ones, and each line starts "
    "with its date and the turns it came from. Pass a note's dates as start "
    "and end, converted to YYYY-MM-DD, to read the notes under it."
)


def format_digests(digests: Sequence[Digest], limit: int) -> str:
    """*digests* as one observation of at most *limit* characters.

    Over the limit, every note is shortened by the same share rather than the
    late ones dropped: a question about how something ended needs the end as
    much as one about how it began needs the start. When that would leave a
    note under :data:`MIN_NOTE_CHARS`, the listing gives the headings alone,
    as many as fit, and says so.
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
    text = _join(heading, blocks)
    if len(text) <= limit:
        return text
    fixed = len(heading) + sum(len(h) + 3 + len(_CUT) for h, _ in blocks)
    notes = sum(len(n) for _, n in blocks)
    room = (limit - fixed) / len(blocks)
    if notes and room >= min(MIN_NOTE_CHARS, notes / len(blocks)):
        share = (limit - fixed) / notes
        cut = [n[: int(len(n) * share)].rsplit("\n", 1)[0] for _, n in blocks]
        if any(cut):
            return _join(heading, [(h, n + _CUT) for (h, _), n in zip(blocks, cut)])
    return _headings_only(heading, [h for h, _ in blocks], limit)


def _join(heading: str, blocks: Sequence[tuple[str, str]]) -> str:
    return "\n\n".join([heading, *(f"{h}\n{n}" for h, n in blocks)])


def _headings_only(heading: str, headings: Sequence[str], limit: int) -> str:
    """As many of *headings* as fit *limit* with a line saying the rest are out."""

    def omitted(left: int) -> str:
        more = f" and {left} more notes" if left else ""
        return f"{HEADINGS_ONLY}{more} to fit; ask for a range of dates to read them.]"

    reserve = 2 + len(omitted(len(headings)))
    size, count = len(heading), 0
    while count < len(headings) and size + 2 + len(headings[count]) + reserve <= limit:
        size += 2 + len(headings[count])
        count += 1
    text = "\n\n".join([heading, *headings[:count], omitted(len(headings) - count)])
    return text[:limit]


def within(
    digests: Sequence[Digest], start: date | None, end: date | None
) -> list[Digest]:
    """The *digests* whose days overlap *start* through *end*, both included.

    An undated note is left out of any range, since nothing says it is in it.
    """
    kept = []
    for d in digests:
        first = parse_anchor(d.time_anchor)
        if first is None:
            continue
        last = parse_anchor(d.until_anchor) or first
        if (start is None or last >= start) and (end is None or first <= end):
            kept.append(d)
    return kept


def deepest_fitting(
    digests: Sequence[Digest], limit: int, *, highest: int | None = None
) -> list[Digest]:
    """One level of each conversation's notes, together shortened by a listing
    of *limit* by no more than :data:`STRETCH` where the levels allow.

    Every conversation starts at its notes on turns, and the one taking the
    most room moves up a level until the whole fits or none can move, so a
    long conversation is condensed before a short one loses its detail and
    every conversation stays in the listing. No conversation moves above
    *highest*; the listing trims what that leaves over the limit.
    """
    levels: dict[str, dict[int, list[Digest]]] = {}
    for d in digests:
        levels.setdefault(d.conversation_id, {}).setdefault(d.level, []).append(d)
    chosen = {c: min(by_level) for c, by_level in levels.items()}

    def size(c: str) -> int:
        return _listing_size(levels[c][chosen[c]])

    while sum(map(size, levels)) > limit * STRETCH:
        movable = [
            c
            for c in levels
            if any(
                chosen[c] < x and (highest is None or x <= highest) for x in levels[c]
            )
        ]
        if not movable:
            break
        largest = max(movable, key=size)
        chosen[largest] = min(
            x
            for x in levels[largest]
            if chosen[largest] < x and (highest is None or x <= highest)
        )
    return [d for c in levels for d in levels[c][chosen[c]]]


#: Transcripts named in the line on turns that have no note yet.
_BEHIND_NAMED = 5


def _not_yet_noted(
    database_name: str | None, owner: Owner, digests: Sequence[Digest]
) -> str:
    """A line saying which turns *digests* do not reach; empty if there are none.

    Turns added to a transcript keep its notes until the build that follows, or
    until one succeeds, and the notes are read as covering all that was said.
    A transcript with no note at all is named too, or the line would read as
    the whole list of what is missing.
    """
    noted: dict[str, int] = {}
    for d in digests:
        noted[d.conversation_id] = max(d.last_turn, noted.get(d.conversation_id, -1))
    try:
        said = last_turns(database_name, owner=owner) if noted else {}
    except Exception:  # noqa: BLE001 - as the notes themselves
        logger.exception("Could not read how far %s goes", database_name)
        return ""
    behind = [c for c in sorted(said) if said[c] > noted.get(c, -1)]
    if not behind:
        return ""
    where = ", ".join(
        " ".join(
            ([f"in conversation {c}"] if len(said) > 1 or c not in noted else [])
            + ([f"after turn {noted[c]}"] if c in noted else [])
        )
        for c in behind[:_BEHIND_NAMED]
    )
    if len(behind) > _BEHIND_NAMED:
        where += f" and in {len(behind) - _BEHIND_NAMED} more"
    return (
        f"\n\n[No notes are written yet on the turns {where}. Search for those "
        "with purpose=conversation.]"
    )


def _out_of_range(digests: Sequence[Digest], start: str, end: str) -> str:
    days = sorted(
        day for d in digests if (day := parse_anchor(d.time_anchor)) is not None
    )
    asked = f"from {start or 'the start'} through {end or 'the end'}"
    if not days:
        return f"No notes are dated {asked}: the notes carry no dates."
    return (
        f"No notes are dated {asked}; the notes run from {days[0].isoformat()} "
        f"to {days[-1].isoformat()}. Check the year, or call again without dates."
    )


def digest_listing(
    database_name: str | None,
    limit: int,
    *,
    owner: Owner,
    start: str = "",
    end: str = "",
) -> str:
    """:func:`fetch_digests` as one tool observation; empty on a failed read.

    *database_name* of ``None`` lists every memory, as :func:`fetch_digests`
    reads it. *start* and *end* are the days the model asked for, either may be blank;
    an unreadable one comes back as an error to restate rather than as every
    note, which would read as an answer to the range. Of the notes in range,
    the listing holds the most detailed level that fits it: :func:`deepest_fitting`.
    Turns the notes do not reach yet are named at its end.
    """
    start, end = (start or "").strip(), (end or "").strip()
    bounds = {"start": start, "end": end}
    days: dict[str, date | None] = {}
    for name, value in bounds.items():
        days[name] = parse_anchor(value) if value else None
        if value and days[name] is None:
            return f"Error: {name} must be one day, written YYYY-MM-DD, got {value!r}."
    if days["start"] and days["end"] and days["start"] > days["end"]:
        return f"Error: start {start} is after end {end}; swap them."
    try:
        digests = fetch_digests(database_name, owner=owner)
    except Exception:  # noqa: BLE001 - notes are never worth an episode
        logger.exception("Could not read the notes for %s", database_name)
        digests = []
    behind = _not_yet_noted(database_name, owner, digests)
    if len(behind) > limit // 2:
        # The notes matter more than where they stop.
        behind = ""
    limit -= len(behind)
    if digests and (start or end):
        chosen = within(digests, days["start"], days["end"])
        if not chosen:
            return _out_of_range(digests, start, end) + behind
        digests = chosen
        # Asked for a note's dates, the model is opening it: give the level
        # under it, trimmed, rather than the note it already has.
        highest = max(0, max(d.level for d in chosen) - 1)
        listed = deepest_fitting(digests, limit, highest=highest)
        return format_digests(listed, limit) + behind
    return format_digests(deepest_fitting(digests, limit), limit) + behind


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
