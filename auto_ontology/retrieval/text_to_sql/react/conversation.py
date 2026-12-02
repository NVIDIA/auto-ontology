# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``retrieve(purpose="conversation")``: what was said about this before.

A third source, beside the data and the catalog. The catalog says what the
database holds and SQL says what is in it; neither records that someone asked
for the rate limit to be raised, or that a number was revised, or which of two
contradictory statements came later. That is in the transcripts, and
:mod:`auto_ontology.retrieval.conversation` already searches them.

Same shape as :mod:`~auto_ontology.retrieval.text_to_sql.react.information`:
one search, rendered as itself rather than as tables to query.

What comes back is in two parts, and the order matters. The *note* is the
semantic layer's prose: which statements still hold, which were superseded,
what was asked for. It leads, because a reader that meets the raw turns first
has formed an answer before it learns that half of them were revised. The turns
follow as the evidence behind it.
"""

from __future__ import annotations

import html

from auto_ontology.retrieval.conversation import TurnHit, search_semantic
from auto_ontology.retrieval.conversation.cutoff import (
    filter_turns_by_cutoff,
    parse_recorded_cutoff,
)
from auto_ontology.retrieval.text_to_sql.react import config
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
from auto_ontology.retrieval.text_to_sql.react.information import _clip, _cut, _fit

#: Turns shown in full; the rest get one line.
#:
#: The same two tiers ``information`` uses for terms, and here it is the
#: difference between working and not. One conversation turn is a question and
#: an answer, often a pasted code block, and a handful of them exceed
#: :func:`config.max_conversation_observation_chars` on their own -- the BEAM reader is
#: given 29,000 characters of them. Spending the whole observation budget on
#: this leaves no room for the tables a SQL answer still needs, on a question
#: that may turn out to need both.
_FULL_TURNS = 3

#: One turn's question and answer, each clipped to this, when shown in full.
_TURN_CHARS = 700

#: A turn reduced to one line.
_LINE_CHARS = 160


def _fence(tag: str, attributes: str, body: str, room: int | None = None) -> str:
    """*body* inside ``<tag>``, with any closing tag in it escaped.

    Retrieved text is stored user input and model-written prose; the system
    prompt says what is inside these tags is data, and an unescaped closing
    tag would let the rest of it read as something else.

    With *room*, the escaped body is cut so the whole block fits in it.
    Escaping lengthens the body, so cutting before it could still overflow,
    and a block cut later would lose its closing tag.
    """
    body = body.replace(f"</{tag}", f"<\\/{tag}")
    head, tail = f"<{tag}{attributes}>\n", f"\n</{tag}>"
    if room is not None and len(head) + len(body) + len(tail) > room:
        body = _cut(body, max(room - len(head) - len(tail), 1))
    return head + body + tail


def _turn_block(hit: TurnHit) -> str:
    """One turn in full: where it was said, what was asked, what was answered."""
    return _fence(
        "turn",
        _turn_attributes(hit),
        "\n".join(
            [
                f"ASKED: {_clip(hit.question, _TURN_CHARS)}",
                f"ANSWERED: {_clip(hit.answer, _TURN_CHARS)}",
            ]
        ),
    )


def _turn_line(hit: TurnHit) -> str:
    """One turn as a single line: enough to ask for it, not enough to answer."""
    return _fence(
        "turn",
        _turn_attributes(hit),
        f"ASKED: {_clip(hit.question, _LINE_CHARS)}",
    )


def _turn_attributes(hit: TurnHit) -> str:
    """The turn number and its transcript, with the session and date when the
    transcript had them.

    Session and turn numbers are kept because some questions are about the
    conversation rather than its subject -- when something was first raised,
    what came before what -- and those cannot be answered from the text alone.
    Turn numbers restart in every transcript, so without the transcript two
    turns from different ones can read as the same turn.
    """
    parts = [
        f' n="{hit.turn_index}"',
        f' conversation="{html.escape(str(hit.conversation_id), quote=True)}"',
    ]
    if hit.session_index is not None:
        parts.append(f' session="{hit.session_index}"')
    if hit.time_anchor:
        # Stored text, so escaped: a quote in it would close the attribute.
        parts.append(f' said_on="{html.escape(hit.time_anchor, quote=True)}"')
    return "".join(parts)


def conversation(ctx: ToolContext, query: str) -> str:
    """What past conversations on this database say about *query*.

    An empty *query* is an error rather than a listing. ``information`` lists
    every table for one because the set of tables is small, closed and useful
    on its own; the set of everything ever said is none of those.

    Sets ``ctx.conversation_retrieved`` once the search has returned, including
    when it found nothing: "nothing recorded" is an answer the search supports.
    A refused query or a missing database searched nothing and leaves it unset.
    """
    query = (query or "").strip()
    if not query:
        return "Error: say what to look for. A conversation search needs a query."
    if not ctx.database_name:
        return "No database selected, so there are no conversations to search."

    hits = search_semantic(query, database_name=ctx.database_name)
    ctx.conversation_retrieved = True

    # An explicit recorded-time cutoff ("using only entries recorded through
    # May 19") filters turns whose recording date is after the cutoff, so a
    # correction entered later cannot appear in an answer scoped to earlier
    # evidence. See issue #786.
    cutoff = parse_recorded_cutoff(query)
    turns = hits.turns
    cutoff_note = ""
    if cutoff.found and turns:
        assert cutoff.cutoff is not None
        turns, dropped, undated = filter_turns_by_cutoff(turns, cutoff.cutoff)
        parts = [f"Evidence cutoff: recorded on or before {cutoff.cutoff.isoformat()}."]
        if dropped:
            parts.append(f"{dropped} later turn(s) excluded.")
        if undated:
            parts.append(f"{undated} turn(s) have no recording date and were kept.")
        cutoff_note = " ".join(parts)
    elif cutoff.ambiguous:
        cutoff_note = (
            f"An evidence cutoff was requested ({cutoff.phrase!r}) but the "
            "date could not be parsed; all recorded turns are shown."
        )

    if not hits.note and not turns:
        return (
            f"Nothing was said about {query!r} in this database's past "
            "conversations. They may hold nothing on it, or none may be "
            "recorded; either way the answer is not here."
        )

    limit = config.max_conversation_observation_chars()
    blocks = []
    if cutoff_note:
        blocks.append(_fence("cutoff_note", "", cutoff_note, max(limit - 200, 1)))
    if hits.note:
        # Clear of the 120 _fit holds back for its own trailer, so the note is
        # never cut a second time -- once _fence has wrapped it, a cut there
        # takes the closing fence with it.
        room = max(limit - 200, 1)
        blocks.append(_fence("conversation_note", "", hits.note, room))
    for position, hit in enumerate(turns):
        blocks.append(_turn_block(hit) if position < _FULL_TURNS else _turn_line(hit))
    return _fit(blocks, "turns", "narrow the query to see them", "\n\n", limit)
