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

import hashlib
import html
import re
from collections.abc import Sequence
from dataclasses import replace
from datetime import date

from auto_ontology.conversations.store import (
    Memory,
    fetch_turns,
    memory_label,
    turn_anchors,
    turn_versions,
)
from auto_ontology.retrieval.conversation import SemanticHits, TurnHit, search_semantic
from auto_ontology.retrieval.conversation.cutoff import (
    RecordedCutoff,
    read_recorded,
    recorded_by,
)
from auto_ontology.retrieval.evidence import (
    READERS,
    Citations,
    Excerpt,
    Reference,
    resolve,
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


def _turn_read(hit: TurnHit, room: int | None) -> str:
    """One turn as it was stored, for a reader that asked for this one turn.

    Not :func:`_turn_block`, which is written for a search result: that clips
    each field to :data:`_TURN_CHARS` and folds the whitespace, because it is
    one of several turns sharing an observation and a pasted code block would
    take the whole of it. A named read is the opposite situation -- one turn,
    asked for by a reader that has already seen its question and wants the
    rest -- and clipping it to 700 characters would hide a sentence said late
    in a long answer, which is the failure the read exists to repair.

    Still bounded, by the same ceiling a conversation search has, since an
    observation that does not fit is not read either. ``_fence`` cuts at a
    line end when it has to, so what comes back is the start of the turn
    rather than its middle.
    """
    return _fence(
        "turn",
        _turn_attributes(hit),
        f"ASKED: {hit.question}\n\nANSWERED: {hit.answer}",
        room,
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


def _full_turns(hits: SemanticHits) -> set[tuple[str, int]]:
    """Which turns are worth their body: the best matches, then the earliest.

    Decided once, before anything is written, because the order the turns are
    written in has nothing to say about it. They arrive sorted by transcript
    position so that a reader meets a revision after the thing it revised;
    taking the first few of that for the full tier gave the bodies to the
    earliest turns and left the best match as a title, and a question whose
    answer was said late read as unanswerable while the sentence holding it
    sat one tier down.

    Matches first, then transcript order until the tier is full. A widened
    neighbour is not a match and is absent from ``by_relevance``, so a result
    of nine turns around one match would otherwise show one answer where
    three fit -- and the two spare places are better spent on neighbouring
    turns than left empty.

    Returned as a set rather than applied here, so that the count of what is
    left as a title is taken from the same decision that hid them.
    """
    chosen = list(hits.by_relevance[:_FULL_TURNS])
    for hit in hits.turns:
        if len(chosen) >= _FULL_TURNS:
            break
        key = (hit.conversation_id, hit.turn_index)
        if key not in chosen:
            chosen.append(key)
    return set(chosen)


def _cutoff_dates(
    ctx: ToolContext,
) -> tuple[dict[tuple[str, int], str | None], dict[tuple[str, int], date | None]]:
    """Refresh the dates; the user's cutoff is fixed but the turns are not."""
    ctx.recorded_anchors = turn_anchors(ctx.memory_scope, owner=ctx.memory_owner)
    ctx.recorded_bounds = recorded_by(ctx.recorded_anchors)
    return ctx.recorded_anchors, ctx.recorded_bounds


_CHANGED = "The conversation changed during this read. Search again before using it."


def _within_cutoff(
    hits: SemanticHits,
    cutoff: RecordedCutoff,
    anchors: dict[tuple[str, int], str | None],
    bounds: dict[tuple[str, int], date | None],
) -> tuple[SemanticHits, str]:
    """*hits* without the turns *cutoff* excludes, and a line saying so.

    *anchors* is every turn's stored date and *bounds* the latest day each
    can have been said on (see
    :func:`~auto_ontology.retrieval.conversation.cutoff.recorded_by`), so an
    undated turn followed by one dated in time is kept. One that nothing
    bounds in time is left out and counted apart from the later ones: nothing
    shows it was said in time, and the reader is told that rather than left to
    assume the turn was never there.

    Filtered after the search, so a limit can leave fewer turns than were
    asked for; the line says how many went, which is what tells the reader to
    search again rather than conclude nothing was said. The count includes
    the turns the graph filter withheld before any were fetched, each turn
    once however many routes reached it, and the graph entries it took out of
    the note.
    """
    kept: list[TurnHit] = []
    excluded = set(hits.withheld_turns)
    for hit in hits.turns:
        key = (hit.conversation_id, hit.turn_index)
        if cutoff.admits(bounds.get(key)):
            kept.append(hit)
        else:
            excluded.add(key)
    undated = sum(1 for key in excluded if read_recorded(anchors.get(key)) is None)
    later = len(excluded) - undated
    entries = hits.withheld_entries
    left_out = []
    if later:
        left_out.append(f"{later} turn{'s' if later != 1 else ''} recorded later")
    if undated:
        left_out.append(
            f"{undated} turn{'s' if undated != 1 else ''} with no recorded date"
        )
    if entries:
        left_out.append(f"{entries} graph entr{'ies' if entries != 1 else 'y'}")
    listed = ", ".join(left_out[:-1]) + " and " if len(left_out) > 1 else ""
    line = f"Limited to evidence {cutoff.phrase()}" + (
        f": {listed}{left_out[-1]} left out." if left_out else "."
    )
    keys = {(hit.conversation_id, hit.turn_index) for hit in kept}
    return (
        replace(
            hits,
            turns=kept,
            by_relevance=[key for key in hits.by_relevance if key in keys],
        ),
        line,
    )


def conversation(ctx: ToolContext, query: str) -> str:
    """What past conversations on this database say about *query*.

    An empty *query* is an error rather than a listing. ``information`` lists
    every table for one because the set of tables is small, closed and useful
    on its own; the set of everything ever said is none of those.

    With no database selected it searches every memory, and each transcript
    is named with the memory it is in; so too beside the Slack memory.

    Sets ``ctx.conversation_retrieved`` once the search has returned, including
    when it found nothing: "nothing recorded" is an answer the search supports.
    A refused query searched nothing and leaves it unset.
    """
    if ctx.memory_scope == "":
        return "No database selected, so there are no conversations to search."
    query = (query or "").strip()
    if not query:
        return "Error: say what to look for. A conversation search needs a query."

    if ctx.recorded_cutoff is None:
        hits = search_semantic(
            query,
            database_name=ctx.memory_scope,
            owner=ctx.memory_owner,
            cutoff=None,
        )
    else:
        before = turn_versions(ctx.memory_scope, owner=ctx.memory_owner)
        anchors, bounds = _cutoff_dates(ctx)
        hits = search_semantic(
            query,
            database_name=ctx.memory_scope,
            owner=ctx.memory_owner,
            cutoff=ctx.recorded_cutoff,
            bounds=bounds,
        )
        if before != turn_versions(ctx.memory_scope, owner=ctx.memory_owner):
            return _CHANGED
    ctx.conversation_retrieved = True
    limited = ""
    if ctx.recorded_cutoff is not None:
        hits, limited = _within_cutoff(hits, ctx.recorded_cutoff, anchors, bounds)
    if not hits.note and not hits.turns:
        if isinstance(ctx.memory_scope, str):
            where = "this database's past conversations"
        elif ctx.memory_scope:
            where = "the past conversations of " + " and ".join(ctx.memory_scope)
        else:
            where = "any past conversation"
        nothing = (
            f"Nothing was said about {query!r} in {where}. They may hold "
            "nothing on it, or none may be recorded; either way the answer is "
            "not here."
        )
        return f"{limited}\n\n{nothing}" if limited else nothing

    limit = config.max_conversation_observation_chars()
    full = _full_turns(hits)
    # First, so the cut at the end never takes it: a reader that does not know
    # turns were withheld reads their absence as nothing having been said.
    blocks = [limited] if limited else []
    note = None
    if hits.note:
        # Clear of the 120 _fit holds back for its own trailer, so the note is
        # never cut a second time -- once _fence has wrapped it, a cut there
        # takes the closing fence with it.
        room = max(limit - 200 - len(limited), 1)
        note = _fence("conversation_note", "", hits.note, room)
        blocks.append(note)
    # Said here, not only in the tool's description, because the description
    # is read once and far from the moment it matters. Ahead of the turns
    # rather than after them: _fit drops from the end, so a trailer would go
    # missing on exactly the long results that have the most to read. No
    # transcript name is quoted into it -- those are stored text, and a line
    # the model reads as an instruction is the wrong place to interpolate any.
    if hidden := len(hits.turns) - len(full):
        blocks.append(
            f"{hidden} of the turns below are shown by "
            "question alone. read_turn, with the conversation and n from one "
            "of their tags, reads that turn's answer."
        )
    for hit in hits.turns:
        whole = (hit.conversation_id, hit.turn_index) in full
        blocks.append(_turn_block(hit) if whole else _turn_line(hit))
    rendered = _fit(blocks, "turns", "narrow the query to see them", "\n\n", limit)
    # Without the limit line, which _remember would otherwise take for the
    # first block and so never find the note leading the observation.
    read = rendered.removeprefix(f"{limited}\n\n") if limited else rendered
    _remember(
        ctx, hits, full, read, note, before if ctx.recorded_cutoff is not None else {}
    )
    return rendered


def _remember(
    ctx: ToolContext,
    hits: SemanticHits,
    full: set[tuple[str, int]],
    rendered: str,
    note: str | None,
    versions: dict[tuple[str, int], tuple[str, str]],
) -> None:
    """Record what this search put in front of the model, and how much of it.

    Read back off the rendered text rather than off the decisions above it,
    because the two disagree: ``_fit`` drops the turns that would not fit the
    observation and cuts the last one it keeps. A turn counted here that the
    model never saw is a turn an answer could rest on with the words for it
    never having been shown, which is the thing this is recorded against.

    Hence two memberships. A turn whose opening tag survived was named, and
    is something the model may ask to read. A turn whose whole block survived
    was read, and is something an answer may rest on. A turn cut halfway is
    the first and not the second: what is missing from it is exactly the part
    that was not shown.

    The note is recorded too, as its own kind, so that an answer taken from
    it has something true to cite. So are the turns its lines name: a line
    states what was said and ends ``(turn 33)``, and an answer resting on
    that line and citing turn 33 is citing where the fact it was shown came
    from, which is support of a kind a bare question line is not.

    *note* is the note block as rendered, or ``None`` when there was none. It
    is matched as the observation's first block, never searched for by its
    tag: a stored turn can contain ``<conversation_note>`` too, and ``_fence``
    escapes only the closing tag of the block it wraps.
    """
    if note is not None and rendered.startswith(note):
        # Both sets, unlike a turn: the note has no title tier to be named by
        # without being read. A note the room cut short still counts as read,
        # because what the model has of it is the opening of real prose and
        # not a heading that stands for prose it was never given.
        reference = Reference(NOTE, memory_label(ctx.memory_scope), "")
        ctx.shown.add(reference)
        ctx.received.add(reference)
        noted = _noted(hits, note)
        ctx.noted |= noted
        if ctx.recorded_cutoff is not None:
            ctx.note_within_cutoff = True
            for ref in noted:
                version = versions.get((ref.source_id, int(ref.locator)))
                if version is not None:
                    ctx.noted_versions[ref] = version
    for hit in hits.turns:
        if f"<turn{_turn_attributes(hit)}>" not in rendered:
            continue
        reference = Reference(TURNS, hit.conversation_id, str(hit.turn_index))
        ctx.shown.add(reference)
        whole = (hit.conversation_id, hit.turn_index) in full
        if whole and _turn_block(hit) in rendered:
            _receive_turn(ctx, reference, _turn_block(hit), search=True)


#: How a note line names the turns it was taken from: ``(turn 33)`` or
#: ``(turns 82, 127)``.
_NOTE_TURNS = re.compile(r"\(turns? (\d+(?:, \d+)*)\)")


def _noted(hits: SemanticHits, note: str) -> set[Reference]:
    """The turns the rendered *note* block names, as references.

    Read off what survived rendering, like the rest of :func:`_remember`: a
    line the room cut is one the model never saw. A note line names its turns
    by number alone, and numbers restart in every transcript, so they are
    only placed when every node behind the note is from one transcript;
    across several, nothing is noted and those citations stay unread.
    """
    transcripts = {
        str(node["conversation_id"])
        for node in hits.nodes
        if node.get("conversation_id") is not None
    }
    if len(transcripts) != 1:
        return set()
    (transcript,) = transcripts
    return {
        Reference(TURNS, transcript, number)
        for group in _NOTE_TURNS.findall(note)
        for number in group.split(", ")
    }


#: The kind of source a conversation turn is, in an evidence reference.
TURNS = "conversation"

#: The kind of source the semantic layer's note is.
#:
#: Evidence in its own right, and the reason a citation check cannot simply
#: demand a turn: the note is what says a number was revised or which of two
#: statements came later, and an answer resting on it names no turn at all.
#: It has no reader, so it cannot be reopened -- it is written per search
#: from the graph rather than stored -- and the empty locator says as much.
#: What a citation of it claims is that a note was put in front of the model
#: this episode, which is the whole of what can be checked about it.
NOTE = "conversation_note"


def _stored_turn(
    reference: Reference, scope: Memory, owner: str | None
) -> Excerpt | None:
    """Read one stored turn for the shared evidence path.

    Registered under :data:`TURNS`, so that opening a turn and opening a
    passage of a document are the same call with a different *kind*. The
    locator is the turn number as text, which only this function knows how to
    read: :func:`~auto_ontology.retrieval.evidence.resolve` passes it through.

    A reference that names a *revision* is refused. Transcript turns are
    written once and have none, so a revision here is a reference from
    somewhere this is not -- and answering it with the only turn there is
    would be citing content the reference did not name.
    """
    if reference.revision is not None:
        return None
    try:
        index = int(reference.locator)
    except (TypeError, ValueError):
        return None

    # Scoped to the episode's memory by *scope* and to one transcript by the
    # source id. Turn numbers restart in every transcript, so without the
    # second a number alone would reach into any of them. With no scope the
    # source id carries the memory too, as a search across memories named it.
    # And to *owner*'s transcripts, so a name another user's search returned
    # reads nothing.
    rows = fetch_turns(scope, owner=owner, spans=[(reference.source_id, index, index)])
    if not rows:
        return None

    hit = _turn_hit(rows[0])
    room = config.max_conversation_observation_chars()
    whole = _turn_read(hit, None)
    said_on = f", said {hit.time_anchor}" if hit.time_anchor else ""
    return Excerpt(
        label=f"turn {hit.turn_index} of {hit.conversation_id}{said_on}",
        text=_turn_read(hit, room),
        truncated=len(whole) > room,
    )


def _turn_hit(row: dict) -> TurnHit:
    return TurnHit(
        conversation_id=str(row["conversation_id"]),
        turn_index=int(row["turn_index"]),
        session_index=row["session_index"],
        time_anchor=row["time_anchor"],
        question=row["question"] or "",
        answer=row["answer"] or "",
        distance=None,
    )


READERS[TURNS] = _stored_turn


def _outside_cutoff(ctx: ToolContext, conversation_id: str, index: int) -> str | None:
    """Why the episode's cutoff excludes this turn, or ``None`` when it does not.

    The same judgment a search makes (see :func:`_within_cutoff`), so a turn a
    search left out cannot come back by name -- nor one a search showed before
    the cutoff was stated.
    """
    cutoff = ctx.recorded_cutoff
    if cutoff is None:
        return None
    anchors, bounds = ctx.recorded_anchors, ctx.recorded_bounds
    key = (str(conversation_id), int(index))
    if cutoff.admits(bounds.get(key)):
        return None
    said_on = anchors.get(key)
    when = (
        f"was recorded on {said_on}"
        if read_recorded(said_on) is not None
        else "has no recorded date that places it inside it"
    )
    return f"turn {index} of {conversation_id} {when}"


def read_turn(ctx: ToolContext, conversation: str, turn: int) -> str:
    """One turn in full, named rather than searched for.

    The search shows three turns with their answers and the rest by question
    alone, and the budget is the reason: a turn averages some 4,700 characters
    and a dozen of them would be the whole observation. A model that can read
    the one it means afterwards loses nothing to that -- it has the turn's
    identity from the tag it was shown, so this is a lookup, with no embedding
    and no second search to return something other than what was asked for.

    What comes back is the turn as it was stored, not the search's clipped
    form of it: see :func:`_turn_read`.

    Sets ``ctx.conversation_retrieved``, as the search does, but only when a
    turn came back, and adds the turn to ``ctx.received`` when it came back
    whole: this is the one place a turn the search showed by its question
    alone becomes something an answer may rest on. A turn too long for the
    observation is only shown, like a search's turn cut halfway. A read that
    found nothing is not evidence of anything, and joins neither.
    """
    if ctx.memory_scope == "":
        return "No database selected, so there are no conversations to read."
    try:
        index = int(turn)
    except (TypeError, ValueError):
        return f"Error: turn is a turn number, and {turn!r} is not one."

    if ctx.recorded_cutoff is not None:
        before = turn_versions(ctx.memory_scope, owner=ctx.memory_owner)
        _cutoff_dates(ctx)
    if (outside := _outside_cutoff(ctx, str(conversation), index)) is not None:
        limit = ctx.recorded_cutoff.phrase()  # type: ignore[union-attr]
        return (
            f"Not read: this question is limited to evidence {limit}, and "
            f"{outside}, so it is not evidence here."
        )
    reference = Reference(TURNS, str(conversation), str(index))
    excerpt = resolve(reference, ctx.memory_scope, ctx.memory_owner)
    if ctx.recorded_cutoff is not None and before != turn_versions(
        ctx.memory_scope, owner=ctx.memory_owner
    ):
        return _CHANGED
    if excerpt is None:
        return (
            f"No turn {index} in {str(conversation)[:_LINE_CHARS]!r}. The "
            "conversation and n attributes of a turn a search returned name "
            "one that can be read."
        )

    if ctx.recorded_cutoff is not None:
        # This limit now admitted evidence, even if its first search was empty.
        ctx.cutoff_can_change = False
        ctx.cutoff_admits_nothing = ""
    ctx.conversation_retrieved = True
    # The same rule as a search's: a turn cut short is shown, not received,
    # since what is missing from it is the part the model never saw.
    ctx.shown.add(reference)
    if not excerpt.truncated:
        _receive_turn(ctx, reference, excerpt.text)
    return excerpt.text


#: What the model writes to cite the conversation note.
NOTE_CITATION = "note"

#: What separates a transcript from a turn number in a cited turn.
#:
#: The same two things ``read_turn`` takes, written as one string because a
#: citation is a list of them and a list of pairs is a shape models get wrong
#: far more often than they mistype a separator.
_CITATION_SEPARATOR = "#"


def _cited_reference(ctx: ToolContext, text: str) -> Reference | None:
    """The reference a citation names, or ``None`` when it names nothing.

    Unparsable and unknown are deliberately one answer. A citation that is
    not a turn and not the note cites something this episode cannot have
    shown, whether it is a typo, a hallucinated transcript or prose where an
    identifier belongs, and in every case the answer leans on nothing.
    """
    text = (text or "").strip()
    if text.lower() == NOTE_CITATION:
        return Reference(NOTE, memory_label(ctx.memory_scope), "")
    source, separator, number = text.rpartition(_CITATION_SEPARATOR)
    if not separator or not source:
        return None
    try:
        return Reference(TURNS, source, str(int(number)))
    except ValueError:
        return None


def citations(ctx: ToolContext, cited: Sequence[str] | str | None) -> Citations:
    """A submission's citations, sorted by what the episode actually showed.

    Checked, not enforced: see :func:`config.citations_recorded`. Every entry
    lands in exactly one group, so the record reads back against the answer
    without the reader having to repeat this work.

    *cited* is the model's tool argument as sent. A lone string is taken as
    one citation rather than iterated, which would cite its characters.
    """
    if isinstance(cited, str):
        cited = [cited]
    cited = [str(text) for text in cited or ()]
    read: list[str] = []
    noted: list[str] = []
    unread: list[str] = []
    unseen: list[str] = []
    for text in cited or ():
        reference = _cited_reference(ctx, text)
        if reference is not None and reference in ctx.received:
            read.append(text)
        elif reference is not None and reference in ctx.noted:
            noted.append(text)
        elif reference is not None and reference in ctx.shown:
            unread.append(text)
        else:
            unseen.append(text)
    return Citations(
        tuple(cited or ()),
        tuple(read),
        tuple(unread),
        tuple(unseen),
        tuple(noted),
    )


def _receive_turn(
    ctx: ToolContext, reference: Reference, text: str, *, search: bool = False
) -> None:
    # Remember the dated turn content, not a durable revision or permission.
    ctx.received.add(reference)
    ctx.read_fingerprints[reference] = (search, hashlib.sha256(text.encode()).digest())


def _changed_reads(ctx: ToolContext, cited: Sequence[str]) -> set[Reference]:
    """Compare only cited reads, including those made before a limit was set."""
    refs = {
        ref
        for text in cited
        if (ref := _cited_reference(ctx, text)) is not None
        and ref in ctx.read_fingerprints
    }
    if not refs:
        return set()
    rows = fetch_turns(
        ctx.memory_scope,
        owner=ctx.memory_owner,
        spans=[(ref.source_id, int(ref.locator), int(ref.locator)) for ref in refs],
    )
    changed = refs.copy()
    for row in rows:
        hit = _turn_hit(row)
        ref = Reference(TURNS, hit.conversation_id, str(hit.turn_index))
        if ref not in changed:
            continue
        search, digest = ctx.read_fingerprints[ref]
        rendered = _turn_block(hit) if search else _turn_read(hit, None)
        if digest == hashlib.sha256(rendered.encode()).digest():
            changed.discard(ref)
    return changed


def cutoff_refusal(ctx: ToolContext) -> str | None:
    """Why ``submit`` refuses citations outside the cutoff; ``None`` to accept.

    Once, and not on the last answer attempt, as :func:`unread_refusal` is: a
    model that cites the turn again has been told, and a refusal it cannot
    answer would cost the answer. Not behind a flag, unlike that one -- the
    limit is the user's, not a measurement's.

    This catches what the search could not: a turn shown by a search made
    before the limit was stated, and cited from that. The note likewise, when
    every note shown came before the limit; one shown within it was filtered
    and stays citable.
    """
    record = ctx.citations
    if ctx.recorded_cutoff is None or record is None:
        return None
    # A prior warning or a final attempt may bypass the date warning, but
    # must not let a replacement inherit a read of the old turn.
    before = turn_versions(ctx.memory_scope, owner=ctx.memory_owner)
    _cutoff_dates(ctx)
    changed = _changed_reads(ctx, record.cited)
    if before != turn_versions(ctx.memory_scope, owner=ctx.memory_owner):
        return _CHANGED
    # An unbounded note may cite a turn that has since been replaced. Only
    # trust its turn locator after a bounded search saw that same row, or
    # after a direct read (which then takes precedence over the note).
    for text in record.noted:
        ref = _cited_reference(ctx, text)
        if ref is None or ref.kind != TURNS:
            continue
        version = before.get((ref.source_id, int(ref.locator)))
        if version is None or ctx.noted_versions.get(ref) != version:
            return "Not accepted. Read the cited turn within the date limit or remove its citation."
    if changed:
        ctx.received.difference_update(changed)
        ctx.citations = citations(ctx, record.cited)
        return (
            "Not accepted. A cited turn changed or became unavailable. "
            "Read it again or remove its citation."
        )
    if ctx.cutoff_refused or ctx.last_answer_attempt:
        return None
    outside: list[str] = []
    reasons: list[str] = []
    for text in record.cited:
        reference = _cited_reference(ctx, text)
        if reference is None:
            continue
        if reference.kind == NOTE:
            if reference in ctx.shown and not ctx.note_within_cutoff:
                outside.append(text)
                reasons.append(
                    "the note you cite came from a search made before the "
                    "limit and may hold later turns; search again to get one "
                    "within it"
                )
            continue
        if reference.kind != TURNS:
            continue
        reason = _outside_cutoff(ctx, reference.source_id, int(reference.locator))
        if reason:
            outside.append(text)
            reasons.append(reason)
    if not outside:
        return None
    ctx.cutoff_refused = tuple(outside)
    return (
        f"Not accepted. This question is limited to evidence "
        f"{ctx.recorded_cutoff.phrase()}, and {'; '.join(reasons)}. Answer "
        "without them, take them out of cited, then submit again."
    )


def unread_refusal(ctx: ToolContext) -> str | None:
    """Why ``submit`` refuses the citations just recorded; ``None`` to accept.

    Under :func:`config.citations_read_first`, the first submission that
    cites turns nothing shown supports -- neither read nor noted -- is
    refused, naming them; any later one is accepted. The note is never named:
    it has no rest to read, and when it was not shown there is nothing
    ``read_turn`` could open for it. On the last answer attempt there is no
    turn left to read in.

    A citation of nothing the episode showed -- a typo, an invented
    transcript, an attribute name where its value belongs -- is told the
    format instead: ``read_turn`` cannot open what it names.
    """
    record = ctx.citations
    if (
        not config.citations_read_first()
        or record is None
        or ctx.unread_refused
        or ctx.last_answer_attempt
    ):
        return None
    unopened = tuple(
        text
        for text in record.unread + record.unseen
        if text.strip().lower() != NOTE_CITATION
    )
    if not unopened:
        return None
    ctx.unread_refused = unopened
    previewed = [text for text in unopened if text in record.unread]
    unshown = [text for text in unopened if text not in record.unread]
    reasons = []
    if previewed:
        reasons.append(
            f"You cite {', '.join(previewed)} without having read the whole "
            "turn. Read each with read_turn, or take it out of cited"
        )
    if unshown:
        reasons.append(
            f"{', '.join(repr(text) for text in unshown)} names no turn you "
            "were shown: a turn is cited as the conversation value of its tag, "
            "#, and its n, as in 7#29, and the conversation note as note. "
            "Correct it or take it out of cited"
        )
    return f"Not accepted. {'. '.join(reasons)}, then submit again."
