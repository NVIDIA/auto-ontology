# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Retrieval through a transcript's ontology rather than only its wording.

:func:`~auto_ontology.retrieval.conversation.search.search_turns` matches a
question against turn text. That works when the question reuses the
transcript's words and fails in two ways that the benchmark's hardest
abilities are made of:

**The answer is spread across turns that do not resemble the question.**
"How many days between obtaining the key and finishing the wireframes" shares
no vocabulary with either turn, and the two turns share none with each other.
A top-5 similarity search returns neither, or one of them.

**The matched turn is stale.** A quota stated in turn 12 and revised in turn 48
embed almost identically, so a search returns whichever is marginally closer
and the model answers confidently from it. Nothing in the turn says a revision
exists.

The route here goes the other way: the question matches *concepts* -- the
attributes extracted from the whole transcript -- and each attribute already
carries the turns that state it, found by a model that read the transcript
window by window rather than by a similarity that has to see the whole answer
in one chunk. The edges between the matched attributes then say how those
turns stand to one another, which is what :mod:`note` renders.

**Hybrid by default.** The attribute route is capped by construction: only
turns some attribute points at can ever be delivered, so an answer that rests
on a turn nothing was extracted from is unreachable through it. Vector search
has no such ceiling and no notion of staleness. Running both and taking the
union is strictly better than either -- the cost is context, not recall.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from itertools import zip_longest
from typing import Any

from auto_ontology.conversations.semantic import store as semantic_store
from auto_ontology.conversations.semantic.extract import STATEMENT_KINDS
from auto_ontology.conversations.semantic.note import note_text
from auto_ontology.conversations.semantic.paths import graph_text
from auto_ontology.conversations.store import (
    Owner,
    fetch_turns,
    owned_transcripts,
    turn_anchors,
)
from auto_ontology.dal.schema import CONVERSATION_NODE_SUBJECT
from auto_ontology.retrieval.conversation.cutoff import RecordedCutoff, recorded_by
from auto_ontology.retrieval.conversation.search import (
    OWNED_HEADROOM,
    TurnHit,
    memory_filter,
    owned_hits,
    search_turns,
)
from auto_ontology.utils.retriever import embed_query
from auto_ontology.vdb import (
    CONVERSATION_SEMANTIC_VDB_COLLECTION,
    ONE_HOP_PATH_VDB_COLLECTION,
    shared_vdb,
)

logger = logging.getLogger(__name__)

#: Extra rows to request so dropped subject nodes do not consume answer slots.
_SUBJECT_HEADROOM = 2

#: How many path rows to scan per group of budget. Groups are sparse near the
#: top -- ten groups cost thirteen rows on the question this was measured on --
#: but a transcript whose nearest relations all fan out widely could spend far
#: more, and an unfilled budget silently narrows the result. Ten rows a group
#: is slack enough to be unreachable in practice on the graphs seen so far and
#: still a bounded read.
_PATH_SCAN = 10

__all__ = ["SemanticHits", "search_semantic"]


@dataclass
class SemanticHits:
    """Turns to answer from, and what the ontology knows about them.

    *turns* is what to read, in transcript order. *note* is the prose block
    that goes in front of it. *nodes* and *edges* are the raw rows behind the
    note, kept so a caller can record what was available rather than only what
    was rendered -- the measurement needs that distinction and the prompt does
    not.

    *graph* is the same rows as *note*, rendered as paths rather than prose --
    the second of two ways to put the ontology in front of a model, and the
    cheaper one by an order of magnitude. Both are built because which one
    answers better is a question for measurement, not for argument.
    """

    turns: list[TurnHit] = field(default_factory=list)
    note: str = ""
    graph: str = ""
    nodes: list[dict[str, Any]] = field(default_factory=list)
    edges: list[dict[str, Any]] = field(default_factory=list)
    #: Ids of nodes that arrived only because a path they sit on matched.
    via_paths: list[str] = field(default_factory=list)
    #: ``(conversation_id, turn_index)`` of the turns in *turns* that something
    #: matched, best first.
    #:
    #: *turns* is ordered for reading and says nothing about how well any of it
    #: answers the question. A caller that can only afford to show some of the
    #: turns in full needs both orders: this one to choose which, the other to
    #: print them. Widened neighbours are absent -- a neighbour is context for
    #: a match, not a match.
    by_relevance: list[tuple[str, int]] = field(default_factory=list)
    #: Under a cutoff, the turns the matched nodes and edges cite that it
    #: excludes, and how many nodes and edges it took out of the note. The
    #: graph filter runs before any turn is fetched, so a caller counting what
    #: was left out cannot see these in *turns*.
    withheld_turns: list[tuple[str, int]] = field(default_factory=list)
    withheld_entries: int = 0

    @property
    def node_turns(self) -> int:
        """How many turns arrived through the node route alone."""
        return sum(1 for turn in self.turns if turn.distance is None)


def _query_vector(query: str) -> list[float] | None:
    return embed_query(query)


def _matched_ids(
    vector: list[float] | None,
    *,
    database_name: str | None,
    owned: set[tuple[str, str]] | None,
    top_k: int,
) -> list[str]:
    """Node ids matching *query*, nearest first, the subject excluded.

    Things and statements share one collection, so one search reaches both.
    They are resolved together and split by ``kinds`` downstream: the retriever
    does not need to know which it got, and a question that matched a thing
    wants that thing's statements anyway.

    The transcript's subject node is dropped. It matches broad questions
    strongly, because its description summarises the whole transcript and so
    overlaps anything asked about it, and it is the one node whose description a
    model can already infer from the turns it gets. Dropped here rather than in
    the query's ``where``: not every VDB backend filters on *extra* metadata,
    and over-fetching by the number we drop is cheap and backend-independent.

    ``top_k`` of zero turns the node route off, for measuring the path route on
    its own. Guarded here rather than left to the slice so the off-switch costs
    neither an embedding nor a query.
    """
    if top_k <= 0 or vector is None:
        return []

    wanted = top_k + _SUBJECT_HEADROOM
    hits = shared_vdb(CONVERSATION_SEMANTIC_VDB_COLLECTION).retrieval(
        [vector],
        top_k=wanted if owned is None else wanted * OWNED_HEADROOM,
        where=memory_filter(database_name),
    )
    found: list[str] = []
    for hit in owned_hits(hits[0] if hits else [], owned)[:wanted]:
        metadata = hit.get("metadata") or {}
        row_id = metadata.get("id")
        if not row_id or metadata.get("type") == CONVERSATION_NODE_SUBJECT:
            continue
        found.append(str(row_id))
    return found[:top_k]


def _matched_path_endpoints(
    vector: list[float] | None,
    *,
    database_name: str | None,
    owned: set[tuple[str, str]] | None,
    path_k: int,
) -> list[str]:
    """Node ids sitting on the paths that match *query*, nearest path first.

    A path vector carries both ends and the verb between them, so it matches a
    question that names the *relation* and neither endpoint -- "what is the
    project built with" shares no wording with either node's description. The
    endpoints are returned rather than the path itself because the edge is
    already in Postgres: putting both ends into the node set is enough for
    :func:`~auto_ontology.conversations.semantic.store.fetch_edges` to return
    that edge under its both-ends rule, and the path then arrives rendered
    alongside everything else rather than as a second kind of thing.

    Source before target, because the source of a ``supersedes`` is the current
    value and of a ``precedes`` the earlier event: when the node budget runs out
    mid-path, the half worth keeping is the first one.

    **The budget counts relations, not rows.** One node's ``has_component``
    fans out over every component it has, and each of those is a separate path
    carrying nearly the same text, so a flat top-*path_k* pays for the same
    relation several times: asked to list what came up about a feature, the ten
    nearest paths were six rows from two source nodes and introduced seven
    nodes. So hits are grouped by ``(source, role)`` -- one relation, all of its
    targets -- and *path_k* caps the groups while the scan runs deeper to fill
    them. On that question ten groups cost thirteen rows and introduced
    twenty-eight nodes, among them the one the answer needed, which the flat
    scan missed at rank thirty-five.

    Groups stay in nearest-first order, so the deeper rows widen the result
    without reordering it: a relation is placed by its closest path, and
    arriving later only means every nearer relation was already counted.
    """
    if path_k <= 0 or vector is None:
        return []

    scan = path_k * _PATH_SCAN
    hits = shared_vdb(ONE_HOP_PATH_VDB_COLLECTION).retrieval(
        [vector],
        top_k=scan if owned is None else scan * OWNED_HEADROOM,
        where=memory_filter(database_name),
    )
    # Insertion-ordered, so iterating the groups is still nearest-relation
    # first. Endpoints are collected per group rather than globally to keep a
    # group's own source ahead of its targets.
    groups: dict[tuple[str, str], list[str]] = {}
    for hit in owned_hits(hits[0] if hits else [], owned)[:scan]:
        metadata = hit.get("metadata") or {}
        source = metadata.get("source_id")
        target = metadata.get("target_id")
        if not source or not target:
            continue
        key = (str(source), str(metadata.get("role") or ""))
        if key not in groups:
            if len(groups) >= path_k:
                continue
            groups[key] = [str(source)]
        if str(target) not in groups[key]:
            groups[key].append(str(target))

    found: list[str] = []
    for endpoints in groups.values():
        for row_id in endpoints:
            if row_id not in found:
                found.append(row_id)
    return found


def search_semantic(
    query: str,
    *,
    database_name: str | None,
    owner: Owner,
    top_k: int = 5,
    widen: int = 0,
    node_k: int = 8,
    path_k: int = 10,
    node_turns: int = 10,
    hybrid: bool = True,
    cutoff: RecordedCutoff | None = None,
    bounds: Mapping[tuple[str, int], date | None] | None = None,
) -> SemanticHits:
    """Find turns for *query* through the ontology, optionally with vector hits.

    *cutoff* limits the graph to what had been said by then (see
    :func:`_within_cutoff`), before the note is rendered from it and before
    the nodes' turns are picked. *bounds* is the memory's
    :func:`~auto_ontology.retrieval.conversation.cutoff.recorded_by`, read
    here when not given; a caller searching more than once under one cutoff
    passes it to read the memory's dates once. The turns themselves are not filtered here:
    the vector route and widening add turns of their own, and the caller,
    which says how many it left out, filters all of them in one place.

    *node_k* is how many nodes the concept search returns and *path_k* how many
    edges the path search returns; the paths' endpoints join the node set, so a
    relation can be reached even when neither of its ends matched on its own.
    *node_turns* caps how many turns they contribute between them, taken from
    the nearest nodes first.

    The cap is not optional tidying. A node's turns are all evidence a model
    judged sufficient for it, so there is no principled place to stop within
    one node -- but eight nodes averaging three turns each is
    twenty-four turns, five times the paper's depth, and a reader given that
    much spends longer reasoning than an endpoint will wait. Measured: an
    uncapped hybrid search returned 16 turns and every question timed out at
    120 seconds.

    Zero turns off entirely, for a caller that means to answer from
    :attr:`SemanticHits.graph` alone.

    *hybrid* unions in
    :func:`~auto_ontology.retrieval.conversation.search.search_turns`. The
    vector hits keep their distances and the node-only turns arrive with
    ``distance`` of ``None``, so a caller can still tell which route delivered
    what.

    *database_name* of ``None`` searches every memory. Transcripts are then
    named as :func:`~auto_ontology.conversations.store.transcript_id` writes
    them, on the turns, the nodes and every key built from them, so turn 5 of
    two memories' ``notes`` stays two turns.

    Only *owner*'s transcripts are searched, on every route.

    Returns empty hits when the memory has no semantic layer, rather than
    raising: a transcript that was ingested but never had the semantic pass run
    is a normal state, and with *hybrid* on the vector route still answers.
    """
    stripped = query.strip()
    if not stripped:
        return SemanticHits()

    owned = owned_transcripts(owner, database_name)
    if owned is not None and not owned:
        return SemanticHits()

    # Embedded once for all three routes, and not at all when every one is off.
    wanted = node_k > 0 or path_k > 0 or (hybrid and top_k > 0)
    vector = _query_vector(stripped) if wanted else None

    # A missing collection is a memory without a semantic layer, not a failed
    # search: logged and treated as no match, so the turn route still answers.
    try:
        matched = _matched_ids(
            vector, database_name=database_name, owned=owned, top_k=node_k
        )
    except Exception:
        logger.warning(
            "Node search failed in %s -- continuing without it.",
            database_name,
            exc_info=True,
        )
        matched = []
    try:
        from_paths = _matched_path_endpoints(
            vector, database_name=database_name, owned=owned, path_k=path_k
        )
    except Exception:
        logger.warning(
            "Path search failed in %s -- continuing without it.",
            database_name,
            exc_info=True,
        )
        from_paths = []
    # Directly matched nodes first, then the ones a path dragged in. The order
    # is the order the prompt lists them in, and a node the question named
    # should be read before one that arrived because something it sits on was
    # named.
    ordered_ids = list(dict.fromkeys([*matched, *from_paths]))
    nodes = semantic_store.fetch_nodes(database_name, owner=owner, ids=ordered_ids)
    if not nodes:
        logger.debug(
            "No nodes matched %r in %s -- falling back to turn search.",
            stripped[:60],
            database_name,
        )

    rank = {row_id: position for position, row_id in enumerate(ordered_ids)}
    nodes.sort(key=lambda row: rank.get(str(row["id"]), len(rank)))
    via_paths = [row_id for row_id in from_paths if row_id not in set(matched)]
    if via_paths:
        logger.debug(
            "%d node(s) reached through a matching path rather than directly.",
            len(via_paths),
        )

    # Both layers at once. The knowledge edges say what the things are to each
    # other, the semantic edges say which of the statements still holds, and
    # answering a question usually needs both.
    edges = semantic_store.fetch_edges([str(row["id"]) for row in nodes])

    # One end retrieved, the other not: named in the note and nothing more. The
    # turn budget below is unaffected -- ``spans`` is built from *nodes*, so a
    # thing reached only by name contributes no turns and cannot crowd out one
    # that matched.
    half_edges = semantic_store.fetch_half_edges([str(row["id"]) for row in nodes])

    to_read = nodes
    withheld_turns: list[tuple[str, int]] = []
    withheld_entries = 0
    if cutoff is not None and nodes:
        if bounds is None:
            bounds = recorded_by(turn_anchors(database_name, owner=owner))
        to_read = _admitted_turns(nodes, bounds, cutoff)
        withheld_turns = _excluded_turns(nodes, edges, bounds, cutoff)
        entries = len(nodes) + len(edges)
        nodes, edges = _within_cutoff(nodes, edges, bounds, cutoff)
        withheld_entries = entries - len(nodes) - len(edges)
        # The far end of a half-edge was never retrieved, so nothing says when
        # it was said, and a name first mentioned after the cutoff would be
        # listed as known before it.
        half_edges = []

    picked = _node_turns(to_read, limit=node_turns)
    spans = [
        (conversation_id, max(0, index - widen), index + widen)
        for conversation_id, index in picked
    ]
    rows = fetch_turns(database_name, owner=owner, spans=spans) if spans else []

    turns: dict[tuple[str, int], TurnHit] = {
        (str(row["conversation_id"]), int(row["turn_index"])): TurnHit(
            conversation_id=str(row["conversation_id"]),
            turn_index=int(row["turn_index"]),
            session_index=row["session_index"],
            time_anchor=row["time_anchor"],
            question=row["question"] or "",
            answer=row["answer"] or "",
            distance=None,
        )
        for row in rows
    }

    if hybrid and vector is not None:
        for hit in search_turns(
            stripped,
            database_name=database_name,
            owner=owner,
            top_k=top_k,
            widen=widen,
            vector=vector,
        ):
            key = (hit.conversation_id, hit.turn_index)
            existing = turns.get(key)
            # A turn both routes found keeps its distance: it was matched, and
            # reporting it as a widened neighbour would understate the vector
            # route in the measurement.
            if existing is None or (
                existing.distance is None and hit.distance is not None
            ):
                turns[key] = hit

    ordered = sorted(turns.values(), key=lambda t: (t.conversation_id, t.turn_index))
    return SemanticHits(
        turns=ordered,
        by_relevance=_by_relevance(picked, turns),
        note=note_text(
            nodes,
            edges,
            half_edges=half_edges,
            session_index_by_turn=_sessions(database_name, owner) if nodes else None,
        ),
        graph=graph_text(nodes, edges),
        nodes=nodes,
        edges=edges,
        via_paths=via_paths,
        withheld_turns=withheld_turns,
        withheld_entries=withheld_entries,
    )


def _by_relevance(
    picked: list[tuple[str, int]], turns: dict[tuple[str, int], TurnHit]
) -> list[tuple[str, int]]:
    """The two routes' rankings merged into one, best first.

    Each route ranks its own: the node route by how near the attribute that
    cited the turn was, the vector route by the turn's own distance. There is
    no number that compares the two -- a cosine distance and a position in a
    breadth-first walk are not the same quantity -- so they are taken in turn
    rather than scored against each other, the node route first for the same
    reason its nodes are listed first.

    Turns the search widened into are left out. They were never matched by
    anything; they are here because a turn beside them was.
    """
    by_distance = sorted(
        (key for key, hit in turns.items() if hit.distance is not None),
        key=lambda key: turns[key].distance,  # type: ignore[arg-type,return-value]
    )
    order: list[tuple[str, int]] = []
    seen: set[tuple[str, int]] = set()
    for pair in zip_longest(picked, by_distance):
        for key in pair:
            if key is not None and key in turns and key not in seen:
                seen.add(key)
                order.append(key)
    return order


def _sessions(
    database_name: str | None, owner: Owner
) -> dict[tuple[str, int], int] | None:
    """The turn-to-sitting map the note renders from, or nothing on failure.

    One small query per retrieval, which is the price of not denormalising the
    sitting onto every node. Failure is swallowed: the sitting is context on a
    line that is already complete without it, and losing a whole answer over it
    would be the wrong trade.
    """
    try:
        return semantic_store.session_index_by_turn(database_name, owner=owner)
    except Exception:
        logger.exception(
            "Could not read the session layout of %s -- the note will not say "
            "which sitting a line came from.",
            database_name,
        )
        return None


def _admitted_turns(
    nodes: list[dict[str, Any]],
    bounds: Mapping[tuple[str, int], date | None],
    cutoff: RecordedCutoff,
) -> list[dict[str, Any]]:
    """*nodes* citing only their turns *cutoff* admits, in the same order.

    For picking turns to read, not for the note. A node :func:`_within_cutoff`
    drops or trims for its description still matched the question, and its
    early turns are raw text from before the cutoff.
    """
    trimmed = []
    for node in nodes:
        conversation_id = str(node.get("conversation_id") or "")
        turns = [
            index
            for index in node.get("turn_indexes") or []
            if cutoff.admits(bounds.get((conversation_id, int(index))))
        ]
        if turns:
            trimmed.append({**node, "turn_indexes": turns})
    return trimmed


def _excluded_turns(
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    bounds: Mapping[tuple[str, int], date | None],
    cutoff: RecordedCutoff,
) -> list[tuple[str, int]]:
    """The turns *nodes* and *edges* cite that *cutoff* excludes, once each."""
    conversation_of = {
        str(node["id"]): str(node.get("conversation_id") or "") for node in nodes
    }
    cited = {
        (str(node.get("conversation_id") or ""), int(index))
        for node in nodes
        for index in node.get("turn_indexes") or []
    } | {
        (conversation_of[source], int(index))
        for edge in edges
        if (source := str(edge.get("source_id"))) in conversation_of
        for index in edge.get("turn_indexes") or []
    }
    return sorted(key for key in cited if not cutoff.admits(bounds.get(key)))


def _within_cutoff(
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    bounds: Mapping[tuple[str, int], date | None],
    cutoff: RecordedCutoff,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The subgraph whose every source was recorded by *cutoff*.

    A node is kept whole when every turn it cites, and every turn its
    description's pieces were written from, is admitted. The pieces can rest
    on more than the citations: a piece carries every turn its window showed,
    so a node citing only March 15 can hold text written beside April 25.

    Otherwise, when its description records its sources, it is kept as it
    stood on the cutoff: its admitted turns, and only the pieces written from
    turns all of which are admitted, or just its name when none are. Its
    event date, quote and property value are dropped, because none records
    the turn it came from and any could be April's.

    Otherwise it is dropped. A statement is one
    claim whose value is its identity, not a summary that can be cut short,
    and a node built before descriptions recorded their sources is one text
    written from all its turns, so the April detail can sit under a March
    citation. The March turn is still read (see :func:`_admitted_turns`); the
    note just no longer summarises it.

    An edge needs both ends and at least one cited turn, every one admitted. A
    revision whose newer side was said after the cutoff had not happened by
    it, so the edge goes and the older side stays as a plain statement. Relate
    and derive cite their ends' turns; an edge citing none is one extraction
    could not attribute, and nothing then says when it was stated. An edge to
    a trimmed node renders that node as trimmed.

    *bounds* is the latest day each turn can have been said on (see
    :func:`~auto_ontology.retrieval.conversation.cutoff.recorded_by`), so a
    turn with no readable date is judged by the dated turns after it; one
    nothing bounds is not admitted, so a node citing it is dropped like a late
    one.
    """

    def admitted(conversation_id: str, index: Any) -> bool:
        return cutoff.admits(bounds.get((conversation_id, int(index))))

    def all_admitted(conversation_id: str, indexes: Any) -> bool:
        return all(admitted(conversation_id, index) for index in indexes or [])

    kept: list[dict[str, Any]] = []
    conversation_of: dict[str, str] = {}
    trimmed: dict[str, dict[str, Any]] = {}
    for node in nodes:
        conversation_id = str(node.get("conversation_id") or "")
        turns = node.get("turn_indexes") or []
        if not turns:
            continue
        sources = node.get("description_sources")
        if all_admitted(conversation_id, turns) and all(
            source.get("turn_indexes")
            and all_admitted(conversation_id, source["turn_indexes"])
            for source in sources or []
        ):
            kept.append(node)
        else:
            early = [index for index in turns if admitted(conversation_id, index)]
            if (
                sources is None
                or not early
                or any(kind in STATEMENT_KINDS for kind in node.get("kinds") or [])
            ):
                continue
            pieces = [
                source
                for source in sources
                if source.get("turn_indexes")
                and all_admitted(conversation_id, source["turn_indexes"])
            ]
            node = {
                **node,
                "turn_indexes": early,
                "description": " ".join(piece["text"] for piece in pieces) or None,
                "description_sources": pieces,
                "evidence": None,
                "occurred_on": None,
                "attribute_key": None,
                "value": None,
            }
            kept.append(node)
            trimmed[str(node["id"])] = node
        conversation_of[str(node["id"])] = conversation_id

    kept_edges = [
        _with_trimmed_ends(edge, trimmed)
        for edge in edges
        if (source := str(edge.get("source_id"))) in conversation_of
        and str(edge.get("target_id")) in conversation_of
        and edge.get("turn_indexes")
        and all_admitted(conversation_of[source], edge.get("turn_indexes"))
    ]
    return kept, kept_edges


def _with_trimmed_ends(
    edge: dict[str, Any], trimmed: Mapping[str, dict[str, Any]]
) -> dict[str, Any]:
    """*edge* with each end :func:`_within_cutoff` trimmed rendered as trimmed.

    The edge row carries copies of its ends' description, turns and date for
    the note's pair lines, and those copies are the untrimmed ones.
    """
    for side in ("source", "target"):
        node = trimmed.get(str(edge.get(f"{side}_id")))
        if node is not None:
            edge = {
                **edge,
                f"{side}_description": node["description"],
                f"{side}_turns": node["turn_indexes"],
                f"{side}_occurred_on": node["occurred_on"],
            }
    return edge


def _node_turns(
    attributes: list[dict[str, Any]], *, limit: int
) -> list[tuple[str, int]]:
    """The attributes' cited turns, capped, nearest attribute's first.

    Each cited turn on its own, rather than everything from an attribute's
    first to its last. An attribute about a quota can cite turns 12 and 48 --
    that is the point of it -- and one span across the pair would read all 37
    turns in between.

    *attributes* arrive ranked by question similarity, and the cap is applied
    across that order, so the turns kept are the nearest attributes' rather
    than the lowest-numbered. It is applied **breadth-first**: one turn from
    each attribute, then a second from each, and so on. Depth-first would spend
    the whole budget inside the first attribute, and the case this route exists
    for -- an interval between two events -- needs one turn from each of two
    attributes, not six from one.

    The order is kept rather than consumed: it is this route's ranking, and
    the only one it has. Nothing downstream can recover it, because a turn
    reached through a node carries no distance to be sorted by.
    """
    queues = [
        [
            (str(attribute["conversation_id"]), int(index))
            for index in sorted(attribute.get("turn_indexes") or [])
        ]
        for attribute in attributes
    ]
    picked: list[tuple[str, int]] = []
    seen: set[tuple[str, int]] = set()
    for depth in range(max((len(q) for q in queues), default=0)):
        for queue in queues:
            if depth >= len(queue) or len(picked) >= limit:
                continue
            key = queue[depth]
            if key in seen:
                continue
            seen.add(key)
            picked.append(key)
        if len(picked) >= limit:
            break

    return picked
