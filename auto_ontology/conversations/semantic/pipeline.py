# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Populate one transcript's graph, end to end.

Runs after ingest, against the turns already in the store, and builds the two
layers in order:

1. read the transcript and window it,
2. extract nodes and ``knowledge`` edges,
3. collapse things the transcript named more than one way,
4. decide what each statement is about, choosing from the things now that they
   are all known, and write both, replacing whatever the last run left,
5. settle the property keys, so one measurement named two ways is one property,
   then derive the ``semantic`` edges that follow from the rows -- revised
   values, dated events,
6. adjudicate the semantic edges that need reading -- ``refines``, and
   disagreements spanning different properties,
7. embed the nodes into ``vdb.conversation_semantic``.

The order is not arbitrary. The semantic layer sits on top of the knowledge
layer by construction: both derivation and adjudication need the row ids, so
neither can run before the write. The embed goes last because it is the only
step recoverable on its own -- a missing vector can be backfilled from the
stored rows, while a missing node means re-reading the transcript through the
model.
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from auto_ontology.conversations.semantic import store as semantic_store
from auto_ontology.conversations.semantic.audit import (
    check_subjects,
    resolve_mutual,
    review_merges,
)
from auto_ontology.conversations.semantic.consolidate import consolidate_graph
from auto_ontology.conversations.semantic.derive import derive_edges
from auto_ontology.conversations.semantic.extract import (
    GraphDraft,
    NodeDraft,
    extract_graph,
    node_text,
    normalise_name,
)
from auto_ontology.conversations.semantic.keys import reconcile_keys
from auto_ontology.conversations.semantic.relate import relate_nodes
from auto_ontology.conversations.semantic.subject_agent import assign_subjects_agentic
from auto_ontology.conversations.semantic.subjects import assign_subjects
from auto_ontology.dal.schema import CONVERSATION_NODE_KINDS
from auto_ontology.conversations.semantic.windows import (
    WINDOW_CHARS,
    Window,
    build_windows,
)
from auto_ontology.conversations.store import EVERYONE, fetch_turns
from auto_ontology.dal.conversation_uploads import BuildSupersededError
from auto_ontology.dal.session import write_transaction

logger = logging.getLogger(__name__)

__all__ = [
    "BuildSupersededError",
    "GraphResult",
    "populate_conversation_graph",
    "relate_conversation",
]


#: Asked before each write: ``False`` once the build is no longer the caller's.
StillOurs = Callable[[], bool]


@contextmanager
def _held(still_ours: StillOurs | None, conversation_id: str) -> Iterator[None]:
    """A transaction that asks *still_ours* before the writes inside it.

    The answer holds until the block ends: the transaction keeps the claim
    locked, so it cannot move while the writes run -- the vector store's
    included, though they are on connections of their own.

    No transaction without anyone to ask: the writes are as they were.
    """
    if still_ours is None:
        yield
        return
    with write_transaction():
        if not still_ours():
            raise BuildSupersededError(
                f"The build of conversation {conversation_id!r} was taken over, "
                "deleted or reset while it ran; it stopped before writing more."
            )
        yield


@dataclass(frozen=True)
class GraphResult:
    """What one transcript's pass produced."""

    conversation_id: str
    nodes: int
    things: int
    statements: int
    knowledge_edges: int
    derived_edges: int
    semantic_edges: int
    vectors: int
    paths: int
    seconds: float
    #: The vector writes that failed -- ``"node vectors"``, ``"path vectors"``.
    #: The graph is committed either way; what is missing is a search route.
    index_failed: tuple[str, ...] = ()


class _Ledger:
    """One line per stage, in one wording, plus a table at the end.

    Every stage already logs something, but each in its own words and its own
    units -- "Detached 3 citation(s)", "Built 2 denial statement(s) of 4",
    "Capping 900 candidate pair(s)" -- so a run's output says plenty and
    answers nothing about where the graph grew or shrank. This says, for each
    stage, what it did to the two counts that matter and what it found wrong,
    which is the question anyone reading a log of this pipeline has.

    Deltas rather than totals, because a stage that changes nothing should be
    visibly a no-op: ``nodes +0`` after a pass that was meant to merge is the
    cheapest bug report this pipeline produces.
    """

    def __init__(self, conversation_id: str) -> None:
        self._conversation_id = conversation_id
        self._nodes = 0
        self._edges = 0
        self._rows: list[tuple[str, int, int, int, int, str]] = []

    def note(self, stage: str, graph: Any, *, found: str = "") -> None:
        """Record what *stage* left behind, against what it was handed."""
        nodes, edges = len(graph.nodes), len(graph.edges)
        self.record(
            stage,
            nodes=nodes - self._nodes,
            edges=edges - self._edges,
            found=found,
        )
        self._nodes, self._edges = nodes, edges

    def record(
        self, stage: str, *, nodes: int = 0, edges: int = 0, found: str = ""
    ) -> None:
        """Record a stage that does not work on the draft graph.

        Separate from :meth:`note` because after the write there is no draft to
        measure: derivation and adjudication add edges to the store, and the
        caller knows the count that :meth:`note` would have to guess.
        """
        self._rows.append((stage, nodes, edges, self._nodes, self._edges, found))
        logger.info(
            "[%s] %-14s nodes %+4d  edges %+4d%s",
            self._conversation_id,
            stage,
            nodes,
            edges,
            f"  | {found}" if found else "",
        )

    def summarise(self) -> None:
        """The whole run as one block, for a reader who scrolled past it."""
        logger.info("Conversation %s, stage by stage:", self._conversation_id)
        logger.info("  %-14s %6s %6s  %s", "stage", "nodes", "edges", "found")
        for stage, nodes, edges, _, _, found in self._rows:
            logger.info("  %-14s %+6d %+6d  %s", stage, nodes, edges, found or "-")


def _edge_statement(source: str, role: str, target: str) -> str:
    """A knowledge edge as a sentence, rendered once at write time.

    So that every reader of the row gets the same wording. The document
    pipeline learned this the expensive way, by having three callers render
    relations separately until one of them printed the role raw and told the
    model nothing.
    """
    return f"{source} {role.replace('_', ' ')} {target}"


def populate_conversation_graph(
    *,
    database_name: str,
    conversation_id: str,
    relate: bool = True,
    reset_vectors: bool = False,
    window_chars: int = WINDOW_CHARS,
    check_against_turns: bool | None = None,
    subject_agent: bool = False,
    still_ours: StillOurs | None = None,
    reuse_notes: bool = False,
) -> GraphResult:
    """Extract, relate, store and embed one transcript's graph.

    *relate* turns off the **adjudication** pass only. The derived semantic
    edges are free and always written: skipping them would leave a transcript
    whose revised values look like unrelated readings. Useful for getting the
    graph in place and measuring the node route before paying for ``refines``.

    *reset_vectors* clears this transcript's node and path vectors before
    writing; other transcripts sharing the ``database_name`` keep theirs. Off
    by default because the old graph's vectors are dropped by id anyway, and
    every vector is written under its own id, so a rebuild replaces rather
    than adds.

    *window_chars* is how much turn text one extraction call is shown. Pass 1
    for one turn per call, which is cognee's unit: a chunk there is a single
    user-assistant turn. The default packs several turns together, which on a
    BEAM transcript came out as one to four of them -- the turns are long.

    *check_against_turns* defaults to the ``conversation_verify_enabled`` feature flag, and
    an explicit ``True`` or ``False`` overrides it. That way an instance can
    turn the check on without a code change, while a caller measuring a graph
    pins what it wants and is unaffected by a row someone else toggled.

    It reads the extracted graph back against the turns it came from, and
    **changes the graph that is written**. Edges whose own turns contradict
    them are dropped, and merely uncited ones are reported and kept: a wrong
    edge asserts something the transcript does not say, while an uncited one is
    a defect in its attribution. A statement citing a turn that denies it keeps
    the statement -- removing it cannot add the one that is missing -- but a
    retraction node is built from the denying turn, and the denied citation is
    detached once another citation remains to carry the statement. Measured on
    one transcript: 15 edges of 179 dropped, 8 citations of 123 flagged. Checks
    the part of the graph no other pass examines -- everything else compares
    nodes.

    *subject_agent* lets the subject pass read turns it was not shown before
    answering, instead of deciding from the batch alone. For the statements
    whose subject is a thing introduced outside their batch -- twelve of them
    on one BEAM transcript, eleven already correct -- where the candidate
    arrives as a description rather than as the turns that state it. Off by
    default: it is several calls a batch against one, and the common case does
    not need them.

    *still_ours* is asked before every write, and raises
    :class:`BuildSupersededError` once it answers ``False``. A worker whose
    claim on the build lapsed cannot stop the thread running it, and without
    this the thread would write a graph and vectors over the ones of the build
    that replaced it. The graph's own writes ask inside their transaction, so
    the answer holds for those writes (see
    :func:`~auto_ontology.dal.conversation_uploads.holds_build`); the vector
    store is not transactional, and is asked just before.

    *reuse_notes* keeps the stored notes whose turns are unchanged, as
    :func:`~auto_ontology.conversations.semantic.digest.build_digests` does.
    The graph is extracted from every turn either way.
    """
    started = time.monotonic()
    if check_against_turns is None:
        from auto_ontology.infra.feature_flags import (
            CONVERSATION_VERIFY_ENABLED_KEY,
            is_flag_enabled,
        )

        check_against_turns = is_flag_enabled(CONVERSATION_VERIFY_ENABLED_KEY)
        logger.info(
            "Verification is %s by configuration.",
            "on" if check_against_turns else "off",
        )

    turns = fetch_turns(
        database_name, owner=EVERYONE, spans=[(conversation_id, 0, 10**9)]
    )
    if not turns:
        raise ValueError(
            f"conversation {conversation_id!r} has no turns in {database_name!r}: "
            "ingest it first"
        )

    windows = build_windows(turns, max_chars=window_chars)
    logger.info(
        "Conversation %s: %d turn(s) in %d window(s).",
        conversation_id,
        len(turns),
        len(windows),
    )

    ledger = _Ledger(conversation_id)
    texts = _turn_texts(windows)
    graph = extract_graph(windows)
    ledger.note("extract", graph, found=f"{len(windows)} window(s)")

    if check_against_turns:
        _verify_extraction(graph, texts, _turn_anchors(windows), ledger)
    _settle_names(graph, ledger, review=check_against_turns)
    _choose_subjects(
        graph, turns, ledger, agentic=subject_agent, check=check_against_turns
    )
    merged_keys = _reconcile_draft_keys(graph)
    ledger.note(
        "reconcile keys",
        graph,
        found=f"{merged_keys} key name(s) merged onto one quantity",
    )
    stored = _write_graph(
        graph,
        database_name=database_name,
        conversation_id=conversation_id,
        reset_vectors=reset_vectors,
        still_ours=still_ours,
    )
    statements = [row for row in stored if row["kinds"] != ["object"]]
    _attach_subjects(stored, statements)
    derived, semantic = _write_semantic_edges(
        statements,
        stored,
        texts,
        ledger,
        check=check_against_turns,
        relate=relate,
        still_ours=still_ours,
        conversation_id=conversation_id,
    )

    vectors = _embed(
        database_name=database_name,
        conversation_id=conversation_id,
        stored=stored,
        reset=reset_vectors,
        still_ours=still_ours,
    )
    paths = _embed_paths(
        database_name=database_name,
        conversation_id=conversation_id,
        reset=reset_vectors,
        still_ours=still_ours,
    )

    index_failed = tuple(
        name
        for name, written in (("node vectors", vectors), ("path vectors", paths))
        if written is None
    )
    vectors, paths = vectors or 0, paths or 0
    ledger.record(
        "embed",
        found=f"{vectors} node vector(s), {paths} path vector(s)"
        + (f"; {' and '.join(index_failed)} not written" if index_failed else ""),
    )
    _write_notes(database_name, conversation_id, ledger, still_ours, reuse_notes)
    ledger.summarise()

    elapsed = time.monotonic() - started
    things = len(stored) - len(statements)
    logger.info(
        "Conversation %s done: %d node(s) (%d thing, %d statement), "
        "%d knowledge edge(s), %d semantic edge(s), %d vector(s), %d path(s) "
        "in %.1fs.",
        conversation_id,
        len(stored),
        things,
        len(statements),
        len(graph.edges),
        semantic,
        vectors,
        paths,
        elapsed,
    )
    return GraphResult(
        conversation_id=conversation_id,
        nodes=len(stored),
        things=things,
        statements=len(statements),
        knowledge_edges=len(graph.edges),
        derived_edges=len(derived),
        semantic_edges=semantic,
        vectors=vectors,
        paths=paths,
        seconds=elapsed,
        index_failed=index_failed,
    )


def _write_notes(
    database_name: str,
    conversation_id: str,
    ledger: _Ledger,
    still_ours: StillOurs | None,
    reuse_notes: bool,
) -> None:
    """Write the transcript's dated notes, read by the agent's ``notes`` tool.

    Only while that tool is offered. A failure is logged rather than raised:
    the graph is committed, and the notes can be built again on their own
    with ``python -m auto_ontology.conversations.semantic.digest``.
    """
    from auto_ontology.conversations.semantic.digest import build_digests
    from auto_ontology.infra.feature_flags import is_conversation_briefing_enabled

    if not is_conversation_briefing_enabled():
        return
    try:
        written = build_digests(
            database_name,
            conversation_ids=[conversation_id],
            still_ours=still_ours,
            reuse_notes=reuse_notes,
        )
    except Exception:
        logger.exception(
            "Could not write the notes of conversation %s -- the graph itself "
            "is unaffected.",
            conversation_id,
        )
        ledger.record("notes", found="not written")
        return
    ledger.record("notes", found=f"{written} note(s)")


def _verify_extraction(
    graph: GraphDraft,
    texts: dict[int, str],
    anchors: dict[int, str | None],
    ledger: _Ledger,
) -> None:
    """Read the extracted edges and citations back against their turns."""
    # Before consolidation renames anything: the edge is judged in the
    # extractor's own words, which are the words the turns are written in.
    # The subject edges are not here to be checked, and do not need to be --
    # they are chosen from a closed list of nodes rather than asserted.
    from auto_ontology.conversations.semantic.verify import (
        build_denials,
        detach_bad_citations,
        drop_unsupported,
        verify_edges,
        verify_node_citations,
    )

    # Dropped, and only the contradicted ones. This was report-only for a
    # long time: with dropping on it once removed 21 edges of 213 and
    # `information_extraction` fell from 0.917 to 0.417, because two of the
    # deletions were ``built_with html5`` and ``built_with css3``, rejected
    # for naming HTML5 where the turn wrote HTML, and the answer to "what
    # technologies did I use" lost two of its four items.
    #
    # Those two cases were then written into the prompt by name, and the
    # same draft re-measured under it: 6 unsupported rather than 21, with
    # HTML5 and CSS3 both supported, and five of the six genuinely false --
    # a hand-written helper attributed to a library, a framework the user
    # had chosen against. An
    # ``absent`` verdict is still not grounds for anything, being a defect
    # in the edge's attribution rather than evidence against the relation.
    edge_report = verify_edges(graph.edges, texts)
    graph.edges[:] = drop_unsupported(graph.edges, edge_report)
    ledger.note(
        "verify edges",
        graph,
        found=(
            f"{len(edge_report.unsupported)} contradicted and dropped, "
            f"{len(edge_report.absent)} absent and kept, of "
            f"{edge_report.checked} checked"
        ),
    )
    # Before consolidation for the same reason, and before the subject pass
    # because a statement citing a turn that denies it is a statement whose
    # subject was chosen from the wrong evidence.
    citations = verify_node_citations(graph.nodes, texts)
    # Built before the citations are detached, while the claims still name
    # the turns that contradict them -- that pairing is the whole input.
    graph.nodes.extend(build_denials(citations, texts, graph.nodes, anchors))
    detached = detach_bad_citations(citations)
    ledger.note(
        "verify nodes",
        graph,
        found=f"{len(citations.denies)} denied, {detached} citation(s) detached",
    )


def _settle_names(graph: GraphDraft, ledger: _Ledger, *, review: bool) -> None:
    """Merge duplicate names, drop reversed containments, split homonyms."""
    merges = consolidate_graph(
        graph,
        _embed_names(graph.nodes),
        # The plan is reviewed, not the result: once a duplicate is absorbed
        # its turns and evidence are in the survivor and the row is gone, so
        # this is the last point at which a merge can be reconsidered.
        review=review_merges if review else None,
    )
    ledger.note(
        "consolidate",
        graph,
        found=f"{len(merges)} group(s) merged by name and meaning",
    )
    # Only now are the two halves of a reversed containment under one pair of
    # names, and only until the write is there anything that can drop one: no
    # path deletes a stored edge. Found by arithmetic, settled by the sentence
    # the extractor kept.
    reversed_edges = resolve_mutual(graph)
    ledger.note(
        "fix reversed",
        graph,
        found=f"{reversed_edges} both-ways containment(s) dropped",
    )
    _disambiguate(graph.nodes)
    ledger.note("disambiguate", graph, found="same name, different thing")


def _choose_subjects(
    graph: GraphDraft,
    turns: list[dict[str, Any]],
    ledger: _Ledger,
    *,
    agentic: bool,
    check: bool,
) -> None:
    """Give each statement its subject, and check the keyed ones if asked."""
    # After the names are settled and before the write: the subjects are
    # answered in the names that will be stored, and land in the same
    # transaction as the edges they replace.
    if agentic:
        subjects = assign_subjects_agentic(graph, turns)
    else:
        subjects = assign_subjects(graph, turns)
    ledger.note(
        "subjects",
        graph,
        found=f"{subjects} statement(s) given a subject",
    )
    if check:
        # Immediately after the subjects and still before the write, which is
        # the only window where a wrong one can be corrected rather than
        # reported: the endpoints are still names here, which is what the model
        # answers in, and nothing in the store retargets an edge.
        subject_report = check_subjects(graph, turns)
        ledger.note(
            "check subjects",
            graph,
            found=(
                f"{len(subject_report.wrong)} wrong, {subject_report.moved} "
                f"moved, {len(subject_report.unsure)} unsure, of "
                f"{subject_report.checked} keyed reading(s)"
            ),
        )


def _write_graph(
    graph: GraphDraft,
    *,
    database_name: str,
    conversation_id: str,
    reset_vectors: bool,
    still_ours: StillOurs | None = None,
) -> list[dict[str, Any]]:
    """Replace the stored graph, and return the nodes that landed with their ids."""
    from auto_ontology.vdb import get_conversation_semantic_vdb, get_one_hop_path_vdb

    _check_writable(graph.nodes)
    name_of = {normalise_name(node.name): node for node in graph.nodes}

    # A reset clears this transcript's vectors all at once, so there is nothing
    # to find.
    stale_nodes, stale_paths = (
        ([], [])
        if reset_vectors
        else _stale_vectors(
            database_name=database_name, conversation_id=conversation_id
        )
    )
    with _held(still_ours, conversation_id):
        node_ids = _replace_graph(graph, name_of, database_name, conversation_id)
    # After the write rather than before it: a failed write rolls back to the
    # old graph, which still needs its vectors. And not left to the reset at the
    # embed, which comes after more model calls and may never succeed: until then
    # a search would match rows that are gone, in place of other transcripts'.
    if reset_vectors:
        for what, get_vdb in (
            ("node", get_conversation_semantic_vdb),
            ("path", get_one_hop_path_vdb),
        ):
            _clear_vectors(
                get_vdb,
                what,
                database_name=database_name,
                conversation_id=conversation_id,
                reset=True,
                still_ours=still_ours,
            )
    elif stale_nodes or stale_paths:
        with _held(still_ours, conversation_id):
            _forget_vectors(
                database_name=database_name,
                node_ids=stale_nodes,
                path_ids=stale_paths,
            )

    # The ids that landed, paired back with the fields derivation reads.
    return [
        {
            "id": node_id,
            "name": node.name,
            "kinds": node.kinds,
            "description": node.description,
            "attribute_key": node.key,
            "value": node.value,
            "turn_indexes": sorted(node.turn_indexes),
            "time_anchor": node.time_anchor,
            "occurred_on": node.occurred_on,
            "vector": node.vector,
        }
        for node in graph.nodes
        if (node_id := node_ids.get(normalise_name(node.name)))
    ]


def _replace_graph(
    graph: GraphDraft,
    name_of: dict[str, Any],
    database_name: str,
    conversation_id: str,
) -> dict[str, str]:
    return semantic_store.replace_graph(
        database_name=database_name,
        conversation_id=conversation_id,
        nodes=[
            {
                "name": node.name,
                "normalized_name": normalise_name(node.name),
                "type": node.type,
                "kinds": node.kinds,
                "description": node.description,
                "description_sources": [
                    {"text": source.text, "turn_indexes": list(source.turn_indexes)}
                    for source in node.description_sources
                ],
                "attribute_key": node.key,
                "value": node.value,
                "turn_indexes": sorted(node.turn_indexes),
                "evidence": node.evidence,
                "time_anchor": node.time_anchor,
                "occurred_on": node.occurred_on,
            }
            for node in graph.nodes
        ],
        edges=[
            {
                "source": edge.source,
                "target": edge.target,
                "role": edge.role,
                "statement": _edge_statement(
                    name_of[edge.source].name
                    if edge.source in name_of
                    else edge.source,
                    edge.role,
                    name_of[edge.target].name
                    if edge.target in name_of
                    else edge.target,
                ),
                "turn_indexes": sorted(edge.turn_indexes),
                "evidence": edge.evidence,
            }
            for edge in graph.edges
        ],
    )


def _write_semantic_edges(
    statements: list[dict[str, Any]],
    stored: list[dict[str, Any]],
    texts: dict[int, str],
    ledger: _Ledger,
    *,
    check: bool,
    relate: bool,
    still_ours: StillOurs | None = None,
    conversation_id: str = "",
) -> tuple[list[Any], int]:
    """Derive, check and adjudicate the semantic edges, and write them.

    Returns the derived edges and how many semantic edges were written.
    """
    derived, decided = derive_edges(statements)
    roles = Counter(edge.role for edge in derived)
    ledger.record(
        "derive",
        edges=len(derived),
        found=", ".join(f"{count} {role}" for role, count in roles.most_common())
        or "nothing to derive",
    )
    if check:
        # Between derivation and the write, which is the only moment these
        # edges exist and can still be changed: they are the one layer
        # ``verify`` has never seen, and once written nothing deletes or
        # retargets them.
        from auto_ontology.conversations.semantic.audit import check_derived

        fixed, dropped = check_derived(derived, stored, texts)
        ledger.record(
            "check derived",
            edges=-dropped,
            found=f"{fixed} turned round, {dropped} dropped before the write",
        )
    with _held(still_ours, conversation_id):
        semantic = semantic_store.write_edges(derived)
    if relate and len(statements) > 1:
        _embed_for_relate(statements)
        ruled = relate_nodes(statements, skip=decided)
        with _held(still_ours, conversation_id):
            semantic_store.write_edges(ruled)
        # ``unrelated`` is a verdict, not a relation. The rows are kept so a
        # later pass does not buy the same answer twice, but counting them in
        # a column headed "edges" overstated this stage four to one -- 202
        # reported against 49 relations on the build that found it.
        cached = sum(1 for edge in ruled if edge.role == "unrelated")
        adjudicated = len(ruled) - cached
        semantic += adjudicated
        ledger.record(
            "adjudicate",
            edges=adjudicated,
            found=(
                f"{len(ruled)} pair(s) ruled on, {cached} of them unrelated"
                if cached
                else f"{len(ruled)} pair(s) ruled on"
            ),
        )
    return derived, semantic


def _turn_texts(windows: list[Window]) -> dict[int, str]:
    """Turn index to turn text, taken from the windows themselves.

    From the windows rather than from ``fetch_turns`` so that the verifier reads
    exactly the characters the extractor read. A turn rendered one way for
    extraction and another way for checking would let a quote fail to match for
    reasons that have nothing to do with whether the edge is right.
    """
    texts: dict[int, str] = {}
    for window in windows:
        texts.update(zip(window.turn_indexes, window.texts))
    return texts


def _turn_anchors(windows: list[Window]) -> dict[int, str | None]:
    """Turn index to its ``time_anchor``, from the same windows as the texts."""
    anchors: dict[int, str | None] = {}
    for window in windows:
        anchors.update(zip(window.turn_indexes, window.anchors))
    return anchors


def _attach_subjects(
    stored: list[dict[str, Any]], statements: list[dict[str, Any]]
) -> None:
    """Put each statement's subject on its row, for adjudication to compare.

    Read back from the store rather than from the extraction drafts, so that
    both callers of :func:`~auto_ontology.conversations.semantic.relate.\
relate_nodes` get the subject by the same route and the shape the note sees at
    query time is the shape the adjudicator saw at build time.

    *stored* is passed whole, not just the statements: a subject is a thing,
    and :func:`~auto_ontology.conversations.semantic.store.fetch_edges` wants
    both ends of an edge in the id set.
    """
    edges = semantic_store.fetch_edges([row["id"] for row in stored])
    subjects = semantic_store.subjects_of(edges)
    for row in statements:
        row["about"] = subjects.get(str(row["id"]), [])


def _semantic_path_ids(nodes: list[dict[str, Any]]) -> list[str]:
    """The path vector ids of the semantic edges about to be replaced.

    Re-adjudication deletes rows that already have vectors, and the edges it
    is most likely to drop are the wrong ones -- which is the point of running
    it. Left behind, they would keep matching a path whose edge no longer
    exists, so the retune would change the graph and not the answers.

    By id rather than by resetting the collection: several transcripts share a
    ``database_name``, and a reset to retune one of them would cost the other
    nineteen their paths. Enumerated *before* the delete, because a path's id
    is composed from its endpoints and there is no way back to it afterwards.
    """
    from auto_ontology.conversations.semantic.paths import path_rows

    ids = [str(row["id"]) for row in nodes]
    return [
        row["id"]
        for row in path_rows(nodes, semantic_store.fetch_edges(ids, type_="semantic"))
    ]


def _stale_vectors(
    *, database_name: str, conversation_id: str
) -> tuple[list[str], list[str]]:
    """The node and path vector ids of the graph a rebuild is about to replace.

    ``replace_graph`` gives every node a new id, so nothing the next embed
    writes overwrites these; left behind, they match rows that no longer exist.
    Read before the write, because a path's id is composed from its endpoints
    and there is no way back to it afterwards.
    """
    from auto_ontology.conversations.semantic.paths import path_rows

    nodes = semantic_store.fetch_nodes(
        database_name, owner=EVERYONE, conversation_id=conversation_id
    )
    if not nodes:
        return [], []
    ids = [str(row["id"]) for row in nodes]
    paths = [row["id"] for row in path_rows(nodes, semantic_store.fetch_edges(ids))]
    return ids, paths


def _forget_vectors(
    *, database_name: str, node_ids: list[str], path_ids: list[str]
) -> None:
    """Delete the vectors :func:`_stale_vectors` found, by id.

    By id rather than by resetting the collections, for the reason
    :func:`_semantic_path_ids` gives: other transcripts share the ``database_name``.
    """
    from auto_ontology.vdb import get_conversation_semantic_vdb, get_one_hop_path_vdb

    for what, factory, stale in (
        ("node", get_conversation_semantic_vdb, node_ids),
        ("path", get_one_hop_path_vdb, path_ids),
    ):
        if not stale:
            continue
        try:
            vdb = factory()
            for vector_id in stale:
                vdb.delete_by_id(vector_id)
        except Exception:
            logger.exception(
                "Could not drop %d stale %s vector(s) -- retrieval may still "
                "match rows the rebuild replaced.",
                len(stale),
                what,
            )
            continue
        logger.info("Dropped %d %s vector(s) of the replaced graph.", len(stale), what)


def _check_writable(nodes: list[NodeDraft]) -> None:
    """Check the drafted nodes against the table's constraints, all at once.

    The write is one statement per node inside one transaction, so Postgres
    reports the *first* row it rejects and rolls the rest back. With an hour of
    extraction behind it, that turns a graph with three unrelated schema
    problems into three hours and three runs. This finds all of them in
    milliseconds and names every offending node.

    It is not a substitute for the constraints, which still run and still have
    the last word. It only moves the common failures earlier, and only the ones
    checkable from the draft alone -- a foreign key to a database row, for
    instance, is not.
    """
    problems: list[str] = []
    valid = set(CONVERSATION_NODE_KINDS)

    def described(node: NodeDraft) -> str:
        reading = f", {node.key} = {node.value}" if node.key else ""
        return (
            f"{node.name!r} ({node.type}{reading}, turns {sorted(node.turn_indexes)})"
        )

    seen: dict[str, NodeDraft] = {}
    for node in nodes:
        normalized = normalise_name(node.name)
        if (first := seen.get(normalized)) is not None:
            problems.append(
                f"name used twice: {described(first)} and {described(node)}"
            )
        else:
            seen[normalized] = node

        if not node.kinds:
            problems.append(f"{node.name!r} has no kinds")
        elif unknown := sorted(set(node.kinds) - valid):
            problems.append(f"{node.name!r} has unknown kind(s) {unknown}")

        if not normalized:
            problems.append(f"{node.name!r} normalises to an empty name")

    if problems:
        listed = "\n  ".join(problems[:20])
        more = f"\n  ... and {len(problems) - 20} more" if len(problems) > 20 else ""
        raise ValueError(
            f"{len(problems)} drafted node(s) cannot be written:\n  {listed}{more}"
        )


def _reconcile_draft_keys(graph: GraphDraft) -> int:
    """Settle the property keys on the draft, before the nodes are written.

    This ran after the write for a long time, on the stored rows, because the
    subject it needs was read back off the store. The subject is on the draft
    too -- the ``about`` edges were written by the pass just above -- and doing
    it here fixes a quiet defect: ``attribute_key`` is only ever persisted
    inside ``replace_graph``, so a key reconciled afterwards was used to group
    the readings and then thrown away. The revisions were right and the stored
    rows still carried the two spellings the reconciliation existed to remove.

    The rows are views onto the drafts, and the settled key is copied back by
    hand, because :func:`reconcile_keys` rewrites a mapping in place and a
    ``NodeDraft`` is not one.
    """
    from auto_ontology.conversations.semantic.subjects import _is_thing

    subjects: dict[str, list[str]] = {}
    for edge in graph.edges:
        if edge.role == "about":
            subjects.setdefault(edge.source, []).append(edge.target)

    rows = [
        {
            "attribute_key": node.key,
            "value": node.value,
            "kinds": node.kinds,
            "turn_indexes": sorted(node.turn_indexes),
            "evidence": node.evidence,
            "about": subjects.get(normalise_name(node.name), ()),
            "draft": node,
        }
        for node in graph.nodes
        if not _is_thing(node)
    ]
    merged = reconcile_keys(rows)
    for row in rows:
        row["draft"].key = row["attribute_key"]
    return merged


def _disambiguate(nodes: list[NodeDraft]) -> None:
    """Rename any node whose name another node already has, in place.

    One name per transcript is required twice over: by
    ``uq_conversation_node_name``, and by this module, which pairs stored ids
    back to drafts by name. Two drafts under one name resolve to one id, and
    then a derived edge between two nodes becomes an edge from a node to
    itself -- which is how this was found, as a duplicate edge key three steps
    downstream of the naming problem that caused it.

    Done here rather than in ``store.replace_graph`` for exactly that reason.
    Renaming at the write is too late: the caller still knows the node by the
    name it passed in, so the lookup that follows hands it the other node's id.
    By the time anything is keyed by name, the names have to be settled.

    A statement's identity is its property and value, deliberately, so two
    statements that differ in property and happen to share a name are two
    nodes with one name. The extractor is asked for names of 1-8 words that
    include what distinguishes them; when it overruns that and writes one long
    name twice, this is the backstop.

    Renaming rather than merging: merging two readings is the error that
    identity exists to prevent, and nothing here can tell "one fact said twice"
    from "a value that moved".
    """
    seen: set[str] = set()
    for node in nodes:
        normalized = normalise_name(node.name)
        if normalized not in seen:
            seen.add(normalized)
            continue

        original = node.name
        suffix = node.value or node.key or node.type
        renamed = f"{original} ({suffix})"
        attempt = 2
        while normalise_name(renamed) in seen:
            renamed = f"{original} ({suffix} {attempt})"
            attempt += 1

        logger.warning(
            "Two nodes named %r; renaming the later one to %r.", original, renamed
        )
        node.name = renamed
        # Embedded from the old name during consolidation, so it no longer
        # describes this node. Cleared rather than corrected, which lets the
        # vector write re-embed it with the rest of the missing ones.
        node.vector = None
        seen.add(normalise_name(renamed))


def _embed_names(nodes: list[NodeDraft]) -> dict[str, list[float]]:
    """Embed each thing's name, for the consolidation pass only.

    Names alone, and only for things: see
    :mod:`~auto_ontology.conversations.semantic.consolidate` for why a
    statement is never a merge candidate and why the description is left out.

    Failure returns nothing, which turns consolidation off for this transcript
    rather than failing the build. A graph with two names for one thing is the
    behaviour every run before this one had.
    """
    names = [
        normalise_name(node.name) for node in nodes if list(node.kinds) == ["object"]
    ]
    if len(names) < 2:
        return {}

    from auto_ontology.utils import get_embed_params
    from auto_ontology.utils.embedding import embed_texts

    try:
        vectors = embed_texts(names, get_embed_params(), "passage")
    except Exception:
        logger.exception(
            "Could not embed %d name(s) -- skipping consolidation, so a thing "
            "named two ways stays two nodes.",
            len(names),
        )
        return {}
    return {name: vector for name, vector in zip(names, vectors) if vector}


def _embed_for_relate(stored: list[dict]) -> bool:
    """Fill in the vectors the candidate proposal needs; ``False`` if some are missing.

    Extraction no longer embeds as it goes -- identity is the property key and
    value now, not vector proximity -- so the vectors arrive null and the one
    caller that needs them asks for them here. Failure leaves them null, which
    costs :func:`candidate_pairs` its similarity gate and still proposes every
    ``event``/``event`` pair. A first build can live with that; a retune
    replacing edges that already exist cannot, and checks the result.
    """
    missing = [row for row in stored if not row.get("vector")]
    if not missing:
        return True

    from auto_ontology.utils import get_embed_params
    from auto_ontology.utils.embedding import embed_texts

    try:
        vectors = embed_texts(
            [node_text(row["name"], row["description"]) for row in missing],
            get_embed_params(),
            "passage",
        )
    except Exception:
        logger.exception(
            "Could not embed %d node(s) for candidate proposal -- adjudication "
            "falls back to event pairs only.",
            len(missing),
        )
        return False
    for row, vector in zip(missing, vectors):
        row["vector"] = vector
    return all(row.get("vector") for row in missing)


def relate_conversation(*, database_name: str, conversation_id: str) -> int:
    """Re-derive and re-adjudicate semantic edges for an extracted transcript.

    The second half of :func:`populate_conversation_graph`, runnable on its own.
    Extraction costs one model call per window and an hour on a long transcript;
    the role vocabulary and the adjudicator's prompt are the parts that get
    tuned, and re-reading the transcript to retune them is the wrong price to
    pay.

    Only the semantic layer is replaced. The knowledge edges came out of the
    same read as the nodes and are as stable as they are.

    The new edges are computed before anything is deleted, and the delete, the
    reconciled keys and the new edges are written in one transaction, so a
    failed model call leaves the previous edges in place.
    """
    from sqlalchemy import and_, delete, update

    from auto_ontology.dal import schema as sch
    from auto_ontology.dal.session import store, write_transaction

    nodes = [
        dict(row)
        for row in semantic_store.fetch_nodes(
            database_name, owner=EVERYONE, conversation_id=conversation_id
        )
    ]
    statements = [row for row in nodes if list(row.get("kinds") or []) != ["object"]]
    if len(statements) < 2:
        logger.info(
            "Conversation %s has %d statement(s) -- nothing to relate.",
            conversation_id,
            len(statements),
        )
        return 0

    _attach_subjects(nodes, statements)
    keys_before = {str(row["id"]): row.get("attribute_key") for row in statements}
    reconcile_keys(statements)
    rekeyed = [
        row
        for row in statements
        if row.get("attribute_key") != keys_before[str(row["id"])]
    ]
    derived, decided = derive_edges(statements)
    # Without vectors the proposal is short of every pair but events, and the
    # replace below would drop the existing verdicts on the rest.
    if not _embed_for_relate(statements):
        raise RuntimeError(
            f"Statements of conversation {conversation_id!r} could not be "
            "embedded for candidate proposal -- the previous semantic edges "
            "are kept."
        )
    failed: list[frozenset[str]] = []
    ruled = relate_nodes(statements, skip=decided, failed=failed)
    if failed:
        raise RuntimeError(
            f"{len(failed)} pair(s) could not be adjudicated in conversation "
            f"{conversation_id!r} -- the previous semantic edges are kept."
        )

    ids = [str(row["id"]) for row in statements]
    stale_paths = _semantic_path_ids(nodes)
    with write_transaction():
        handle = store()
        handle.query_write(
            delete(sch.conversation_edge).where(
                and_(
                    sch.conversation_edge.c.type == "semantic",
                    sch.conversation_edge.c.source_id.in_(ids),
                    sch.conversation_edge.c.target_id.in_(ids),
                )
            )
        )
        for row in rekeyed:
            handle.query_write(
                update(sch.conversation_node)
                .where(sch.conversation_node.c.id == str(row["id"]))
                .values(attribute_key=row.get("attribute_key") or None)
            )
        written = semantic_store.write_edges(derived)
        written += semantic_store.write_edges(ruled)

    # After the commit: a rolled-back write keeps the old edges, and they still
    # need their vectors.
    if stale_paths:
        _forget_vectors(database_name=database_name, node_ids=[], path_ids=stale_paths)
    _embed_paths(
        database_name=database_name, conversation_id=conversation_id, reset=False
    )
    return written


def _clear_vectors(
    get_vdb: Callable[[], Any],
    what: str,
    *,
    database_name: str,
    conversation_id: str,
    reset: bool,
    still_ours: StillOurs | None,
) -> int | None:
    """Clear a collection this build has nothing to write to. ``None`` for a failure.

    The reset's delete otherwise rides on the write, so with nothing to write
    the previous graph's vectors would stay, pointing at rows that are gone.
    """
    if not reset:
        return 0
    try:
        vdb = get_vdb()
        with _held(still_ours, conversation_id):
            vdb.delete_by_conversation(database_name, conversation_id)
        return 0
    except BuildSupersededError:
        raise
    except Exception:
        logger.exception(
            "Could not clear the old %s vectors of conversation %s.",
            what,
            conversation_id,
        )
        return None


def _embed(
    *,
    database_name: str,
    conversation_id: str,
    stored: list[dict],
    reset: bool,
    still_ours: StillOurs | None = None,
) -> int | None:
    """Write the nodes' vectors to ``vdb.conversation_semantic``.

    Things and statements share one collection. A question names a *thing* as
    often as it names something said about one -- "what did I pick for caching"
    matches the thing, "the cache is on disk" matches the statement -- and
    a search that could only reach one of them would miss whichever the question
    happened not to phrase.

    Failure is logged rather than raised. The graph, its turn links and its
    edges are the expensive part and are already committed; a missing vector
    costs this transcript its concept route until a backfill, which is
    recoverable from the stored rows. Returns ``None`` for a failure, so a
    caller that records the build can say the route is missing.
    """
    from auto_ontology.catalog.constants import Labels
    from auto_ontology.utils import get_embed_params
    from auto_ontology.utils.embedding import embed_texts
    from auto_ontology.utils.embedding_rows import build_embed_row
    from auto_ontology.vdb import get_conversation_semantic_vdb
    from auto_ontology.vdb.records import to_vdb_records

    if not stored:
        return _clear_vectors(
            get_conversation_semantic_vdb,
            "node",
            database_name=database_name,
            conversation_id=conversation_id,
            reset=reset,
            still_ours=still_ours,
        )

    texts = [node_text(row["name"], row["description"]) for row in stored]
    try:
        missing = [i for i, row in enumerate(stored) if not row.get("vector")]
        if missing:
            fresh = embed_texts(
                [texts[i] for i in missing], get_embed_params(), "passage"
            )
            for position, vector in zip(missing, fresh):
                stored[position]["vector"] = vector

        rows = []
        for text, row in zip(texts, stored):
            if not row.get("vector"):
                continue
            embed_row = build_embed_row(
                text=text,
                node_id=str(row["id"]),
                label=Labels.CONVERSATION,
                name=row["name"],
                schema_name="",
                database_name=database_name,
                extra={
                    "conversation_id": conversation_id,
                    # Comma-joined rather than a list: the vector store's
                    # metadata is flat, and retrieval only ever asks whether a
                    # kind is present.
                    "kinds": ",".join(row["kinds"]),
                    # The turns this node points at, so a retrieval that has
                    # the vector hit already knows what to read without going
                    # back to Postgres for the row.
                    "turn_indexes": row["turn_indexes"],
                },
            )
            embed_row["metadata"]["embedding"] = row["vector"]
            rows.append(embed_row)

        records = to_vdb_records(rows)
        if not records:
            logger.warning(
                "Conversation %s: no node vector survived embedding.",
                conversation_id,
            )
            return None
        vdb = get_conversation_semantic_vdb()
        with _held(still_ours, conversation_id):
            if reset:
                vdb.delete_by_conversation(database_name, conversation_id)
            return int(vdb.run(records, upsert=True))
    except BuildSupersededError:
        raise
    except Exception:
        logger.exception(
            "Could not index %d node(s) of conversation %s for search -- the "
            "graph itself is unaffected.",
            len(stored),
            conversation_id,
        )
        return None


def _embed_paths(
    *,
    database_name: str,
    conversation_id: str,
    reset: bool,
    still_ours: StillOurs | None = None,
) -> int | None:
    """Embed every edge as a path into ``vdb.1hop_pathes``.

    Read back from the store rather than assembled from the drafts, because by
    now the edges come from three places -- extraction, derivation and
    adjudication -- and the rows are the one view that has all of them with the
    ids they landed under.

    Failure is logged rather than raised, for the same reason the node embed's
    is: the graph is committed, and a missing path vector costs this transcript
    its path route until a backfill. ``None`` for a failure, as there.
    """
    from auto_ontology.catalog.constants import Labels
    from auto_ontology.conversations.semantic.paths import path_rows
    from auto_ontology.utils import get_embed_params
    from auto_ontology.utils.embedding import embed_texts
    from auto_ontology.utils.embedding_rows import build_embed_row
    from auto_ontology.vdb import get_one_hop_path_vdb
    from auto_ontology.vdb.records import to_vdb_records

    try:
        nodes = semantic_store.fetch_nodes(
            database_name, owner=EVERYONE, conversation_id=conversation_id
        )
        edges = semantic_store.fetch_edges([str(row["id"]) for row in nodes])
        rows = path_rows(nodes, edges)
        if not rows:
            logger.info("Conversation %s has no paths to embed.", conversation_id)
            return _clear_vectors(
                get_one_hop_path_vdb,
                "path",
                database_name=database_name,
                conversation_id=conversation_id,
                reset=reset,
                still_ours=still_ours,
            )

        vectors = embed_texts(
            [row["text"] for row in rows], get_embed_params(), "passage"
        )
        records = []
        for row, vector in zip(rows, vectors):
            if not vector:
                continue
            embed_row = build_embed_row(
                text=row["text"],
                node_id=row["id"],
                label=Labels.CONVERSATION,
                name=f"{row['type']}:{row['role']}",
                schema_name="",
                database_name=database_name,
                extra={
                    "conversation_id": conversation_id,
                    "type": row["type"],
                    "role": row["role"],
                    "source_id": row["source_id"],
                    "target_id": row["target_id"],
                    "turn_indexes": row["turn_indexes"],
                },
            )
            embed_row["metadata"]["embedding"] = vector
            records.append(embed_row)

        prepared = to_vdb_records(records)
        if not prepared:
            logger.warning(
                "Conversation %s: no path vector survived embedding.",
                conversation_id,
            )
            return None
        vdb = get_one_hop_path_vdb()
        with _held(still_ours, conversation_id):
            if reset:
                vdb.delete_by_conversation(database_name, conversation_id)
            # Under each path's own id, so re-embedding after re-adjudication
            # replaces the paths it kept instead of adding a copy of each.
            return int(vdb.run(prepared, upsert=True))
    except BuildSupersededError:
        raise
    except Exception:
        logger.exception(
            "Could not index the paths of conversation %s -- the graph itself "
            "is unaffected.",
            conversation_id,
        )
        return None
