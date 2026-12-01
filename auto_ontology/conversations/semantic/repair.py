# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check a *stored* conversation graph's edges against the turns they cite.

The same judgement :mod:`~auto_ontology.conversations.semantic.verify` makes
during a build, applied to a graph already in the database instead of to a
fresh extraction draft. That difference is the whole reason this exists:
finding the wrong edges costs about five minutes, while rebuilding the graph to
act on what it found costs half an hour of extraction and produces a
*different* graph -- not the one the verdicts were read for.

Two moments, two powers. During a build the check can shape what is written, so
a contradicted edge is dropped before it lands. Afterwards it can only remove,
and the vectors and paths built from those edges have to be rebuilt behind it.

Reports by default. ``apply=True`` deletes the edges whose own turns contradict
them and re-embeds the path index, because the paths are one row per edge and
would otherwise go on offering the deleted ones to retrieval.

    python -m auto_ontology.conversations.semantic.repair --database-name beam_100K_2 2

Exits non-zero when an ``--apply`` run finished only part of the way: fewer
rows deleted than were ruled unsupported, or a path index left empty while
edges remain. Neither raises, because what did land is committed and worth
keeping, and a partial repair reads exactly like a whole one -- the surviving
edges are the unsupported ones, and the next pass reports the same count.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from auto_ontology.conversations.semantic.extract import EdgeDraft

logger = logging.getLogger(__name__)

__all__ = ["RepairReport", "repair_stored_graph"]

#: A stored node or edge, as ``fetch_nodes`` and ``fetch_edges`` return it.
Row = dict[str, Any]


@dataclass(frozen=True)
class RepairReport:
    """What a pass found, and what it changed if it was allowed to."""

    #: Extracted knowledge edges a model actually ruled on. Derived ones are
    #: excluded, and so are edges citing a turn this run did not have: those
    #: were set aside unchecked, and counting them would report a pass over
    #: edges nobody read.
    checked: int
    #: Of those, edges their own turns contradict.
    unsupported: int
    #: Rows actually removed. Zero unless ``apply``, and compared against
    #: ``unsupported`` -- a delete that matched nothing would otherwise look
    #: like a success.
    deleted: int
    #: Whether the graph was changed.
    applied: bool
    #: Path vectors written by the re-embed. Zero unless ``apply``.
    paths: int = 0
    #: Knowledge edges still stored after the delete, so an empty path index
    #: can be told apart from a graph with nothing left to index.
    edges_left: int = 0

    @property
    def incomplete(self) -> str:
        """Why this pass must not be read as a success, or ``""``.

        A partial repair is the dangerous outcome, because it looks like a
        whole one: the edges that survived are the unsupported ones, and the
        next pass over the same graph finds them again and reports the same
        count. Nothing here raises -- the work that did land is committed and
        worth keeping -- so this is how a scripted run learns to stop.

        Only knowledge edges are counted, so a graph left holding semantic
        edges alone reads as nothing to index. That under-reports rather than
        over-reports, which is the right way round for a check that gates an
        exit code.
        """
        if not self.applied:
            return ""
        if self.deleted != self.unsupported:
            return (
                f"Deleted {self.deleted} edge row(s) of {self.unsupported} "
                "ruled unsupported; the rest are still in the graph."
            )
        if self.edges_left and not self.paths:
            return (
                f"{self.edges_left} edge(s) remain but no path vector was "
                "written: the path index is empty, so this transcript has "
                "lost its path route."
            )
        return ""


def repair_stored_graph(
    *,
    database_name: str,
    conversation_id: str,
    apply: bool = False,
) -> RepairReport:
    """Judge *conversation_id*'s stored edges, and delete the wrong ones if asked.

    Raises :class:`ValueError` when the conversation has no graph, rather than
    reporting a clean zero: nothing to check and nothing built are different
    answers, and only one of them means the graph is fine.
    """
    from auto_ontology.conversations.semantic.extract import EdgeDraft
    from auto_ontology.conversations.semantic.store import fetch_edges, fetch_nodes
    from auto_ontology.conversations.semantic.verify import verify_edges
    from auto_ontology.conversations.store import fetch_turns
    from auto_ontology.conversations.semantic.windows import build_windows

    nodes = fetch_nodes(database_name, conversation_id=conversation_id)
    if not nodes:
        raise ValueError(
            f"conversation {conversation_id!r} has no nodes in {database_name!r}: "
            "build its graph first"
        )
    stored = fetch_edges([node["id"] for node in nodes], type_="knowledge")

    # Only the extracted edges are checkable. A derived edge asserts nothing
    # about the text -- ``precedes`` is two dates compared, ``supersedes`` is two
    # values of one key -- so asking a model whether a turn states it is asking
    # the wrong question, and a 'no' would delete arithmetic that is correct.
    claimed = [edge for edge in stored if not edge.get("derived")]
    logger.info(
        "%d knowledge edge(s), %d of them extracted from the text.",
        len(stored),
        len(claimed),
    )

    # Rendered through ``build_windows`` rather than read off the rows, so the
    # verifier is shown character-for-character what the extractor was shown. A
    # turn labelled one way here and another way there would let the check turn
    # on formatting instead of on whether the edge is right.
    turns = fetch_turns(database_name, spans=[(conversation_id, 0, 10**9)])
    texts: dict[int, str] = {}
    for window in build_windows(turns, max_chars=1):
        texts.update(zip(window.turn_indexes, window.texts))

    # Keyed by identity, so the verdict can be traced back to the row to delete.
    # Two edges can carry the same names and roles after a merge, and matching
    # on those would delete a sibling the model never judged.
    rows: dict[int, Row] = {}
    drafts: list[EdgeDraft] = []
    for row in claimed:
        draft = EdgeDraft(
            source=row["source_name"],
            target=row["target_name"],
            role=row["role"],
            turn_indexes=set(row["turn_indexes"] or ()),
            evidence=row.get("evidence") or "",
        )
        rows[id(draft)] = row
        drafts.append(draft)

    _check_citations(nodes, texts)

    # The report rather than just its verdicts, because the count that belongs
    # in a repair report is what a model ruled on, not what was handed over: an
    # edge citing a turn this run does not have is set aside as unchecked, and
    # counting it as checked would report a clean pass over edges nobody read.
    verification = verify_edges(drafts, texts)
    wrong = verification.wrong()
    if not apply:
        if wrong:
            logger.info(
                "%d edge(s) are unsupported by their own turns. Re-run with "
                "apply to delete them.",
                len(wrong),
            )
        else:
            logger.info("Nothing to delete.")
        return RepairReport(verification.checked, len(wrong), 0, applied=False)

    deleted = _delete(rows, wrong) if wrong else 0
    if not wrong:
        logger.info("Nothing to delete.")

    # Rebuilt even when this run deleted nothing. The edge rows commit before
    # the index is touched, so a run that died in between left its deleted
    # edges in the index -- and the next run finds nothing unsupported
    # *because* that earlier delete succeeded, so it is the only thing that
    # can still clear them and must not return first.
    paths = _reembed_paths(
        database_name=database_name, conversation_id=conversation_id
    )
    return RepairReport(
        verification.checked,
        len(wrong),
        deleted,
        applied=True,
        paths=paths,
        edges_left=len(stored) - deleted,
    )


def _check_citations(nodes: list[Row], texts: dict[int, str]) -> None:
    """Report, for every multi-turn statement, which of its turns support it.

    Read-only even under ``apply``. Detaching a citation here would rewrite
    ``turn_indexes`` on a stored row, and the vectors, the note and the paths
    were all built from the turns as they stand; a graph whose citations and
    whose embeddings disagree is harder to reason about than one with a known
    bad citation in it. A 'denies' verdict also means a node is *missing*, and
    the only place that can be fixed is extraction -- so the useful output here
    is the list, which says whether the extraction rule worked.
    """
    from auto_ontology.conversations.semantic.extract import NodeDraft
    from auto_ontology.conversations.semantic.verify import verify_node_citations

    drafts = [
        NodeDraft(
            name=row["name"],
            type=row["type"],
            kinds=list(row["kinds"] or ()),
            description=row.get("description") or "",
            key=row.get("attribute_key") or "",
            value=row.get("value") or "",
            turn_indexes=set(row["turn_indexes"] or ()),
        )
        for row in nodes
    ]
    verify_node_citations(drafts, texts)


def _delete(rows: dict[int, Row], wrong: list[EdgeDraft]) -> int:
    """Delete one row per unsupported edge, by its key and the text judged.

    ``type`` included: a semantic-layer edge can share the endpoints and role of
    a knowledge edge, and is a different row.

    ``evidence`` included because the key alone does not identify what was
    judged. Verification is minutes of model calls, and a rebuild of the same
    conversation can commit inside that window, putting a different quote under
    the same four columns. The verdict was about the old text, so matching the
    quote too means such a row survives and is reported as a miss by the count
    below, rather than being deleted on a verdict that was never about it.
    """
    from sqlalchemy import and_, delete, or_

    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store

    conditions = []
    for draft in wrong:
        row = rows[id(draft)]
        conditions.append(
            and_(
                s.conversation_edge.c.source_id == row["source_id"],
                s.conversation_edge.c.target_id == row["target_id"],
                s.conversation_edge.c.type == row["type"],
                s.conversation_edge.c.role == row["role"],
                # Null-safe: the column is nullable and an edge extracted
                # without a quote must still be deletable.
                s.conversation_edge.c.evidence.is_not_distinct_from(
                    row.get("evidence")
                ),
            )
        )

    # RETURNING, because ``query_write`` hands back rows rather than a rowcount
    # and a delete that matched nothing would otherwise log as a success.
    deleted = store().query_write(
        delete(s.conversation_edge)
        .where(or_(*conditions))
        .returning(s.conversation_edge.c.role)
    )
    logger.info("Deleted %d edge row(s) of %d asked for.", len(deleted), len(wrong))
    return len(deleted)


def _reembed_paths(*, database_name: str, conversation_id: str) -> int:
    """Drop the conversation's path vectors, then rebuild them. Returns how many.

    The paths are one row per edge, so an incremental write would leave every
    deleted edge in the index and retrieval would go on offering relations the
    graph no longer holds.

    The drop is done here rather than left to ``_embed_paths(reset=True)``,
    which clears only on its way to a write: it returns early when the repair
    left no edge to embed, and swallows an embedding failure. Either would end
    with the deleted edges still in the index -- and a second repair finds
    nothing unsupported, so it would never clear them. Removal is what this
    module is for, so it happens first and unconditionally.

    An index left empty costs this transcript its path route until a backfill,
    which is the trade ``_embed_paths`` already makes for its own failures. An
    index left stale answers with relations the graph does not hold.
    """
    from auto_ontology.conversations.semantic.pipeline import _embed_paths
    from auto_ontology.vdb import get_one_hop_path_vdb

    vdb = get_one_hop_path_vdb(database_name=database_name)
    vdb.delete_by_conversation(database_name, conversation_id)

    count = _embed_paths(
        database_name=database_name,
        conversation_id=conversation_id,
        reset=False,
    )
    if count:
        logger.info("Re-embedded %d path(s).", count)
    else:
        # Not an exception: the deletion above already succeeded, so the index
        # is correct-but-empty rather than wrong. Said plainly because nothing
        # else will -- ``_embed_paths`` reports a failure as a zero.
        logger.warning(
            "Conversation %s has no path vectors: either the repair left no "
            "edges, or embedding them failed. Re-run the path embedding to "
            "restore the path route.",
            conversation_id,
        )
    return count


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("conversation", help="Conversation id, e.g. 2")
    parser.add_argument(
        "--database-name",
        required=True,
        help="The scope its graph was built under.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Delete the unsupported edges and re-embed the paths. Without it "
        "nothing is written and the run is a read-only report.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)

    report = repair_stored_graph(
        database_name=args.database_name,
        conversation_id=args.conversation,
        apply=args.apply,
    )
    if problem := report.incomplete:
        logger.error("%s", problem)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
