# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for :mod:`auto_ontology.retrieval.conversation.semantic_search`.

The embed endpoint and the vector store are stubbed. What is under test is
which rows the concept search is willing to answer with, and how many turns
the matched attributes are allowed to contribute between them.
"""

from __future__ import annotations

import contextlib
from datetime import date
from typing import Any, Iterator
from unittest.mock import patch

from auto_ontology.conversations.semantic.paths import graph_text
from auto_ontology.retrieval.conversation.cutoff import RecordedCutoff, recorded_by
from auto_ontology.retrieval.conversation.search import TurnHit
from auto_ontology.retrieval.conversation.tests.vdb_where import owner_filtered
from auto_ontology.retrieval.conversation.semantic_search import (
    _by_relevance,
    _matched_ids,
    _matched_path_endpoints,
    _node_turns,
    _within_cutoff,
)


_VECTOR = [0.1, 0.2]


def _hit(row_id: str, type_: str, distance: float) -> dict:
    return {
        "text": f"{type_}: {row_id}",
        "_distance": distance,
        "metadata": {"id": row_id, "type": type_, "label": "Conversation"},
    }


def _path_hit(source_id: str, target_id: str, distance: float) -> dict:
    return {
        "text": f"{source_id} --> {target_id}",
        "_distance": distance,
        "metadata": {
            "source_id": source_id,
            "target_id": target_id,
            "label": "Conversation",
        },
    }


class _FakeVdb:
    def __init__(self, hits: list[dict]) -> None:
        self._hits = hits
        self.top_k: int | None = None

    def retrieval(self, vectors: list, top_k: int, **kwargs: Any) -> list[list[dict]]:
        self.top_k = top_k
        return [owner_filtered(self._hits, kwargs.get("where"))[:top_k]]


def _stores(nodes: _FakeVdb, paths: _FakeVdb) -> Any:
    from auto_ontology.vdb import (
        CONVERSATION_SEMANTIC_VDB_COLLECTION,
        ONE_HOP_PATH_VDB_COLLECTION,
    )

    return {
        CONVERSATION_SEMANTIC_VDB_COLLECTION: nodes,
        ONE_HOP_PATH_VDB_COLLECTION: paths,
    }.__getitem__


@contextlib.contextmanager
def _stub(hits: list[dict], paths: list[dict] | None = None) -> Iterator[_FakeVdb]:
    vdb = _FakeVdb(hits)
    module = "auto_ontology.retrieval.conversation.semantic_search"
    with (
        patch(f"{module}.embed_query", return_value=[0.1, 0.2]),
        patch(f"{module}.shared_vdb", side_effect=_stores(vdb, _FakeVdb(paths or []))),
    ):
        yield vdb


def test_a_missing_semantic_layer_falls_through_to_the_turn_route() -> None:
    from auto_ontology.retrieval.conversation.search import TurnHit
    from auto_ontology.retrieval.conversation.semantic_search import search_semantic

    def missing(*_: Any) -> Any:
        raise RuntimeError("collection does not exist")

    turn = TurnHit(
        conversation_id="2",
        turn_index=7,
        session_index=None,
        time_anchor=None,
        question="q",
        answer="a",
        distance=0.2,
    )
    module = "auto_ontology.retrieval.conversation.semantic_search"
    store = f"{module}.semantic_store"
    with (
        patch(f"{module}.embed_query", return_value=[0.1, 0.2]),
        patch(f"{module}.shared_vdb", side_effect=missing),
        patch(f"{store}.fetch_nodes", return_value=[]),
        patch(f"{store}.fetch_edges", return_value=[]),
        patch(f"{store}.fetch_half_edges", return_value=[]),
        patch(f"{module}.search_turns", return_value=[turn]),
        patch(f"{module}.owned_transcripts", return_value=None),
    ):
        hits = search_semantic("rate limit", database_name="mem", owner="u1")

    assert hits.turns == [turn]
    assert hits.nodes == []


def test_one_search_embeds_the_query_once() -> None:
    from auto_ontology.retrieval.conversation.semantic_search import search_semantic

    module = "auto_ontology.retrieval.conversation.semantic_search"
    store = f"{module}.semantic_store"
    with (
        patch(f"{module}.embed_query", return_value=_VECTOR) as embedded,
        patch(f"{module}.shared_vdb", return_value=_FakeVdb([])),
        patch(f"{store}.fetch_nodes", return_value=[]),
        patch(f"{store}.fetch_edges", return_value=[]),
        patch(f"{store}.fetch_half_edges", return_value=[]),
        patch(f"{module}.search_turns", return_value=[]) as turns,
        patch(f"{module}.owned_transcripts", return_value=None),
    ):
        search_semantic("rate limit", database_name="mem", owner="u1")

    assert embedded.call_count == 1
    assert turns.call_args.kwargs["vector"] == _VECTOR


def test_the_subject_node_is_not_answered_with() -> None:
    """Its description summarises the transcript, so it overlaps any question
    about it while adding nothing the turns do not already say."""
    hits = [_hit("subject", "Subject", 0.11), _hit("a", "Metric", 0.22)]

    with _stub(hits):
        assert _matched_ids(_VECTOR, database_name="mem", owned=None, top_k=2) == ["a"]


def test_the_excluded_subject_does_not_consume_a_slot() -> None:
    """The caller asked for two nodes and must get two, not one.

    This is the whole reason the query over-fetches: the subject matches broad
    questions strongly and would otherwise take the nearest slot.
    """
    hits = [
        _hit("subject", "Subject", 0.10),
        _hit("a", "Metric", 0.20),
        _hit("b", "Technology", 0.30),
    ]

    with _stub(hits) as vdb:
        assert _matched_ids(_VECTOR, database_name="mem", owned=None, top_k=2) == [
            "a",
            "b",
        ]
    assert vdb.top_k is not None and vdb.top_k > 2


def test_no_more_rows_are_returned_than_were_asked_for() -> None:
    """Over-fetching is headroom for dropped subjects, not a wider search."""
    hits = [_hit(name, "Metric", 0.1) for name in ("a", "b", "c", "d", "e")]

    with _stub(hits):
        assert len(_matched_ids(_VECTOR, database_name="mem", owned=None, top_k=2)) == 2


def test_a_matching_path_contributes_both_of_its_endpoints() -> None:
    """A path vector matches a question that names the relation and neither
    end, so the ends have to be pulled in behind it."""
    with _stub([], paths=[_path_hit("project", "flask", 0.12)]):
        found = _matched_path_endpoints(
            _VECTOR, database_name="mem", owned=None, path_k=5
        )

    assert found == ["project", "flask"]


def test_path_endpoints_come_source_first() -> None:
    """The source of a supersedes is the current value and of a precedes the
    earlier event -- the half worth keeping when the budget runs out."""
    with _stub([], paths=[_path_hit("current", "stale", 0.1)]):
        found = _matched_path_endpoints(
            _VECTOR, database_name="mem", owned=None, path_k=5
        )

    assert found.index("current") < found.index("stale")


def test_an_endpoint_on_two_matching_paths_is_listed_once() -> None:
    paths = [_path_hit("a", "b", 0.1), _path_hit("a", "c", 0.2)]

    with _stub([], paths=paths):
        found = _matched_path_endpoints(
            _VECTOR, database_name="mem", owned=None, path_k=5
        )

    assert found == ["a", "b", "c"]


def _in(hit: dict, conversation_id: str) -> dict:
    hit["metadata"].update(database_name="mem", conversation_id=conversation_id)
    return hit


def test_another_owners_nodes_and_paths_are_not_matched() -> None:
    # More of theirs, and nearer, than either route's budget holds.
    nodes = [
        *(_in(_hit(f"theirs{n}", "Metric", 0.1), "t") for n in range(20)),
        _in(_hit("mine", "Metric", 0.2), "m"),
    ]
    paths = [
        *(_in(_path_hit(f"x{n}", "y", 0.1), "t") for n in range(50)),
        _in(_path_hit("a", "b", 0.2), "m"),
    ]
    owned = {("mem", "m")}

    with _stub(nodes, paths=paths):
        assert _matched_ids(_VECTOR, database_name="mem", owned=owned, top_k=1) == [
            "mine"
        ]
        assert _matched_path_endpoints(
            _VECTOR, database_name="mem", owned=owned, path_k=1
        ) == ["a", "b"]


def test_an_owner_with_no_transcripts_searches_nothing() -> None:
    from auto_ontology.retrieval.conversation.semantic_search import search_semantic

    module = "auto_ontology.retrieval.conversation.semantic_search"
    with (
        patch(f"{module}.owned_transcripts", return_value=set()),
        patch(f"{module}.embed_query") as embedded,
    ):
        hits = search_semantic("rate limit", database_name=None, owner="u1")

    assert hits.turns == [] and hits.nodes == []
    embedded.assert_not_called()


def test_the_path_route_can_be_switched_off() -> None:
    with _stub([], paths=[_path_hit("a", "b", 0.1)]):
        assert (
            _matched_path_endpoints(_VECTOR, database_name="mem", owned=None, path_k=0)
            == []
        )


def _node(conversation_id: str, *turn_indexes: int) -> dict[str, Any]:
    return {"conversation_id": conversation_id, "turn_indexes": list(turn_indexes)}


def test_turns_are_taken_breadth_first_across_attributes() -> None:
    """One from each before a second from any.

    The case this route exists for -- an interval between two events -- needs
    one turn from each of two attributes. Depth-first would spend the budget
    inside the first and answer that the second was never mentioned.
    """
    attributes = [_node("1", 10, 11, 12), _node("1", 40)]

    picked = _node_turns(attributes, limit=2)

    assert sorted(index for _, index in picked) == [10, 40]


def test_each_cited_turn_is_taken_on_its_own() -> None:
    """Not everything from an attribute's first turn to its last.

    An attribute about a revised quota cites the original turn and the
    revision, which is the point of it; one span across the pair would read
    everything in between.
    """
    assert _node_turns([_node("1", 12, 48)], limit=10) == [("1", 12), ("1", 48)]


def _turn(turn_index: int, distance: float | None) -> TurnHit:
    return TurnHit(
        conversation_id="1",
        turn_index=turn_index,
        session_index=None,
        time_anchor=None,
        question="q",
        answer="a",
        distance=distance,
    )


def test_the_two_routes_are_ranked_in_turn_rather_than_against_each_other() -> None:
    """A distance and a position in a walk are not the same quantity.

    So the node route's first goes first, then the vector route's, and so on.
    Scoring them on one scale would mean inventing a conversion neither route
    reports.
    """
    turns = {("1", index): _turn(index, None) for index in (5, 9)}
    turns |= {("1", 2): _turn(2, 0.1), ("1", 7): _turn(7, 0.4)}

    order = _by_relevance([("1", 9), ("1", 5)], turns)

    assert order == [("1", 9), ("1", 2), ("1", 5), ("1", 7)]


def test_a_widened_neighbour_is_not_ranked_at_all() -> None:
    """It matched nothing. It is here because the turn beside it did."""
    turns = {("1", 4): _turn(4, None), ("1", 5): _turn(5, 0.2)}

    assert _by_relevance([], turns) == [("1", 5)]


def test_a_turn_both_routes_found_is_ranked_once() -> None:
    turns = {("1", 3): _turn(3, 0.2)}

    assert _by_relevance([("1", 3)], turns) == [("1", 3)]


#: Turns 3, 18 and 20 on March 15, 30 on April 5, 80 on April 25, 90 undated.
_ANCHORS = {
    ("1", 3): "March-15-2024",
    ("1", 18): "March-15-2024",
    ("1", 20): "March-15-2024",
    ("1", 30): "April-05-2024",
    ("1", 80): "April-25-2024",
    ("1", 90): None,
}
_BOUNDS = recorded_by(_ANCHORS)
_APRIL_1 = RecordedCutoff(date(2024, 4, 1), inclusive=True)


def _graph_node(row_id: str, turns: list[int]) -> dict[str, Any]:
    return {"id": row_id, "conversation_id": "1", "turn_indexes": turns}


def _edge(
    source: str, target: str, role: str = "supersedes", turns: list[int] | None = None
) -> dict[str, Any]:
    return {
        "source_id": source,
        "target_id": target,
        "role": role,
        "turn_indexes": turns or [],
        "source_turns": [],
        "target_turns": [],
    }


def test_a_node_said_only_by_the_cutoff_is_kept_whole() -> None:
    nodes, _ = _within_cutoff([_graph_node("python", [3, 20])], [], _BOUNDS, _APRIL_1)

    assert nodes == [_graph_node("python", [3, 20])]


def test_a_node_also_cited_after_the_cutoff_is_dropped_without_sources() -> None:
    # Built before descriptions recorded their sources: the description was
    # written from turn 80 as well, and nothing says which words came from
    # which turn.
    node = {
        **_graph_node("hashing", [3, 80]),
        "description": "bcrypt, then Argon2 from April 25",
    }

    nodes, _ = _within_cutoff([node], [], _BOUNDS, _APRIL_1)

    assert nodes == []


def test_a_dropped_node_still_leads_the_search_to_its_early_turns() -> None:
    # The node leaves the note, but turn 3 is raw text from before the cutoff
    # and the node is what matched; the vector route finds nothing here.
    from auto_ontology.retrieval.conversation.semantic_search import search_semantic

    node = {
        **_graph_node("hashing", [3, 80]),
        "name": "password hashing",
        "description": "bcrypt, then Argon2 from April 25",
    }

    def turns_in(
        database_name: str, *, owner: str, spans: list
    ) -> list[dict[str, Any]]:
        return [
            {
                "conversation_id": conversation_id,
                "turn_index": index,
                "session_index": None,
                "time_anchor": _ANCHORS.get((conversation_id, index)),
                "question": f"q{index}",
                "answer": f"a{index}",
            }
            for conversation_id, first, last in spans
            for index in range(first, last + 1)
        ]

    module = "auto_ontology.retrieval.conversation.semantic_search"
    store = f"{module}.semantic_store"
    with (
        _stub([_hit("hashing", "concept", 0.1)]),
        patch(f"{store}.fetch_nodes", return_value=[node]),
        patch(f"{store}.fetch_edges", return_value=[]),
        patch(f"{store}.fetch_half_edges", return_value=[]),
        patch(f"{module}.turn_anchors", return_value=_ANCHORS),
        patch(f"{module}.fetch_turns", side_effect=turns_in),
        patch(f"{module}.search_turns", return_value=[]),
        patch(f"{module}.owned_transcripts", return_value=None),
    ):
        hits = search_semantic(
            "hashing", database_name="mem", owner="u1", cutoff=_APRIL_1
        )

    assert "Argon2" not in hits.note
    assert hits.nodes == []
    assert [hit.turn_index for hit in hits.turns] == [3]
    assert hits.withheld_turns == [("1", 80)]
    assert hits.withheld_entries == 1


def test_a_node_said_only_after_the_cutoff_is_dropped() -> None:
    nodes, _ = _within_cutoff([_graph_node("late", [30, 80])], [], _BOUNDS, _APRIL_1)

    assert nodes == []


def test_an_undated_turn_followed_by_one_in_time_counts() -> None:
    anchors = {**_ANCHORS, ("1", 2): None}

    nodes, _ = _within_cutoff(
        [_graph_node("early", [2])], [], recorded_by(anchors), _APRIL_1
    )

    assert nodes == [_graph_node("early", [2])]


def test_a_node_resting_only_on_undated_turns_is_dropped() -> None:
    nodes, _ = _within_cutoff([_graph_node("undated", [90])], [], _BOUNDS, _APRIL_1)

    assert nodes == []


def test_a_revision_made_after_the_cutoff_is_dropped_and_the_old_value_stays() -> None:
    nodes, edges = _within_cutoff(
        [_graph_node("cap 4800", [80]), _graph_node("cap 3000", [3])],
        [_edge("cap 4800", "cap 3000")],
        _BOUNDS,
        _APRIL_1,
    )

    assert [node["id"] for node in nodes] == ["cap 3000"]
    assert edges == []


def test_an_edge_to_a_node_also_cited_later_is_dropped_with_it() -> None:
    nodes, edges = _within_cutoff(
        [_graph_node("python", [3, 80]), _graph_node("python 3.11.2", [18])],
        [_edge("python", "python 3.11.2")],
        _BOUNDS,
        _APRIL_1,
    )

    assert [node["id"] for node in nodes] == ["python 3.11.2"]
    assert edges == []


def test_an_edge_citing_a_late_turn_among_early_ones_is_dropped() -> None:
    _, edges = _within_cutoff(
        [_graph_node("api", [3]), _graph_node("jest", [18])],
        [_edge("api", "jest", role="tested_with", turns=[20, 80])],
        _BOUNDS,
        _APRIL_1,
    )

    assert edges == []


def test_an_edge_stated_only_after_the_cutoff_is_dropped() -> None:
    _, edges = _within_cutoff(
        [_graph_node("api", [3]), _graph_node("jest", [18])],
        [_edge("api", "jest", role="tested_with", turns=[80])],
        _BOUNDS,
        _APRIL_1,
    )

    assert edges == []


def test_an_edge_citing_no_turns_is_dropped_even_when_both_ends_stay() -> None:
    # Extraction leaves an edge uncited when its quote is not found; nothing
    # then says when the relationship was stated.
    nodes, edges = _within_cutoff(
        [_graph_node("auth service", [3]), _graph_node("bcrypt", [18])],
        [_edge("auth service", "bcrypt", role="migrated_from")],
        _BOUNDS,
        _APRIL_1,
    )

    assert len(nodes) == 2
    assert edges == []


def test_an_edge_carrying_its_ends_turns_stays_when_both_ends_do() -> None:
    # As relate and derive write them.
    _, edges = _within_cutoff(
        [_graph_node("a", [3]), _graph_node("b", [18])],
        [_edge("a", "b", role="precedes", turns=[3, 18])],
        _BOUNDS,
        _APRIL_1,
    )

    assert len(edges) == 1


def _sourced_node(
    row_id: str, kinds: list[str], *pieces: tuple[str, list[int]]
) -> dict[str, Any]:
    """A node whose description is *pieces* joined, each with its turns."""
    turns = sorted({index for _text, indexes in pieces for index in indexes})
    return {
        **_graph_node(row_id, turns),
        "name": row_id,
        "kinds": kinds,
        "description": " ".join(text for text, _indexes in pieces) or None,
        "description_sources": [
            {"text": text, "turn_indexes": indexes} for text, indexes in pieces
        ],
        "evidence": "we hash the passwords",
        "occurred_on": date(2024, 4, 25),
        "attribute_key": "algorithm",
        "value": "argon2",
    }


def test_a_node_cited_on_both_sides_keeps_what_was_said_by_the_cutoff() -> None:
    node = _sourced_node(
        "hashing",
        ["object"],
        ("Passwords are hashed with bcrypt.", [3]),
        ("Switched to Argon2 on April 25.", [80]),
    )

    nodes, _ = _within_cutoff([node], [], _BOUNDS, _APRIL_1)

    assert nodes == [
        {
            **node,
            "turn_indexes": [3],
            "description": "Passwords are hashed with bcrypt.",
            "description_sources": [
                {"text": "Passwords are hashed with bcrypt.", "turn_indexes": [3]}
            ],
            # None records its turn, and any could be April's.
            "evidence": None,
            "occurred_on": None,
            "attribute_key": None,
            "value": None,
        }
    ]


def test_a_trimmed_node_shows_no_property_value_in_the_graph() -> None:
    node = _sourced_node(
        "hashing",
        ["object"],
        ("Passwords are hashed with bcrypt.", [3]),
        ("Switched to Argon2 on April 25.", [80]),
    )

    nodes, _ = _within_cutoff([node], [], _BOUNDS, _APRIL_1)

    assert "argon2" not in graph_text(nodes, [])


def test_a_piece_written_from_both_sides_of_the_cutoff_is_left_out() -> None:
    node = _sourced_node(
        "hashing", ["object"], ("bcrypt, then Argon2 from April 25.", [3, 80])
    )

    nodes, _ = _within_cutoff([node], [], _BOUNDS, _APRIL_1)

    assert [(n["id"], n["turn_indexes"], n["description"]) for n in nodes] == [
        ("hashing", [3], None)
    ]
    assert nodes[0]["description_sources"] == []


def test_a_node_with_no_description_is_kept_by_name_across_the_cutoff() -> None:
    node = {**_sourced_node("hashing", ["object"]), "turn_indexes": [3, 80]}

    nodes, _ = _within_cutoff([node], [], _BOUNDS, _APRIL_1)

    assert [(n["id"], n["turn_indexes"], n["description"]) for n in nodes] == [
        ("hashing", [3], None)
    ]


def test_a_node_citing_only_early_turns_is_trimmed_when_its_text_rests_on_late() -> (
    None
):
    # Found on a real graph: a window of turns 34-36 spanned the cutoff, and
    # its node cited only the early turn.
    node = {
        **_sourced_node(
            "celsius", ["object"], ("Celsius, with a later rate limiter.", [3, 80])
        ),
        "turn_indexes": [3],
    }

    nodes, _ = _within_cutoff([node], [], _BOUNDS, _APRIL_1)

    assert [(n["id"], n["turn_indexes"], n["description"]) for n in nodes] == [
        ("celsius", [3], None)
    ]


def test_a_statement_citing_only_early_turns_is_dropped_when_its_text_rests_on_late() -> (
    None
):
    node = {
        **_sourced_node("cap", ["fact"], ("The cap is 3000, raised later.", [3, 80])),
        "turn_indexes": [3],
    }

    nodes, _ = _within_cutoff([node], [], _BOUNDS, _APRIL_1)

    assert nodes == []


def test_a_statement_cited_on_both_sides_is_dropped_even_with_sources() -> None:
    # Its value is its identity, and no source says which turn the value is
    # from.
    node = _sourced_node(
        "cap", ["fact"], ("The cap is 3000.", [3]), ("Confirmed again.", [80])
    )

    nodes, _ = _within_cutoff([node], [], _BOUNDS, _APRIL_1)

    assert nodes == []


def test_a_sourced_node_said_only_after_the_cutoff_is_dropped() -> None:
    node = _sourced_node("late", ["object"], ("Said in April.", [30, 80]))

    nodes, _ = _within_cutoff([node], [], _BOUNDS, _APRIL_1)

    assert nodes == []


def test_an_edge_to_a_trimmed_node_stays_and_shows_it_trimmed() -> None:
    hashing = _sourced_node(
        "hashing",
        ["object"],
        ("Passwords are hashed with bcrypt.", [3]),
        ("Switched to Argon2 on April 25.", [80]),
    )
    edge = {
        **_edge("auth service", "hashing", role="built_with", turns=[3]),
        "target_description": hashing["description"],
        "target_turns": [3, 80],
        "target_occurred_on": date(2024, 4, 25),
    }

    nodes, edges = _within_cutoff(
        [_graph_node("auth service", [3]), hashing], [edge], _BOUNDS, _APRIL_1
    )

    assert [node["id"] for node in nodes] == ["auth service", "hashing"]
    assert edges == [
        {
            **edge,
            "target_description": "Passwords are hashed with bcrypt.",
            "target_turns": [3],
            "target_occurred_on": None,
        }
    ]


def test_a_trimmed_node_reaches_the_note_without_its_late_text() -> None:
    from auto_ontology.retrieval.conversation.semantic_search import search_semantic

    node = _sourced_node(
        "hashing",
        ["object"],
        ("Passwords are hashed with bcrypt.", [3]),
        ("Switched to Argon2 on April 25.", [80]),
    )

    module = "auto_ontology.retrieval.conversation.semantic_search"
    store = f"{module}.semantic_store"
    with (
        _stub([_hit("hashing", "concept", 0.1)]),
        patch(f"{store}.fetch_nodes", return_value=[node]),
        patch(f"{store}.fetch_edges", return_value=[]),
        patch(f"{store}.fetch_half_edges", return_value=[]),
        patch(f"{store}.session_index_by_turn", return_value={}),
        patch(f"{module}.turn_anchors", return_value=_ANCHORS),
        patch(f"{module}.fetch_turns", return_value=[]),
        patch(f"{module}.search_turns", return_value=[]),
        patch(f"{module}.owned_transcripts", return_value=None),
    ):
        hits = search_semantic(
            "hashing", database_name="mem", owner="u1", cutoff=_APRIL_1
        )

    assert "bcrypt" in hits.note
    assert "Argon2" not in hits.note
    assert [n["turn_indexes"] for n in hits.nodes] == [[3]]
    assert hits.withheld_turns == [("1", 80)]
    assert hits.withheld_entries == 0
