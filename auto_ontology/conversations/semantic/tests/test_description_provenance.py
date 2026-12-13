# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A description is only as attributed as the turns its window cited.

A node's description has no attribution of its own: the note shows it under
the node's cited turns, and a recorded-time cutoff judges the node by them.
So a description may only be taken from a window that cited a turn for the
node in that same window. Text from a window whose citation did not resolve
-- no quote found, turn labels outside the window -- would otherwise be
carried under other turns' citations: shown as what an early turn said when
it was written from a later one, and admitted by a cutoff the later turn
would fail.
"""

from __future__ import annotations

import logging

import pytest

from auto_ontology.conversations.semantic import extract
from auto_ontology.conversations.semantic.consolidate import consolidate_graph
from auto_ontology.conversations.semantic.extract import (
    DescriptionSource,
    GraphExtractionResult,
    NodeDraft,
    NodeItem,
    extract_graph,
    normalise_name,
)
from auto_ontology.conversations.semantic.windows import Window

_MARCH = Window(
    turn_indexes=[3],
    texts=["We store the credentials with password hashing, that is settled."],
    anchors=["March-03-2024"],
)
_APRIL = Window(
    turn_indexes=[80],
    texts=["The deploy finished and the dashboard is green again today."],
    anchors=["April-11-2024"],
)

#: A quote long enough to be looked for, and in neither window's turns.
_UNRESOLVED_QUOTE = "we switched the hashing over to argon2 last week"


def _node(description: str, source_turns: list[int], evidence: str = "") -> NodeItem:
    return NodeItem(
        name="Password hashing",
        type="Technology",
        kinds=["object"],
        description=description,
        source_turns=source_turns,
        evidence=evidence,
    )


def _run(
    monkeypatch: pytest.MonkeyPatch, *results: GraphExtractionResult
) -> extract.GraphDraft:
    calls = iter(results)
    monkeypatch.setattr(extract, "_extract_window", lambda *_: next(calls))
    return extract_graph([_MARCH, _APRIL][: len(results)])


def test_a_fill_in_description_from_a_window_that_cited_nothing_is_not_carried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The reported case: March cites turn 3 with no description; April's
    window adds the Argon2 description but its citation does not resolve, so
    the node must not carry text no cited turn supports."""
    graph = _run(
        monkeypatch,
        GraphExtractionResult(nodes=[_node("", [3])]),
        GraphExtractionResult(
            nodes=[
                _node(
                    "Password hashing: switched to Argon2",
                    [3],
                    evidence=_UNRESOLVED_QUOTE,
                )
            ]
        ),
    )

    assert len(graph.nodes) == 1
    assert graph.nodes[0].turn_indexes == {3}
    assert graph.nodes[0].description == ""
    assert graph.nodes[0].description_sources == []


def test_descriptions_the_gate_drops_are_counted_in_the_log(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Counted before filtering, like the edge attribution report: how
    often the gate turns a description away is in the log, so a node left
    with only its name is a measured outcome, not a silent one."""
    with caplog.at_level(logging.INFO):
        _run(
            monkeypatch,
            GraphExtractionResult(nodes=[_node("", [3])]),
            GraphExtractionResult(
                nodes=[
                    _node(
                        "Password hashing: switched to Argon2",
                        [3],
                        evidence=_UNRESOLVED_QUOTE,
                    )
                ]
            ),
        )

    assert "dropped 1 description(s)" in caplog.text


def test_a_first_description_from_a_window_that_cited_nothing_is_not_carried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same hole at creation: a description written by a window that
    cited nothing resolvable is not kept for a later window's citation to
    carry."""
    graph = _run(
        monkeypatch,
        GraphExtractionResult(
            nodes=[
                _node(
                    "Password hashing with bcrypt, as first described",
                    [999],
                    evidence=_UNRESOLVED_QUOTE,
                )
            ]
        ),
        GraphExtractionResult(nodes=[_node("", [80])]),
    )

    assert len(graph.nodes) == 1
    assert graph.nodes[0].turn_indexes == {80}
    assert graph.nodes[0].description == ""


def test_a_fill_in_description_from_a_citing_window_is_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fill-in itself is wanted: a later window that both describes and
    cites the node still supplies the description the first window lacked.

    The node cites turns 3 and 80, but the text is recorded as written from
    turn 80 alone, so a cutoff between them does not show April's words as
    what the March turn said."""
    graph = _run(
        monkeypatch,
        GraphExtractionResult(nodes=[_node("", [3])]),
        GraphExtractionResult(
            nodes=[_node("Password hashing: switched to Argon2", [80])]
        ),
    )

    assert graph.nodes[0].description == "Password hashing: switched to Argon2"
    assert graph.nodes[0].turn_indexes == {3, 80}
    assert graph.nodes[0].description_sources == [
        DescriptionSource("Password hashing: switched to Argon2", (80,))
    ]


def test_the_first_description_wins_between_citing_windows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unchanged behaviour when every window cites: the first description
    still wins, because it was written with the introducing turn in view."""
    graph = _run(
        monkeypatch,
        GraphExtractionResult(nodes=[_node("Password hashing with bcrypt", [3])]),
        GraphExtractionResult(
            nodes=[_node("Password hashing: switched to Argon2", [80])]
        ),
    )

    assert graph.nodes[0].description == "Password hashing with bcrypt"
    assert graph.nodes[0].turn_indexes == {3, 80}
    assert graph.nodes[0].description_sources == [
        DescriptionSource("Password hashing with bcrypt", (3,))
    ]


def test_a_piece_is_sourced_from_every_turn_its_window_showed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A window spanning March and April that cites only March still wrote
    its text with April in view, so the piece rests on both turns and a
    March cutoff withholds it."""
    spanning = Window(
        turn_indexes=[3, 80],
        texts=[_MARCH.texts[0], _APRIL.texts[0]],
        anchors=[_MARCH.anchors[0], _APRIL.anchors[0]],
    )
    monkeypatch.setattr(
        extract,
        "_extract_window",
        lambda *_: GraphExtractionResult(
            nodes=[_node("Password hashing with bcrypt, Argon2 since April", [3])]
        ),
    )

    graph = extract_graph([spanning])

    assert graph.nodes[0].turn_indexes == {3}
    assert graph.nodes[0].description_sources == [
        DescriptionSource("Password hashing with bcrypt, Argon2 since April", (3, 80))
    ]


def test_a_quote_verified_citation_counts_as_provenance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A description whose window named no usable label is still attributed
    when its verbatim quote is found in one of the window's turns."""
    graph = _run(
        monkeypatch,
        GraphExtractionResult(
            nodes=[
                _node(
                    "Password hashing for the stored credentials",
                    [],
                    evidence="we store the credentials with password hashing",
                )
            ]
        ),
    )

    assert graph.nodes[0].description == "Password hashing for the stored credentials"
    assert graph.nodes[0].turn_indexes == {3}
    assert graph.nodes[0].verified_turn_indexes == {3}
    assert graph.nodes[0].description_sources == [
        DescriptionSource("Password hashing for the stored credentials", (3,))
    ]


def test_a_merged_node_carries_only_text_its_turns_support() -> None:
    """Consolidation unions the turns as it appends the descriptions, so the
    provenance the extractor established survives a merge: every part of the
    merged text was written from a turn the merged node now cites."""
    canonical = NodeDraft(
        name="API integration module",
        type="Feature",
        kinds=["object"],
        description="Talks to the billing API.",
        description_sources=[DescriptionSource("Talks to the billing API.", (3,))],
        turn_indexes={3},
    )
    duplicate = NodeDraft(
        name="API module",
        type="Feature",
        kinds=["object"],
        description="Retries failed calls.",
        description_sources=[DescriptionSource("Retries failed calls.", (80,))],
        turn_indexes={80},
    )
    graph = extract.GraphDraft(nodes=[canonical, duplicate], edges=[])
    vectors = {
        normalise_name("API integration module"): [1.0, 0.0],
        normalise_name("API module"): [0.99, 0.14],
    }

    merges = consolidate_graph(graph, vectors)

    assert len(merges) == 1
    assert len(graph.nodes) == 1
    merged = graph.nodes[0]
    assert merged.turn_indexes == {3, 80}
    assert "Talks to the billing API." in merged.description
    assert "Retries failed calls." in merged.description
    # Each piece keeps the turn it was written from, not the merged node's
    # whole list.
    assert merged.description_sources == [
        DescriptionSource("Talks to the billing API.", (3,)),
        DescriptionSource("Retries failed calls.", (80,)),
    ]
