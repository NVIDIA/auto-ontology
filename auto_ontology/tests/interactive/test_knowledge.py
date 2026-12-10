# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from auto_ontology.retrieval.interactive.knowledge import _MAX_CHARS, SessionKnowledge

KB = """\
- Preservation Risk Index (PRI)
  Description: How at risk a site's remains are.
  Definition: PRI = (100 - preservation score) * risk factor
- Risk Factor
  Description: Weight per environmental hazard level.
  Definition: High = 1.5, Medium = 1.0, Low = 0.5
- Scan Coverage Ratio
  Description: Share of a site's area scanned.
  Definition: scanned area / site area"""

CHILDREN = {
    "Preservation Risk Index (PRI)": [
        "- Risk Factor\n  Definition: High = 1.5, Medium = 1.0, Low = 0.5"
    ]
}


def test_an_entry_named_in_the_query_comes_first_with_what_it_builds_on() -> None:
    kb = SessionKnowledge.from_formatted(KB, CHILDREN)

    text = kb.lookup("sites with a high preservation risk index (PRI)")

    first = text.split("\n\n")[0]
    assert first.startswith("- Preservation Risk Index (PRI)")
    assert "Definition: PRI = (100 - preservation score) * risk factor" in first
    assert "  Builds on:\n    - Risk Factor\n      Definition: High = 1.5" in first


def test_entries_are_ranked_by_shared_words_when_none_is_named() -> None:
    kb = SessionKnowledge.from_formatted(KB)

    hits = kb.search("what share of the area was scanned")

    assert [e.name for e in hits][0] == "Scan Coverage Ratio"


def test_a_short_name_matches_only_as_whole_words() -> None:
    kb = SessionKnowledge.from_formatted("- AI\n  Definition: artificial index")

    assert kb.search("maintain the records") == []
    assert [e.name for e in kb.search("the AI score")] == ["AI"]


def test_an_empty_query_lists_every_entry_name() -> None:
    kb = SessionKnowledge.from_formatted(KB)

    assert kb.lookup("") == (
        "3 knowledge entries:\n- Preservation Risk Index (PRI)\n- Risk Factor\n"
        "- Scan Coverage Ratio"
    )


def test_every_lookup_stays_within_the_character_budget() -> None:
    huge = "- Huge Metric\n  Definition: " + "x" * (_MAX_CHARS * 2)
    many = "\n".join(f"- Metric {i}\n  Definition: m{i}" for i in range(2000))

    assert len(SessionKnowledge.from_formatted(huge).lookup("huge metric")) == (
        _MAX_CHARS
    )
    listing = SessionKnowledge.from_formatted(many).lookup("")
    assert listing.startswith("2000 knowledge entries:\n- Metric 0\n")
    assert len(listing) <= _MAX_CHARS
    assert len(SessionKnowledge.from_formatted(many).lookup("metric")) <= _MAX_CHARS


def test_no_match_and_no_entries_say_so() -> None:
    assert "No knowledge entry matches" in SessionKnowledge.from_formatted(KB).lookup(
        "zebra"
    )
    assert (
        SessionKnowledge.from_formatted("").lookup("x")
        == "The knowledge base is empty."
    )
