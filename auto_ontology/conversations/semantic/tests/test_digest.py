# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Sequence
from datetime import date
from typing import Any

import pytest

from auto_ontology.conversations.semantic import digest
from auto_ontology.conversations.semantic.digest import (
    Digest,
    digest_listing,
    format_digests,
    spans_of,
    within,
)


@pytest.fixture(autouse=True)
def no_turns_past_the_notes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(digest, "last_turns", lambda *_, **__: {})


def _turn(index: int, session: int, size: int = 10, conversation: str = "c1") -> dict:
    return {
        "conversation_id": conversation,
        "turn_index": index,
        "session_index": session,
        "time_anchor": f"day {session}",
        "question": "q" * size,
        "answer": "a" * size,
    }


def test_spans_never_cross_a_session_or_a_conversation() -> None:
    turns = [_turn(0, 0), _turn(1, 0), _turn(2, 1), _turn(0, 0, conversation="c2")]

    spans = spans_of(turns)

    assert [(s.conversation_id, s.first_turn, s.last_turn) for s in spans] == [
        ("c1", 0, 1),
        ("c1", 2, 2),
        ("c2", 0, 0),
    ]
    assert spans[1].time_anchor == "day 1"


def test_a_long_session_is_cut_before_the_turn_that_overflows() -> None:
    turns = [_turn(i, 0, size=30) for i in range(5)]

    spans = spans_of(turns, limit=130)

    assert [(s.first_turn, s.last_turn) for s in spans] == [(0, 1), (2, 3), (4, 4)]


def test_one_turn_over_the_limit_is_still_a_span() -> None:
    assert len(spans_of([_turn(0, 0, size=500)], limit=100)) == 1


def test_the_span_text_numbers_every_turn() -> None:
    (span,) = spans_of([_turn(7, 0), _turn(8, 0)])

    assert span.text().startswith("[7] USER: ")
    assert "\n\n[8] USER: " in span.text()


def _digest(first: int, note: str, session: int = 0) -> Digest:
    return Digest("c1", session, first, first + 9, "March-15-2024", note)


def test_notes_are_headed_by_session_turns_and_date() -> None:
    text = format_digests([_digest(0, "[2] User chose Flask.")], 10_000)

    assert "Session 1, turns 0-9 (March-15-2024):\n[2] User chose Flask." in text
    assert "Conversation c1" not in text


def test_over_the_limit_every_note_is_shortened_not_the_last_dropped() -> None:
    long = "\n".join(f"[{i}] something that happened" for i in range(200))
    digests = [_digest(0, long), _digest(10, long, session=1)]

    text = format_digests(digests, 3_000)

    assert len(text) <= 3_000
    assert "Session 1," in text and "Session 2," in text
    assert text.count("[...]") == 2


def test_no_notes_says_to_search() -> None:
    assert "purpose=conversation" in format_digests([], 10_000)


def _dated(first: int, anchor: str | None) -> Digest:
    return Digest("c1", first, first, first, anchor, f"[{first}] note")


DATED = [
    _dated(0, "November-03-2026"),
    _dated(1, "November-04-2026"),
    _dated(2, "November-04-2026"),
    _dated(3, "November-05-2026"),
    _dated(4, None),
]


def test_a_range_keeps_both_end_days_and_drops_undated_notes() -> None:
    kept = within(DATED, date(2026, 11, 4), date(2026, 11, 5))

    assert [d.first_turn for d in kept] == [1, 2, 3]
    assert [d.first_turn for d in within(DATED, None, date(2026, 11, 3))] == [0]


def test_a_listing_for_one_day_holds_only_that_day(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(digest, "fetch_digests", lambda *_, **__: DATED)

    text = digest_listing(
        "db", 10_000, owner="u1", start="2026-11-04", end="2026-11-04"
    )

    assert "[1] note" in text and "[2] note" in text
    assert "[0] note" not in text and "[3] note" not in text


def test_no_dates_lists_every_note(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(digest, "fetch_digests", lambda *_, **__: DATED)

    assert digest_listing("db", 10_000, owner="u1").count(" note") == len(DATED)


def test_an_empty_range_says_where_the_notes_are(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(digest, "fetch_digests", lambda *_, **__: DATED)

    text = digest_listing(
        "db", 10_000, owner="u1", start="2025-11-04", end="2025-11-04"
    )

    assert text.startswith("No notes are dated from 2025-11-04 through 2025-11-04")
    assert "2026-11-03 to 2026-11-05" in text


def _long(first: int, day: int, level: int = 0, until: int | None = None) -> Digest:
    return Digest(
        "c1",
        None,
        first,
        first,
        f"November-{day:02d}-2026",
        f"[{first}] level {level} " + "x" * 900,
        until_anchor=f"November-{until:02d}-2026" if until else None,
        level=level,
    )


TREE = [_long(i, 1 + i // 4) for i in range(20)] + [
    _long(0, 1, level=1, until=3),
    _long(10, 3, level=1, until=5),
]


def test_notes_that_fit_twice_over_are_listed_not_their_level_above() -> None:
    assert {d.level for d in digest.deepest_fitting(TREE, 10_000)} == {0}


def test_notes_cut_past_half_give_way_to_the_level_above() -> None:
    chosen = digest.deepest_fitting(TREE, 5_000)

    assert [d.first_turn for d in chosen] == [0, 10] and {d.level for d in chosen} == {
        1
    }


def test_a_range_on_a_condensed_note_lists_the_notes_under_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(digest, "fetch_digests", lambda *_, **__: TREE)

    whole = digest_listing("db", 5_000, owner="u1")
    one_day = digest_listing(
        "db", 5_000, owner="u1", start="2026-11-02", end="2026-11-02"
    )

    assert "level 1" in whole and "Pass a note's dates" in whole
    assert "(November-01-2026 to November-03-2026)" in whole
    assert "level 1" not in one_day and one_day.count("level 0") == 4


def test_opening_a_condensed_note_too_long_to_fit_gives_the_notes_under_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    under = [_long(i, 1 + i // 30) for i in range(60)]
    above = [_long(0, 1, level=1, until=2)]
    monkeypatch.setattr(digest, "fetch_digests", lambda *_, **__: under + above)

    text = digest_listing(
        "db", 20_000, owner="u1", start="2026-11-01", end="2026-11-02"
    )

    assert len(text) <= 20_000
    assert "level 1" not in text and "level 0" in text


def test_notes_that_would_be_cut_too_thin_are_listed_as_headings() -> None:
    long = "\n".join(f"[{i}] something that happened" for i in range(80))
    digests = [_digest(i * 10, long, session=i) for i in range(300)]

    text = format_digests(digests, 24_000)

    assert len(text) <= 24_000 and digest.HEADINGS_ONLY in text
    assert "something that happened" not in text


def test_a_conversation_built_alone_is_condensed_for_the_ones_beside_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def condense(run: Sequence[Digest]) -> Digest:
        return Digest(
            run[0].conversation_id, None, 0, 0, None, "x" * 900, level=run[0].level + 1
        )

    monkeypatch.setattr(digest, "_condense", condense)
    notes = [_of("new", i) for i in range(10)]

    assert digest.levels_above(notes, budget=24_000) == []
    assert digest.levels_above(notes, budget=24_000, others=45_000)


def test_the_others_are_measured_at_their_top_level(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stored = (
        [_of("a", i) for i in range(10)]
        + [_of("a", 0, level=1)]
        + [_of("b", 0)]
        + [_of("new", i) for i in range(5)]
    )
    monkeypatch.setattr(digest, "fetch_digests", lambda *_, **__: stored)

    size = digest._others_size("db", [("new", 0, 0)])

    assert size == digest._listing_size([stored[10]]) + digest._listing_size(
        [stored[11]]
    )


def test_a_condensed_note_overlapping_a_range_is_in_it() -> None:
    kept = within(TREE[-2:], date(2026, 11, 2), date(2026, 11, 2))

    assert [d.first_turn for d in kept] == [0]


def test_runs_fit_the_budget_and_hold_at_least_two_notes() -> None:
    notes = [_long(i, 1) for i in range(30)]

    runs = digest.groups_of(notes, budget=10_000)

    assert len(runs) == 5 and all(len(r) == 6 for r in runs)
    assert all(len(r) >= 2 for r in digest.groups_of(notes[:3], budget=100_000))


def test_notes_that_fit_get_no_level_above(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(_: Sequence[Digest]) -> Digest:
        raise AssertionError("condensed notes that fit")

    monkeypatch.setattr(digest, "_condense", fail)

    assert digest.levels_above([_long(i, 1) for i in range(10)]) == []


def test_levels_are_added_until_one_fits(monkeypatch: pytest.MonkeyPatch) -> None:
    def condense(run: Sequence[Digest]) -> Digest:
        first, last = run[0], run[-1]
        return Digest(
            "c1",
            None,
            first.first_turn,
            last.last_turn,
            first.time_anchor,
            "x" * 900,
            until_anchor=last.time_anchor,
            level=first.level + 1,
        )

    monkeypatch.setattr(digest, "_condense", condense)
    monkeypatch.setattr(digest, "SPAN_CHARS", 5_000)

    above = digest.levels_above([_long(i, 1) for i in range(200)], budget=6_000)

    assert {d.level for d in above} == {1, 2}
    top = [d for d in above if d.level == 2]
    assert digest._listing_size(top) <= 6_000 * digest.STRETCH
    assert top[0].first_turn == 0 and top[-1].last_turn == 199


def test_a_condensed_note_runs_from_its_earliest_to_its_latest_day() -> None:
    run = [_long(0, 5), _long(1, 2), _long(2, 9), _long(3, 4)]

    assert digest._span_of_days(run) == ("November-02-2026", "November-09-2026")


def test_a_span_runs_from_its_earliest_to_its_latest_turn() -> None:
    turns = [_turn(i, 0) for i in range(3)]
    for turn, day in zip(
        turns, ("November-05-2026", "November-02-2026", "November-09-2026")
    ):
        turn["time_anchor"] = day

    (span,) = spans_of(turns)

    assert (span.time_anchor, span.until_anchor) == (
        "November-02-2026",
        "November-09-2026",
    )


def test_a_span_on_one_day_has_no_end_day() -> None:
    turns = [_turn(i, 0) for i in range(2)]
    for turn in turns:
        turn["time_anchor"] = "November-05-2026"

    (span,) = spans_of(turns)

    assert (span.time_anchor, span.until_anchor) == ("November-05-2026", None)


@pytest.mark.parametrize("limit", [400, 700, 1_000, 2_500, 9_000])
def test_a_listing_never_exceeds_its_limit(limit: int) -> None:
    long = "\n".join(f"[{i}] something that happened" for i in range(40))
    digests = [_digest(i * 10, long, session=i) for i in range(30)]

    assert len(format_digests(digests, limit)) <= limit


def test_headings_over_the_limit_say_how_many_notes_are_left_out() -> None:
    digests = [_digest(i * 10, "[1] x", session=i) for i in range(200)]

    text = format_digests(digests, 1_000)

    assert len(text) <= 1_000
    assert digest.HEADINGS_ONLY in text and "more notes to fit" in text
    assert text.startswith("Notes on what")


def test_notes_cut_to_nothing_are_listed_as_headings_only() -> None:
    digests = [_digest(i * 10, "[1] a short note", session=i) for i in range(40)]
    fixed = len(digest._HEADING) + sum(
        len(h) + 3 + len(digest._CUT) for h, _ in map(digest._block, digests)
    )

    text = format_digests(digests, fixed + 20)

    assert digest.HEADINGS_ONLY in text and "a short note" not in text


def _of(conversation: str, first: int, level: int = 0, size: int = 900) -> Digest:
    return Digest(
        conversation, None, first, first, "November-01-2026", "x" * size, level=level
    )


def test_a_small_conversation_stays_beside_a_large_one() -> None:
    large = [_of("big", i) for i in range(40)] + [_of("big", 0, level=1)]
    small = [_of("small", 0, size=200)]

    chosen = digest.deepest_fitting(large + small, 5_000)

    assert {(d.conversation_id, d.level) for d in chosen} == {("big", 1), ("small", 0)}


def test_the_largest_conversation_is_condensed_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def condense(run: Sequence[Digest]) -> Digest:
        return Digest(
            run[0].conversation_id,
            None,
            run[0].first_turn,
            run[-1].last_turn,
            run[0].time_anchor,
            "x" * 900,
            level=run[0].level + 1,
        )

    monkeypatch.setattr(digest, "_condense", condense)
    notes = [_of("big", i) for i in range(30)] + [_of(f"s{i}", 0) for i in range(5)]

    above = digest.levels_above(notes, budget=10_000)

    assert above and {d.conversation_id for d in above} == {"big"}


def test_many_conversations_that_fit_alone_are_condensed_together(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def condense(run: Sequence[Digest]) -> Digest:
        return Digest(
            run[0].conversation_id, None, 0, 0, None, "x" * 300, level=run[0].level + 1
        )

    monkeypatch.setattr(digest, "_condense", condense)
    notes = [_of(f"c{c}", i) for c in range(10) for i in range(4)]

    above = digest.levels_above(notes, budget=5_000)

    tops = {d.conversation_id: d for d in above}
    rest = {d.conversation_id for d in notes} - set(tops)
    total = sum(
        digest._listing_size([d for d in notes if d.conversation_id == c]) for c in rest
    ) + digest._listing_size(list(tops.values()))
    assert above and total <= 5_000 * digest.STRETCH


def test_a_full_rebuild_replaces_every_note_of_the_database(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stored = {}
    monkeypatch.setattr(digest, "_database_id", lambda _: "db-1")
    monkeypatch.setattr(digest, "fetch_turns", lambda _, spans, **__: [])
    monkeypatch.setattr(
        digest, "_store", lambda *args, **kwargs: stored.update(kwargs) or True
    )

    digest.build_digests("db")

    assert stored["everything"] is True


def test_a_rebuild_of_one_conversation_replaces_only_its_notes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stored, asked = {}, []
    monkeypatch.setattr(digest, "_database_id", lambda _: "db-1")
    monkeypatch.setattr(digest, "_others_size", lambda *_: 0)
    monkeypatch.setattr(
        digest, "fetch_turns", lambda _, spans, **__: asked.extend(spans) or []
    )
    monkeypatch.setattr(digest, "_store", lambda *a, **k: stored.update(k) or True)

    assert digest.build_digests("db", conversation_ids=["c1"]) == 0
    assert [c for c, _, _ in asked] == ["c1"]
    assert stored["everything"] is False and list(stored["conversation_ids"]) == ["c1"]


def _reaching(monkeypatch: pytest.MonkeyPatch, **last: int) -> None:
    """The stored notes are :data:`DATED`'s; the turns go as far as *last*."""
    monkeypatch.setattr(digest, "fetch_digests", lambda *_, **__: DATED)
    monkeypatch.setattr(digest, "last_turns", lambda *_, **__: last)


def test_a_listing_says_where_its_notes_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    last = max(d.last_turn for d in DATED)
    _reaching(monkeypatch, c1=last)
    level = digest_listing("db", 10_000, owner="u1")
    _reaching(monkeypatch, c1=last + 1)

    behind = digest_listing("db", 10_000, owner="u1")
    none_dated = digest_listing("db", 10_000, owner="u1", start="2031-01-01")

    assert "No notes are written yet" not in level
    said = f"No notes are written yet on the turns after turn {last}."
    assert behind.startswith(level) and said in behind
    assert none_dated.startswith("No notes are dated") and said in none_dated
    for limit in (400, 900):
        assert len(digest_listing("db", limit, owner="u1")) <= limit


def test_where_the_notes_stop_never_crowds_them_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Long names and a small limit: the line goes before the notes do."""
    names = [f"{'x' * 60}/{'y' * 60}{i}" for i in range(7)]
    notes = [Digest(name, 0, 0, 3, None, "[0] x") for name in names]
    monkeypatch.setattr(digest, "fetch_digests", lambda *_, **__: notes)
    monkeypatch.setattr(digest, "last_turns", lambda *_, **__: dict.fromkeys(names, 4))

    for limit in (300, 600, 1_000, 2_000):
        assert len(digest_listing("db", limit, owner="u1")) <= limit
    assert "No notes are written yet" not in digest_listing("db", 600, owner="u1")
    assert "No notes are written yet" in digest_listing("db", 10_000, owner="u1")


def test_only_the_transcripts_behind_are_named(monkeypatch: pytest.MonkeyPatch) -> None:
    notes = [Digest(f"c{i}", 0, 0, 3, None, "[0] x") for i in range(9)]

    monkeypatch.setattr(
        digest,
        "last_turns",
        lambda *_, **__: {f"c{i}": 3 if i == 0 else 4 for i in range(9)},
    )
    line = digest._not_yet_noted(None, "u1", notes)

    assert "conversation c0" not in line
    assert "on the turns in conversation c1 after turn 3, in conversation c2 " in line
    assert "in conversation c5 after turn 3 and in 3 more." in line
    assert "c6" not in line


def test_a_transcript_with_no_note_is_named_beside_the_noted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unnamed, the line would read as the whole list of what is missing."""
    last = max(d.last_turn for d in DATED)
    _reaching(monkeypatch, c1=last, c2=0)
    only_new = digest_listing("db", 10_000, owner="u1")
    # The noted one deleted between the two reads.
    _reaching(monkeypatch, c2=0)
    only_left = digest_listing("db", 10_000, owner="u1")
    _reaching(monkeypatch, c1=last + 1, c2=0)
    both = digest_listing("db", 10_000, owner="u1")

    assert "on the turns in conversation c2. Search" in only_new
    assert "on the turns in conversation c2. Search" in only_left
    assert f"in conversation c1 after turn {last}, in conversation c2. Search" in both


@pytest.mark.parametrize(
    ("now", "changed"),
    [
        ({"c1": [0, 2]}, set()),
        ({"c1": [0, 2, 3]}, set()),
        ({"c1": [0]}, {"c1"}),
        ({"c1": [0, 1, 2]}, {"c1"}),
        ({}, {"c1"}),
        ({"c1": [0, 2], "c2": [0]}, {"c2"}),
    ],
    ids=["same", "longer", "shorter", "one put between", "gone", "another came"],
)
def test_a_transcript_changed_unless_its_turns_only_have_more_after_them(
    now: dict[str, list[int]], changed: set[str]
) -> None:
    read = [_turn(i, 0) for i in (0, 2)]
    stored = [_turn(i, 0, conversation=c) for c, said in now.items() for i in said]

    assert digest._changed(read, stored) == changed


def test_not_knowing_how_far_the_turns_go_costs_no_notes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def down(*_: Any, **__: Any) -> dict[str, int]:
        raise RuntimeError("store down")

    monkeypatch.setattr(digest, "last_turns", down)

    assert digest._not_yet_noted("db", "u1", DATED) == ""


@pytest.fixture
def written(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """A build of two sessions of two turns: the spans asked for, the notes stored."""
    seen: dict[str, Any] = {"asked": [], "stored": [], "before": []}

    def write(span: digest.Span) -> Digest:
        seen["asked"].append((span.first_turn, span.last_turn))
        return Digest(
            "c1",
            span.session_index,
            span.first_turn,
            span.last_turn,
            span.time_anchor,
            "new",
        )

    def store(_id: str, _name: str, digests: Sequence[Digest], **_: Any) -> bool:
        seen["stored"] = list(digests)
        return True

    monkeypatch.setattr(digest, "_database_id", lambda _: "db-1")
    monkeypatch.setattr(digest, "_others_size", lambda *_: 0)
    turns = [{**_turn(i, i // 2), "time_anchor": None} for i in range(4)]
    monkeypatch.setattr(digest, "fetch_turns", lambda *_, **__: turns)
    monkeypatch.setattr(digest, "fetch_digests", lambda *_, **__: seen["before"])
    monkeypatch.setattr(digest, "_write_note", write)
    monkeypatch.setattr(digest, "_store", store)
    return seen


def test_a_note_on_the_same_turns_is_kept_when_asked(written: dict[str, Any]) -> None:
    kept = Digest("c1", 0, 0, 1, None, "[0] as it was")
    written["before"] = [kept]

    assert digest.build_digests("db", conversation_ids=["c1"], reuse_notes=True) == 2

    assert written["asked"] == [(2, 3)]
    assert written["stored"][0] is kept
    assert [d.first_turn for d in written["stored"]] == [0, 2]


def test_every_note_is_written_again_unless_asked(written: dict[str, Any]) -> None:
    written["before"] = [Digest("c1", 0, 0, 1, None, "[0] as it was")]

    digest.build_digests("db", conversation_ids=["c1"])

    assert sorted(written["asked"]) == [(0, 1), (2, 3)]


@pytest.mark.parametrize(
    "stored",
    [
        Digest("c2", 0, 0, 1, None, "another transcript's"),
        Digest("c1", 1, 0, 1, None, "another session's"),
        Digest("c1", 0, 0, 0, None, "on fewer turns"),
        Digest("c1", 0, 0, 1, "March-15-2024", "dated otherwise"),
        Digest("c1", 0, 0, 1, None, "ending otherwise", until_anchor="March-16-2024"),
        Digest("c1", 0, 0, 1, None, "condensed", level=1),
        Digest("c1", 0, 0, 1, None, ""),
    ],
)
def test_a_note_on_anything_else_is_not_kept(
    written: dict[str, Any], stored: Digest
) -> None:
    written["before"] = [stored]

    digest.build_digests("db", conversation_ids=["c1"], reuse_notes=True)

    assert sorted(written["asked"]) == [(0, 1), (2, 3)]


def test_the_levels_above_kept_notes_are_condensed_again(
    written: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    kept = Digest("c1", 0, 0, 1, None, "[0] as it was")
    written["before"] = [kept, Digest("c1", None, 0, 3, None, "old", level=1)]
    condensed: list[list[Digest]] = []

    def condense(notes: Sequence[Digest], **_: Any) -> list[Digest]:
        condensed.append(list(notes))
        return [Digest("c1", None, 0, 3, None, "again", level=1)]

    monkeypatch.setattr(digest, "levels_above", condense)

    digest.build_digests("db", conversation_ids=["c1"], reuse_notes=True)

    assert [d.note for d in condensed[0]] == ["[0] as it was", "new"]
    assert [d.note for d in written["stored"]] == ["[0] as it was", "new", "again"]


def test_a_reversed_range_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(digest, "fetch_digests", lambda *_, **__: DATED)

    assert digest_listing(
        "db", 10_000, owner="u1", start="2026-11-05", end="2026-11-03"
    ).startswith("Error: start 2026-11-05 is after end")


def test_an_unreadable_day_is_an_error_not_every_note(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(digest, "fetch_digests", lambda *_, **__: DATED)

    assert digest_listing("db", 10_000, owner="u1", end="early November").startswith(
        "Error: end must be one day"
    )
