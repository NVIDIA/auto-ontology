# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Calls that sent the whole transcript at once stay bounded on a 10M one."""

from __future__ import annotations

import pytest

from auto_ontology.conversations.semantic import keys, subject_agent, subjects
from auto_ontology.conversations.semantic.extract import NodeDraft


def thing(name: str, *turns: int, type: str = "Application") -> NodeDraft:
    return NodeDraft(name=name, type=type, kinds=["object"], turn_indexes=set(turns))


def reading(name: str, key: str, turn: int) -> NodeDraft:
    return NodeDraft(
        name=name,
        type="Metric",
        kinds=["state"],
        key=key,
        value="1",
        turn_indexes={turn},
    )


def test_every_thing_is_offered_without_a_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(subjects.THING_CAP_ENV, raising=False)
    things = [thing(f"t{i}", i) for i in range(50)]

    assert subjects.offered_things(things, [900], "", []) == things


def test_under_a_cap_the_named_people_and_nearby_come_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(subjects.THING_CAP_ENV, "3")
    far = [thing(f"far {i}", i) for i in range(10)]
    named = thing("Dispatch app", 5)
    person = thing("User", 1, type="Person")
    near = thing("Router", 960)
    things = [*far, named, person, near]

    offered = subjects.offered_things(
        things, [1000, 1009], "the dispatch app is slow", []
    )

    assert offered == [named, person, near]


def test_keys_are_split_by_subject_and_never_inside_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(keys, "BATCH_CHARS", 200)
    row = {"attribute_key": "latency_ms", "value": "1", "turn_indexes": [1]}
    candidates = {
        f"subject {i}": [dict(row), dict(row, attribute_key="lat")] for i in range(6)
    }

    batches = keys._batches(candidates)

    assert len(batches) > 1
    assert sorted(s for b in batches for s in b) == sorted(candidates)
    assert all(len(b[s]) == 2 for b in batches for s in b)


def test_a_small_transcript_reconciles_keys_in_one_call() -> None:
    row = {"attribute_key": "latency_ms", "value": "1", "turn_indexes": [1]}
    candidates = {f"subject {i}": [dict(row)] for i in range(6)}

    assert keys._batches(candidates) == [candidates]


def test_regrouping_is_split_by_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(subject_agent, "REGROUP_BATCH_CHARS", 300)
    candidates = {
        f"key_{i}": [reading(f"r{i}a", f"key_{i}", i), reading(f"r{i}b", f"key_{i}", i)]
        for i in range(5)
    }
    turn_text = {i: "x" * 100 for i in range(5)}

    batches = subject_agent._regroup_batches(candidates, {}, turn_text)

    assert len(batches) > 1
    assert [k for b in batches for k in b] == list(candidates)
