# ABOUTME: Tests for rejudge_shared: grouping mapped columns by target, chunking large groups, and applying the joint
# ABOUTME: verdict back onto the reconciled rows (keep, change predicate, drop).
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import rejudge_shared as rj


def row(key: str, target: str, pred: str = "skos:relatedMatch") -> dict[str, str]:
    return {"subject_label": key, "object_label": target, "predicate_id": pred, "confidence": "0.5", "justification": "j"}


def test_groups_only_targets_with_more_than_two_columns() -> None:
    rows = [row("a", "T.x"), row("b", "T.x"), row("c", "T.x"), row("d", "T.y"), row("e", "T.y"), row("f", "", "NONE")]
    groups = rj.shared_groups(rows, min_columns=3)
    assert list(groups) == ["T.x"] and [r["subject_label"] for r in groups["T.x"]] == ["a", "b", "c"]


def test_apply_verdicts_changes_rows_and_marks_them() -> None:
    rows = [row("a", "T.x", "skos:exactMatch"), row("b", "T.x"), row("c", "T.x")]
    verdict = {"columns": [
        {"key": "a", "decision": "keep"},
        {"key": "b", "decision": "change", "predicate": "skos:narrowMatch", "reason": "narrower"},
        {"key": "c", "decision": "drop", "reason": "different concept"},
    ]}
    rj.apply_verdict(rows, verdict)
    by = {r["subject_label"]: r for r in rows}
    assert by["a"]["predicate_id"] == "skos:exactMatch" and by["a"]["n1_rejudged"] == "kept"
    assert by["b"]["predicate_id"] == "skos:narrowMatch" and by["b"]["n1_rejudged"] == "changed:skos:relatedMatch"
    assert by["c"]["predicate_id"] == "NONE" and by["c"]["object_label"] == "" and by["c"]["n1_rejudged"] == "dropped"
    assert "different concept" in by["c"]["justification"]


def test_chunks_of_large_groups() -> None:
    rows = [row(str(i), "T.x") for i in range(130)]
    assert [len(c) for c in rj.chunks(rows, 60)] == [60, 60, 10]
