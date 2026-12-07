# ABOUTME: Tests for second_judge: packet building for tiers T2 and T3 with pass identity hidden and candidates shuffled,
# ABOUTME: verdict merging into the reconciled rows, and the status assigned per tier and verdict.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import second_judge as sj


def rec(key: str, a: str, b: str, pred: str = "skos:relatedMatch") -> dict[str, str]:
    return {"subject_label": key, "subject_id": "F." + key, "object_label": a or b, "predicate_id": pred if (a or b) else "NONE",
            "confidence": "0.5", "a_target": a, "b_target": b, "a_confidence": "0.5", "b_confidence": "0.4",
            "justification": "j", "construct_class": "C1", "table": key.split(".")[0]}


def test_packets_hide_pass_identity_and_shuffle() -> None:
    rows = [rec("t.x", "Policy.policyNumber", "Policy.policyStatus")]
    tiers = {"F.t.x": "T2"}   # keyed by subject_id, as programme_stats.tiers returns
    defs = {"Policy.policyNumber": "the number", "Policy.policyStatus": "the status"}
    passes = {"a": {"t.x": {"predicate_id": "skos:exactMatch", "confidence": "0.5", "justification": "num"}},
              "b": {"t.x": {"predicate_id": "skos:relatedMatch", "confidence": "0.4", "justification": "stat"}}}
    packets = sj.build_packets(rows, tiers, passes, defs, {"Policy.policyNumber": 8}, {"t.x": "x column"}, seed=3, size=160)
    assert len(packets) == 1 and packets[0]["rows"][0]["key"] == "t.x"
    cands = packets[0]["rows"][0]["candidates"]
    assert {c["label"] for c in cands} == {"Policy.policyNumber", "Policy.policyStatus"}
    assert all("pass" not in str(c).lower() for c in cands)
    assert next(c for c in cands if c["label"] == "Policy.policyNumber")["recurrence"] == 8


def test_merge_sets_status_and_applies_changes() -> None:
    rows = [rec("t.x", "Policy.policyNumber", "Policy.policyStatus"), rec("t.y", "A.b", "A.b"), rec("t.z", "A.c", ""), rec("t.n", "", "")]
    tiers = {"F.t.x": "T2", "F.t.y": "T1", "F.t.z": "T3", "F.t.n": "T4"}
    verdicts = {"t.x": {"verdict": "change-target", "target": "Policy.policyStatus", "predicate": "skos:broadMatch",
                        "confidence": 0.7, "justification": "status fits",
                        "checklist": {"same_extension": True, "same_granularity": True, "same_code_list": True}},
                "t.z": {"verdict": "reject", "justification": "different concept"}}
    sj.merge(rows, tiers, verdicts)
    by = {r["subject_label"]: r for r in rows}
    assert by["t.y"]["status"] == "machine-agreed" and by["t.y"]["tier"] == "T1"
    assert by["t.x"]["status"] == "judge-confirmed" and by["t.x"]["object_label"] == "Policy.policyStatus"
    assert by["t.x"]["predicate_id"] == "skos:broadMatch" and by["t.x"]["second_judge"] == "change-target"
    assert by["t.z"]["status"] == "flagged" and by["t.z"]["predicate_id"] == "NONE"
    assert by["t.x"]["checklist_ok"] == "yes" and by["t.y"]["checklist_ok"] == "" and by["t.z"]["checklist_ok"] == ""
    assert by["t.n"]["status"] == "gap"


def test_unchanged_rows_keep_their_verdict_and_leave_the_packets() -> None:
    packets = [{"rows": [{"key": "a", "candidates": [{"label": "X.1"}, {"label": "X.2"}]},
                         {"key": "b", "candidates": [{"label": "Y.1"}]},
                         {"key": "c", "candidates": [{"label": "Z.1"}]}]}]
    previous = {"a": {"X.1", "X.2"}, "b": {"Y.9"}}
    verdicts = {"a": {"key": "a", "verdict": "accept"}, "b": {"key": "b", "verdict": "reject"}}
    new, kept = sj.keep_unchanged_verdicts(packets, previous, verdicts)
    assert list(kept) == ["a"]
    assert [r["key"] for p in new for r in p["rows"]] == ["b", "c"]


def test_close_match_verdicts_become_related() -> None:
    rows = [rec("t.x", "A.b", "A.b")]
    sj.merge(rows, {"F.t.x": "T2"}, {"t.x": {"verdict": "change-predicate", "predicate": "skos:closeMatch", "justification": "near"}})
    assert rows[0]["predicate_id"] == "skos:relatedMatch" and rows[0]["status"] == "judge-confirmed"


def test_value_rules_speak_of_units() -> None:
    rules = sj.rules_for(values=True)
    assert rules.startswith("The rows below are value-level units") and "unit-to-attribute" in rules
    assert "column" not in rules.split("\n", 3)[3]
    assert sj.rules_for(values=False) == sj.RULES
