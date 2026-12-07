# ABOUTME: Tests for checklist: which rows need the three-question check and how the model's answers are written back.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import checklist as ck


def row(key: str, pred: str, tier: str, ok: str = "", cls: str = "C1") -> dict[str, str]:
    return {"subject_label": key, "predicate_id": pred, "object_label": "T.a", "tier": tier, "checklist_ok": ok,
            "construct_class": cls, "justification": "j"}


def test_rows_needing_a_check_are_tier1_without_an_answer() -> None:
    rows = [row("a", "skos:exactMatch", "T1"), row("b", "skos:relatedMatch", "T1"), row("c", "skos:exactMatch", "T2", "yes"),
            row("d", "skos:exactMatch", "T1", "no"), row("e", "NONE", "T4")]
    assert [r["subject_label"] for r in ck.needs_check(rows)] == ["a", "b"]


def test_apply_answers_sets_checklist_and_downgrades_exact() -> None:
    rows = [row("a", "skos:exactMatch", "T1"), row("b", "skos:exactMatch", "T1")]
    answers = {"a": {"same_extension": True, "same_granularity": True, "same_code_list": True},
               "b": {"same_extension": True, "same_granularity": False, "same_code_list": True}}
    ck.apply_answers(rows, answers)
    assert rows[0]["checklist_ok"] == "yes" and rows[0]["predicate_id"] == "skos:exactMatch"
    assert rows[1]["checklist_ok"] == "no" and rows[1]["predicate_id"] == "skos:relatedMatch" and "checklist" in rows[1]["justification"]
