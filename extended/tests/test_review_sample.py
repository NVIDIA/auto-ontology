# ABOUTME: Tests for review_sample: stratified draw by tier and source, the reviewer packet without judge verdicts, and the
# ABOUTME: precision and agreement computed from two reviewers' answers.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import review_sample as rs


def rows(source: str, tier: str, n: int, pred: str = "skos:relatedMatch") -> list[dict[str, str]]:
    return [{"subject_label": f"{source}_t.c{tier}{i}", "object_label": "" if tier == "T4" else "Policy.policyNumber",
             "predicate_id": "NONE" if tier == "T4" else pred, "tier": tier, "status": "gap" if tier == "T4" else "judge-confirmed",
             "justification": "judge said so", "second_judge": "accept", "construct_class": "C1", "confidence": "0.6"} for i in range(n)]


def test_draw_is_stratified_and_deterministic() -> None:
    pool = {"a": rows("a", "T1", 50) + rows("a", "T2", 50) + rows("a", "T3", 50) + rows("a", "T4", 50),
            "b": rows("b", "T1", 50) + rows("b", "T2", 50) + rows("b", "T3", 50) + rows("b", "T4", 50)}
    quota = {"T1": 20, "T2": 20, "T3": 20, "T4": 10}
    sample = rs.draw(pool, quota, seed=1)
    assert len(sample) == 70
    by_tier = {t: sum(r["tier"] == t for r in sample) for t in quota}
    assert by_tier == quota
    assert sum(r["source"] == "a" for r in sample) == 35
    assert [r["subject_label"] for r in rs.draw(pool, quota, seed=1)] == [r["subject_label"] for r in sample]


def test_packet_hides_verdicts_and_keeps_evidence() -> None:
    r = rows("a", "T2", 1)[0] | {"source": "a"}
    p = rs.packet_row(r, element="a_t.cT20 (text). The policy number", definition="The business key of the policy")
    assert set(p) == {"id", "source", "column", "proposed_attribute", "definition", "predicate"}
    assert "judge" not in str(p).lower() and p["predicate"] == "skos:relatedMatch"


def test_scores_precision_per_tier_and_agreement() -> None:
    sample = [{"id": i, "tier": "T1" if i < 4 else "T2"} for i in range(8)]
    a = {0: "correct", 1: "correct", 2: "wrong", 3: "correct", 4: "correct", 5: "wrong", 6: "unsure", 7: "wrong"}
    b = {0: "correct", 1: "wrong", 2: "wrong", 3: "correct", 4: "correct", 5: "wrong", 6: "wrong", 7: "wrong"}
    s = rs.score(sample, a, b)
    assert s["T1"] == {"n": 4, "correct_both": 2, "wrong_any": 2, "precision_low": 0.5, "precision_high": 0.75}
    assert s["T2"]["precision_high"] == 0.25
    assert s["agreement"] == 0.75   # 6 of 8 same label
