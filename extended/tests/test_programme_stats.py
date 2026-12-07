# ABOUTME: Tests for programme_stats: per-source summaries, promotion tiers from the two passes, cross-source target recurrence.
# ABOUTME: Uses small in-memory row sets shaped like out/<src>/mapping.tsv and out/<src>/pass-{a,b}/mapping.tsv.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import programme_stats as ps


def rec(subject: str, agreement: str, target: str = "", predicate: str = "NONE", conf: str = "0.00",
        a_conf: str = "0.00", b_conf: str = "0.00", cls: str = "C5", evidence: str = "") -> dict[str, str]:
    if target and predicate == "NONE":
        predicate = "skos:relatedMatch"
    return {
        "subject_id": subject, "subject_label": subject.lower(), "predicate_id": predicate, "object_label": target,
        "confidence": conf, "construct_class": cls, "table": subject.split(".")[0].lower(), "evidence": evidence,
        "agreement": agreement, "a_target": target if agreement != "b-only" else "",
        "b_target": target if agreement != "a-only" else "", "a_confidence": a_conf, "b_confidence": b_conf,
    }


def pas(subject: str, target: str, predicate: str, conf: str) -> dict[str, str]:
    return {"subject_id": subject, "object_label": target, "predicate_id": predicate, "confidence": conf}


ROWS = [
    rec("Policy.Number", "agree-target", "Policy.policyNumber", "skos:exactMatch", "0.90", "0.90", "0.90", "C1"),
    rec("Policy.Status", "agree-target", "Policy.policyStatus", "skos:relatedMatch", "0.60", "0.60", "0.65", "C1"),
    rec("Policy.Owner", "agree-entity", "Customer.customerId", "skos:broadMatch", "0.50", "0.50", "0.40", "C4"),
    rec("Policy.Memo", "a-only", "PolicyDocument.text", "skos:relatedMatch", "0.40", "0.40", "0.00", "C1"),
    rec("Policy.Flag", "b-only", "Policy.policyStatus", "skos:relatedMatch", "0.35", "0.00", "0.35", "C1", "targets.csv"),
    rec("Policy.Archived", "agree-none"),
]
PASS_A = [
    pas("Policy.Number", "Policy.policyNumber", "skos:exactMatch", "0.90"),
    pas("Policy.Status", "Policy.policyStatus", "skos:relatedMatch", "0.60"),
    pas("Policy.Owner", "Customer.customerId", "skos:broadMatch", "0.50"),
    pas("Policy.Memo", "PolicyDocument.text", "skos:relatedMatch", "0.40"),
]
PASS_B = [
    pas("Policy.Number", "Policy.policyNumber", "skos:exactMatch", "0.90"),
    pas("Policy.Status", "Policy.policyStatus", "skos:broadMatch", "0.65"),
    pas("Policy.Owner", "Customer.legalName", "skos:broadMatch", "0.40"),
    pas("Policy.Flag", "Policy.policyStatus", "skos:relatedMatch", "0.35"),
]


def test_summary_counts_mapped_agreement_predicates_and_bands() -> None:
    s = ps.summarize(ROWS)
    assert s["columns"] == 6 and s["mapped"] == 5
    assert s["agreement"] == {"agree-target": 2, "agree-entity": 1, "a-only": 1, "b-only": 1, "agree-none": 1}
    assert s["predicates"] == {"skos:exactMatch": 1, "skos:relatedMatch": 3, "skos:broadMatch": 1}
    assert s["bands"] == {"<0.60": 3, "0.60-0.84": 1, ">=0.85": 1}
    assert s["construct_classes"] == {"C1": 4, "C4": 1, "C5": 1}
    assert s["b_rescued_by_full_list"] == 1


def test_tiers_use_both_passes_target_predicate_and_confidence() -> None:
    tiers = ps.tiers(ROWS, PASS_A, PASS_B, threshold=0.6)
    assert tiers["Policy.Number"] == "T1"   # same target, same predicate, both >= 0.6
    assert tiers["Policy.Status"] == "T2"   # same target, predicates differ
    assert tiers["Policy.Owner"] == "T2"    # same term, different attribute
    assert tiers["Policy.Memo"] == "T3"     # one pass only
    assert tiers["Policy.Flag"] == "T3"
    assert tiers["Policy.Archived"] == "T4"
    assert ps.tier_counts(tiers) == {"T1": 1, "T2": 2, "T3": 2, "T4": 1}


def test_recurrence_counts_sources_per_target_and_collapse() -> None:
    other = [rec("Acct.Num", "agree-target", "Policy.policyNumber", "skos:exactMatch", "0.80", "0.80", "0.80", "C1")]
    rec_by_target = ps.recurrence({"pc": ROWS, "in": other})
    assert rec_by_target["Policy.policyNumber"] == {"sources": 2, "columns": 2}
    assert rec_by_target["Policy.policyStatus"] == {"sources": 1, "columns": 1}  # the b-only hit does not count
    assert ps.shared_targets(ROWS) == {"targets": 4, "columns_sharing": 2}


def test_compare_runs_counts_shared_and_changed_targets() -> None:
    old = [rec("A.x", "agree-target", "T.a"), rec("A.y", "a-only", "T.b"), rec("A.z", "agree-none"), rec("A.w", "b-only", "T.c")]
    new = [rec("A.x", "agree-target", "T.a"), rec("A.y", "agree-target", "T.d"), rec("A.z", "b-only", "T.e"), rec("A.w", "agree-none")]
    c = ps.compare_runs(old, new)
    assert c == {"columns": 4, "mapped_old": 3, "mapped_new": 3, "both_mapped": 2, "same_target": 1,
                 "new_only": 1, "old_only": 1, "agreed_old": 1, "agreed_new": 2}


def test_reembed_batches_keep_order() -> None:
    import reembed
    rows = [(str(i), f"t{i}") for i in range(5)]
    assert [[r[0] for r in b] for b in reembed.batches(rows, 2)] == [["0", "1"], ["2", "3"], ["4"]]
