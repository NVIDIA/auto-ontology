# ABOUTME: Tests for extend_verum: the high-confidence selection rule, the SSSOM-style proposal rows, and the attribute ids
# ABOUTME: used to certify proposals on the :3011 clone.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import extend_verum as ev


def row(key: str, pred: str, tier: str, status: str, ok: str = "", cls: str = "C1", target: str = "Policy.policyNumber") -> dict[str, str]:
    return {"standard": "guidewire_pc", "subject_id": key.upper(), "subject_label": key, "predicate_id": pred, "object_label": target,
            "confidence": "0.80", "tier": tier, "status": status, "checklist_ok": ok, "construct_class": cls,
            "justification": "why", "table": key.split(".")[0], "second_judge": ""}


def test_selection_rule() -> None:
    rows = [
        row("a.x", "skos:relatedMatch", "T1", "machine-agreed"),                       # T1 related: in
        row("a.y", "skos:exactMatch", "T1", "machine-agreed", ok="yes"),               # T1 exact with checklist: in
        row("a.z", "skos:exactMatch", "T1", "machine-agreed", ok=""),                  # T1 exact without checklist: out
        row("a.w", "skos:relatedMatch", "T2", "judge-confirmed", ok="yes"),            # judge-confirmed, checklist true: in
        row("a.v", "skos:relatedMatch", "T2", "judge-confirmed", ok="no"),             # checklist false: out
        row("a.u", "skos:relatedMatch", "T1", "machine-agreed", cls="C4"),             # C4: out
        row("a.t", "NONE", "T1", "gap", target=""),                                    # dropped: out
    ]
    assert [r["subject_label"] for r in ev.select(rows)] == ["a.x", "a.y", "a.w"]


def test_proposal_rows_follow_sssom_columns() -> None:
    out = ev.proposal_rows([row("a.x", "skos:exactMatch", "T1", "machine-agreed", ok="yes")], "policycenter")
    assert list(out[0]) == ["subject_id", "subject_label", "predicate_id", "object_id", "object_label", "mapping_justification",
                            "confidence", "mapping_tool", "mapping_source", "reviewer_id", "curation_status", "tier", "comment"]
    assert out[0]["object_id"] == "verum:Policy.policyNumber" and out[0]["curation_status"] == "machine-agreed"


def test_proposal_name_matches_import_naming() -> None:
    r = row("pc_policy.policynumber", "skos:exactMatch", "T1", "machine-agreed", ok="yes")
    assert ev.proposal_name(r) == "GUIDEWIRE_PC PC_POLICY.POLICYNUMBER pc_policy.policynumber"
