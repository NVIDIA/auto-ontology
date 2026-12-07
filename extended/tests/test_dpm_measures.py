# ABOUTME: Tests for dpm_measures: which EIOPA units become ReportingMeasure instances, which become code-list proposals,
# ABOUTME: and the shape of the provisional instance record attached to the unit's source_id column.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import dpm_measures as dm


def row(sid: str, kind: str, target: str, pred: str = "skos:relatedMatch", table: str = "mMetric") -> dict[str, str]:
    return {"standard": "eiopa_dpm", "subject_id": sid, "subject_label": f"{table}.{sid}", "kind": kind, "table": table,
            "predicate_id": pred if target else "NONE", "object_label": target, "confidence": "0.60", "tier": "T2",
            "status": "judge-confirmed", "checklist_ok": "no", "justification": "Second judge (accept): fits."}


def test_split_measures_from_code_lists_and_drop_gaps() -> None:
    rows = [row("mi1", "metric", "ClaimPayment.amount"), row("x31", "measure group", "ClaimPayment", table="mMember"),
            row("S.05.01", "template", "ManagementAccount", table="mTemplateOrTable"),
            row("LB", "code list", "TechnicalProvision.lob", table="mDomain"), row("AM", "code list", "", table="mDomain")]
    measures, lists = dm.split_rows(rows)
    assert [r["subject_id"] for r in measures] == ["mi1", "x31", "S.05.01"]
    assert [r["subject_id"] for r in lists] == ["LB"]


def test_measure_record_names_unit_base_and_review_state() -> None:
    rec = dm.measure_record(row("mi1", "metric", "ClaimPayment.amount"), "Monetary|BC/Claims paid", "col-1")
    assert rec["name"] == "PROVISIONAL ReportingMeasure EIOPA_DPM mi1 mMetric.mi1" and rec["column_id"] == "col-1"
    assert "Claims paid" in rec["description"] and "base ClaimPayment.amount" in rec["description"]
    assert "role value-domain" in rec["description"] and "checklist failed" in rec["description"]
    assert rec["id"] == dm.measure_record(row("mi1", "metric", "Other.x"), "n", "c")["id"]   # stable per unit, not per target
    assert dm.role_of("ClaimPayment") == "instance"


def test_lineage_points_at_the_source_id_column_of_the_unit_table() -> None:
    assert dm.lineage([row("LB", "code list", "TechnicalProvision.lob", table="mDomain")]) == [
        {"database": "eiopa_dpm", "table": "mdomain", "column": "source_id", "source_id": "LB"}]
