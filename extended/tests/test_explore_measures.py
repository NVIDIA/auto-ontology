# ABOUTME: Tests for explore_measures: which Explore columns are measures, the candidate list each gets, parsing the model's
# ABOUTME: classification, and the provisional ReportingMeasure attribute rows for the :3011 clone.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import explore_measures as em


def test_measures_are_columns_whose_description_names_a_measure() -> None:
    rows = [{"table": "efr_fact_prem", "column": "cf_mtd_written", "description": 'Measure "MTD Written Premium": monthly written premium'},
            {"table": "efr_dim_policy", "column": "policynumber", "description": 'Attribute "Policy Number": the number'}]
    assert [r["column"] for r in em.measures(rows)] == ["cf_mtd_written"]


def test_candidates_join_current_mappings_and_retrieval() -> None:
    mapping = {"efr_fact_prem.cf_mtd_written": {"a_target": "WrittenPremium.grossWrittenPremium", "b_target": "Policy.grossPremium"}}
    retrieved = ["Policy.grossPremium", "PremiumCalculation.netPremium"]
    c = em.candidates("efr_fact_prem.cf_mtd_written", mapping, retrieved)
    assert c == ["WrittenPremium.grossWrittenPremium", "Policy.grossPremium", "PremiumCalculation.netPremium"]


def test_parse_classification_validates_fields() -> None:
    reply = {"measures": [
        {"key": "t.a", "base_attribute": "WrittenPremium.grossWrittenPremium", "grain": "MTD", "basis": "current", "aggregation": "sum", "confidence": 0.8, "note": "n"},
        {"key": "t.b", "base_attribute": "nope", "grain": "weekly", "basis": "x", "aggregation": "sum", "confidence": 2, "note": ""},
        {"key": "t.c", "base_attribute": None, "grain": "point-in-time", "basis": "none", "aggregation": "count", "confidence": 0.5, "note": "n"},
    ]}
    out = em.parse_classification(reply, {"t.a": ["WrittenPremium.grossWrittenPremium"], "t.b": ["X.y"], "t.c": []})
    assert out["t.a"]["grain"] == "MTD" and out["t.a"]["base_attribute"] == "WrittenPremium.grossWrittenPremium"
    assert out["t.b"]["base_attribute"] == "" and out["t.b"]["grain"] == "none" and out["t.b"]["basis"] == "none" and out["t.b"]["confidence"] == 1.0
    assert out["t.c"]["base_attribute"] == "" and out["t.c"]["aggregation"] == "count"


def test_provisional_measure_attribute() -> None:
    m = {"key": "efr_fact_prem.cf_mtd_written", "label": "MTD Written Premium", "base_attribute": "WrittenPremium.grossWrittenPremium",
         "grain": "MTD", "basis": "current", "aggregation": "sum", "confidence": 0.8, "note": "monthly sum"}
    a = em.measure_attribute(m, column_id="c-1")
    assert a["name"] == "PROVISIONAL ReportingMeasure efr_fact_prem.cf_mtd_written" and a["column_id"] == "c-1"
    assert "grain MTD" in a["description"] and "WrittenPremium.grossWrittenPremium" in a["description"]
    assert a["id"] == em.measure_attribute(m, "c-2")["id"]
