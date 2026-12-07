# ABOUTME: Tests for attribute_pass (lesson L09): which data points it takes, the candidate attributes it offers, and how
# ABOUTME: a judge decision maps back to an attribute or to no attribute.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import attribute_pass as ap

ONTO = {"entityDomains": [{"entities": [{"id": "ent-own-funds", "name": "OwnFunds", "coreAttributes": [
    {"name": "tier1Funds", "dataType": "DECIMAL", "description": "Tier 1."}]}]}],
    "objectProperties": {"ent-own-funds": {"properties": [
        {"name": "tier1Funds", "dataType": "DECIMAL", "businessDescription": "dup"},
        {"name": "reconciliationReserve", "dataType": "DECIMAL", "businessDescription": "Reserve."}]}}}


def test_only_kept_entity_level_rows_of_the_chosen_templates_are_taken() -> None:
    mapping = [{"subject_id": "aps_cell.S.23.01.01/R0130/C0010", "object_label": "OwnFunds", "status": "judge-confirmed"},
               {"subject_id": "aps_cell.S.23.01.01/R0010/C0010", "object_label": "OwnFunds.tier1Funds", "status": "judge-confirmed"},
               {"subject_id": "aps_cell.S.23.01.01/R0020/C0010", "object_label": "OwnFunds", "status": "flagged"},
               {"subject_id": "aps_cell.S.28.01.01/R0010/C0010", "object_label": "CapitalRequirement", "status": "machine-agreed"}]
    rows = ap.entity_only_rows(mapping, ("S.23.01",))
    assert [r["code"] for r in rows] == ["S.23.01.01/R0130/C0010"]


def test_candidates_merge_both_attribute_lists_without_duplicates() -> None:
    assert [a["name"] for a in ap.entity_attributes(ONTO, "OwnFunds")] == ["tier1Funds", "reconciliationReserve"]
    assert ap.entity_attributes(ONTO, "Nope") == []


def test_a_decision_maps_back_to_an_attribute_or_to_none() -> None:
    cands = ap.entity_attributes(ONTO, "OwnFunds")
    row = {"code": "S.23.01.01/R0130/C0010", "entity": "OwnFunds"}
    hit = ap.decision_for({"target": 1, "predicate": "skos:exactMatch", "confidence": 0.9}, cands, row)
    assert hit["target"] == "OwnFunds.reconciliationReserve" and hit["predicate"] == "skos:exactMatch"
    for bad in ({"target": 7, "predicate": "skos:exactMatch"}, {"target": 0, "predicate": "NONE"}, {}):
        out = ap.decision_for(bad, cands, row)
        assert out["attribute"] is None and out["target"] == "OwnFunds" and out["predicate"] == "NONE"
