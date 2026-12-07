# ABOUTME: Tests for sfcr_fix: a reviewable patch (rule, attribute and relationship edits keyed by proposal id)
# ABOUTME: applied to a copy of the ontology, with the old value of every edit kept in the log.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import sfcr_fix as fx
from test_sfcr_reverse import ONTO


def test_a_patch_edits_rules_attributes_and_relationships_on_a_copy_and_logs_old_values() -> None:
    onto = copy.deepcopy(ONTO)
    onto["relationships"] = [{"id": "rel-1", "multiplicityMin": 1}]
    patch = {"proposals": [
        {"id": "SII-X", "edits": [
            {"op": "rule_set", "rule": "dq-segment", "fields": {"sqlExpression": "{segment} IS NULL OR {segment} != ''"}},
            {"op": "attribute_set", "entity": "CapitalRequirement", "attribute": "segment", "fields": {"mandatory": False}},
            {"op": "attribute_set", "entity": "OwnFunds", "attribute": "tier2Funds", "fields": {"mandatory": False}},
            {"op": "attribute_add", "entity": "OwnFunds", "attribute": {"name": "reconciliationReserve", "dataType": "DECIMAL"}},
            {"op": "rule_add", "rule": {"id": "dq-new", "appliesTo": ["ent-own-funds"], "sqlExpression": "{tier1Funds} >= 0"}},
            {"op": "relationship_set", "relationship": "rel-1", "fields": {"multiplicityMin": 0}}]}]}
    patched, log = fx.apply_patch(onto, patch)
    rules = {r["id"]: r for r in patched["dqRulesCatalog"]["rules"]}
    assert rules["dq-segment"]["sqlExpression"].startswith("{segment} IS NULL")
    assert "dq-new" in rules
    ent = {e["name"]: e for d in patched["entityDomains"] for e in d["entities"]}
    assert next(a for a in ent["CapitalRequirement"]["coreAttributes"] if a["name"] == "segment")["mandatory"] is False
    assert patched["objectProperties"]["ent-own-funds"]["properties"][0]["mandatory"] is False
    assert any(a["name"] == "reconciliationReserve" for a in ent["OwnFunds"]["coreAttributes"])
    assert patched["relationships"][0]["multiplicityMin"] == 0
    assert onto == {**ONTO, "relationships": [{"id": "rel-1", "multiplicityMin": 1}]}
    first = log[0]
    assert first["proposal"] == "SII-X" and first["old"] == {"sqlExpression": "{segment} IS NOT NULL AND {segment} != ''"}
    assert log[4]["old"] is None and log[5]["old"] == {"multiplicityMin": 1}


@pytest.mark.parametrize("edit", [
    {"op": "rule_set", "rule": "dq-none", "fields": {"x": 1}},
    {"op": "attribute_set", "entity": "OwnFunds", "attribute": "none", "fields": {"x": 1}},
    {"op": "attribute_add", "entity": "OwnFunds", "attribute": {"name": "tier1Funds"}},
    {"op": "rule_add", "rule": {"id": "dq-segment"}},
    {"op": "nonsense"}])
def test_an_edit_on_a_missing_target_or_a_duplicate_add_stops_the_patch(edit: dict) -> None:
    with pytest.raises(ValueError):
        fx.apply_patch(copy.deepcopy(ONTO), {"proposals": [{"id": "SII-X", "edits": [edit]}]})


def test_a_patch_can_add_an_entity_to_a_domain_and_a_relationship() -> None:
    onto = copy.deepcopy(ONTO)
    patch = {"proposals": [{"id": "FF-X", "edits": [
        {"op": "entity_add", "domain": "domain-regulatory",
         "entity": {"id": "ent-undertaking", "name": "Undertaking", "coreAttributes": [{"name": "undertakingId", "dataType": "UUID"}]}},
        {"op": "relationship_add", "relationship": {"id": "rel-PROPOSED-ff-01", "name": "COVERS", "from": "ent-own-funds",
                                                     "to": "ent-undertaking", "cardinality": "N:1"}}]}]}
    patched, log = fx.apply_patch(onto, patch)
    names = [e["name"] for d in patched["entityDomains"] for e in d["entities"]]
    assert "Undertaking" in names
    assert any(r["id"] == "rel-PROPOSED-ff-01" for r in patched["relationships"])
    assert [entry["target"] for entry in log] == ["ent-undertaking", "rel-PROPOSED-ff-01"]
    with pytest.raises(ValueError):
        fx.apply_patch(patched, {"proposals": [{"id": "FF-X", "edits": [patch["proposals"][0]["edits"][0]]}]})
    with pytest.raises(ValueError):
        fx.apply_patch(onto, {"proposals": [{"id": "FF-X", "edits": [{"op": "entity_add", "domain": "nope", "entity": {"id": "ent-x", "name": "X"}}]}]})


def test_a_patch_that_requires_another_applies_the_other_first(tmp_path) -> None:
    first = tmp_path / "first.yaml"
    first.write_text("ontology: {sha: abc}\nproposals:\n- id: A\n  edits:\n  - {op: attribute_set, entity: OwnFunds, attribute: tier2Funds, fields: {mandatory: false}}\n")
    second = tmp_path / "sub" / "second.yaml"
    second.parent.mkdir()
    second.write_text("ontology: {sha: abc}\nrequires: [../first.yaml]\nproposals:\n- id: B\n  edits:\n  - {op: attribute_set, entity: OwnFunds, attribute: tier2Funds, fields: {description: x}}\n")
    patches = fx.load_patches(second)
    assert [p["proposals"][0]["id"] for p in patches] == ["A", "B"]


def test_a_patch_can_change_fields_of_an_entity_and_logs_the_old_values() -> None:
    onto = copy.deepcopy(ONTO)
    patch = {"proposals": [{"id": "FF-04", "edits": [
        {"op": "entity_set", "entity": "OwnFunds", "fields": {"identityKey": ["undertakingId", "reportingDate", "consolidationLevel"]}}]}]}
    patched, log = fx.apply_patch(onto, patch)
    ent = {e["name"]: e for d in patched["entityDomains"] for e in d["entities"]}
    assert ent["OwnFunds"]["identityKey"] == ["undertakingId", "reportingDate", "consolidationLevel"]
    assert log[0]["target"] == "OwnFunds" and "identityKey" in log[0]["old"]
    with pytest.raises(ValueError):
        fx.apply_patch(onto, {"proposals": [{"id": "x", "edits": [{"op": "entity_set", "entity": "Nope", "fields": {}}]}]})


def test_a_proposal_that_waits_for_a_decision_is_left_out_only_on_request() -> None:
    onto = copy.deepcopy(ONTO)
    patch = {"proposals": [{"id": "RT-19", "decision": {"choice": "pending"}, "edits": [
        {"op": "entity_set", "entity": "OwnFunds", "fields": {"identityKey": ["x"]}}]}]}
    patched, log = fx.apply_patch(onto, patch, skip_pending=True)
    assert patched == onto and log == []
    # A proposed patch (all proposals pending) is tested by applying it, so the default applies pending proposals.
    patched, log = fx.apply_patch(onto, patch)
    assert [e["proposal"] for e in log] == ["RT-19"] and patched != onto
