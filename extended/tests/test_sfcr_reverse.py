# ABOUTME: Tests for sfcr_reverse: the Solvency II slice, ill-formed rule references, projection of SFCR cells onto
# ABOUTME: ontology instances, rule outcomes (pass, fail, rounding only, not evaluable), identities and relationship cycles.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations
import os

import json
import sys
from decimal import Decimal
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sfcr_reverse as rv

HERE = Path(__file__).resolve().parents[1]
INCUBATOR = Path(os.environ.get("VERUM_INCUBATOR", "/nonexistent"))

ONTO = {"version": "v9.9", "entityDomains": [{"id": "domain-regulatory", "name": "R", "relationships": [
    {"id": "rel-1", "name": "COVERS", "from": "ent-own-funds", "to": "ent-capital-requirement", "cardinality": "1:N"},
    {"id": "rel-2", "name": "FUNDED_BY", "from": "ent-capital-requirement", "to": "ent-own-funds", "cardinality": "1:1"},
    {"id": "rel-3", "name": "REPORTS", "from": "ent-own-funds", "to": "ent-capital-requirement", "cardinality": "N:1"}],
    "entities": [
        {"id": "ent-capital-requirement", "name": "CapitalRequirement",
         "standardsAlignment": {"solvencyII": "Art.100-103; QRT S.25.01"},
         "coreAttributes": [{"name": "reqId", "dataType": "UUID", "mandatory": True},
                            {"name": "solvencyCR", "dataType": "DECIMAL", "mandatory": True},
                            {"name": "minimumCR", "dataType": "DECIMAL", "mandatory": True},
                            {"name": "segment", "dataType": "STRING", "mandatory": True}]},
        {"id": "ent-own-funds", "name": "OwnFunds", "standardsAlignment": {"solvencyII": "QRT S.23.01"},
         "coreAttributes": [{"name": "ownFundsId", "dataType": "UUID"}, {"name": "tier1Funds", "dataType": "DECIMAL"},
                            {"name": "totalOwnFunds", "dataType": "DECIMAL"}]},
        {"id": "ent-agency", "name": "Agency", "standardsAlignment": {"solvencyII": "Art.13 definitions"},
         "coreAttributes": [{"name": "agencyId"}]},
        {"id": "ent-claim", "name": "Claim", "coreAttributes": [{"name": "claimId"}]}]}],
    "objectProperties": {"ent-own-funds": {"entityName": "OwnFunds", "properties": [
        {"name": "tier2Funds", "dataType": "DECIMAL", "businessDescription": "Tier 2."}]}},
    "dqRulesCatalog": {"rules": [
        {"id": "dq-mcr-corridor", "evaluationStyle": "violation-select", "appliesTo": ["ent-capital-requirement"],
         "sqlExpression": "SELECT c.req_id FROM analytics.capital_requirement c WHERE c.solvency_cr > 0 AND "
                          "(c.minimum_cr < 0.25 * c.solvency_cr OR c.minimum_cr > 0.45 * c.solvency_cr)"},
        {"id": "dq-tiers", "evaluationStyle": "violation-select", "appliesTo": ["ent-own-funds"],
         "sqlExpression": "SELECT f.ownFundsId FROM analytics.own_funds f WHERE ABS(f.total_own_funds - "
                          "(f.tier1_funds + f.tier2_funds)) > 1.0"},
        {"id": "dq-segment", "evaluationStyle": "predicate", "appliesTo": ["ent-capital-requirement"],
         "sqlExpression": "{segment} IS NOT NULL AND {segment} != ''"},
        {"id": "dq-cap-req-id", "evaluationStyle": "predicate", "appliesTo": ["ent-capital-requirement"],
         "sqlExpression": "{capReqId} IS NOT NULL"},
        {"id": "dq-scr-selects-wrong-id", "evaluationStyle": "violation-select", "appliesTo": ["ent-capital-requirement"],
         "sqlExpression": "SELECT id FROM analytics.capital_requirement WHERE solvency_cr <= 0"},
        {"id": "dq-scr-positive", "evaluationStyle": "predicate", "appliesTo": ["ent-capital-requirement"],
         "sqlExpression": "{solvencyCR} > 0 AND {minimumCR} > 0"}]}}

CELLS = [
    {"code": "S.23.01.01/R0580/C0010", "value": "1000", "unit": "EUR thousands", "page": 1},
    {"code": "S.23.01.01/R0600/C0010", "value": "300", "unit": "EUR thousands", "page": 1},
    {"code": "S.23.01.01/R0500/C0020", "value": "1500.4", "unit": "EUR thousands", "page": 1},
    {"code": "S.23.01.01/R0500/C0040", "value": "200", "unit": "EUR thousands", "page": 1},
    {"code": "S.23.01.01/R0500/C0010", "value": "1700", "unit": "EUR thousands", "page": 1},
    {"code": "S.23.01.01/R0620/C0010", "value": "170.04", "unit": "percent", "page": 1},
    {"code": "S.17.01.02/R0260/C0020", "value": "-5", "unit": "EUR thousands", "page": 2},
    {"code": "S.17.01.02/R0260/C0030", "value": "40", "unit": "EUR thousands", "page": 2},
]

SPEC = {"instances": [
    {"entity": "CapitalRequirement", "label": "undertaking", "attributes": {
        "solvencyCR": {"cells": ["S.23.01.01/R0580/C0010"]}, "minimumCR": {"cells": ["S.23.01.01/R0600/C0010"]}}},
    {"entity": "OwnFunds", "label": "available to meet the SCR", "attributes": {
        "tier1Funds": {"cells": ["S.23.01.01/R0500/C0020"]}, "tier2Funds": {"cells": ["S.23.01.01/R0500/C0040"]},
        "totalOwnFunds": {"cells": ["S.23.01.01/R0500/C0010"]}}},
    {"entity": "TechnicalProvision", "per_column": {"template": "S.17.01.02", "columns": ["C0020", "C0030"]},
     "label": "line {col}", "attributes": {"bestEstimateLiability": {"rows": ["R0260"]}}}],
    "identities": [
        {"id": "scr-ratio", "relationship": "OwnFunds COVERS CapitalRequirement", "kind": "ratio",
         "lhs": ["S.23.01.01/R0620/C0010"], "numerator": ["S.23.01.01/R0500/C0010"], "denominator": ["S.23.01.01/R0580/C0010"]},
        {"id": "of-sum", "relationship": "OwnFunds tiers", "kind": "sum",
         "lhs": ["S.23.01.01/R0500/C0010"], "rhs": ["S.23.01.01/R0500/C0020", "S.23.01.01/R0500/C0040"]},
        {"id": "missing", "relationship": "x", "kind": "sum", "lhs": ["S.99.99.99/R0010/C0010"], "rhs": ["S.23.01.01/R0580/C0010"]}]}


def test_slice_keeps_entities_whose_alignment_names_a_template_or_core_article() -> None:
    index = rv.entity_index(ONTO)
    assert rv.solvency_slice(index) == ["CapitalRequirement", "OwnFunds"]


def test_entity_index_merges_core_attributes_and_object_properties() -> None:
    index = rv.entity_index(ONTO)
    assert set(index["OwnFunds"].attributes) == {"ownFundsId", "tier1Funds", "totalOwnFunds", "tier2Funds"}
    assert index["CapitalRequirement"].attributes["segment"]["mandatory"] is True


def test_rule_references_resolve_placeholders_and_snake_case_columns_but_not_aliases_or_tables() -> None:
    index = rv.entity_index(ONTO)
    rules = {r["id"]: r for r in ONTO["dqRulesCatalog"]["rules"]}
    corridor = rv.check_rule(rules["dq-mcr-corridor"], index)
    assert corridor.unknown == [] and corridor.refs == {"req_id": "reqId", "solvency_cr": "solvencyCR", "minimum_cr": "minimumCR"}
    assert corridor.table == "capital_requirement"
    bad = rv.check_rule(rules["dq-cap-req-id"], index)
    assert bad.unknown == ["capReqId"]


def test_projection_builds_entity_and_per_column_instances_with_values_in_euro_and_printed_units() -> None:
    index = rv.entity_index(ONTO)
    instances = rv.project(SPEC, CELLS, index)
    cr = instances[0]
    assert cr.entity == "CapitalRequirement" and cr.values["solvencyCR"] == Decimal(1_000_000)
    assert cr.half["solvencyCR"] == Decimal(500)
    tps = [i for i in instances if i.entity == "TechnicalProvision"]
    assert [t.label for t in tps] == ["line C0020", "line C0030"]
    assert tps[0].values["bestEstimateLiability"] == Decimal(-5000)
    assert tps[0].sources["bestEstimateLiability"] == ["S.17.01.02/R0260/C0020"]


def test_projection_leaves_an_attribute_out_when_a_cell_is_missing() -> None:
    spec = {"instances": [{"entity": "CapitalRequirement", "label": "u",
                           "attributes": {"solvencyCR": {"cells": ["S.25.05.21/R0220/C0100"]}}}]}
    inst = rv.project(spec, CELLS, rv.entity_index(ONTO))[0]
    assert "solvencyCR" not in inst.values and inst.missing == {"solvencyCR": ["S.25.05.21/R0220/C0100"]}


def test_rule_outcomes_pass_fail_rounding_only_not_evaluable_and_ill_formed() -> None:
    index = rv.entity_index(ONTO)
    rules = {r["id"]: r for r in ONTO["dqRulesCatalog"]["rules"]}
    instances = rv.project(SPEC, CELLS, index)
    cr, of = instances[0], instances[1]
    assert rv.evaluate_rule(rules["dq-mcr-corridor"], index, cr)["result"] == "pass"
    assert rv.evaluate_rule(rules["dq-scr-positive"], index, cr)["result"] == "pass"
    # total 1,700,000 against tiers 1,700,400: off by 400 EUR, which is inside the printed precision (thousands)
    tiers = rv.evaluate_rule(rules["dq-tiers"], index, of)
    assert tiers["result"] == "fail (rounding only)"
    segment = rv.evaluate_rule(rules["dq-segment"], index, cr)
    assert segment["result"] == "not evaluable" and segment["missing"] == ["segment"]
    assert rv.evaluate_rule(rules["dq-cap-req-id"], index, cr)["result"] == "ill-formed"


def test_a_rule_that_selects_a_missing_id_column_is_flagged_but_its_logic_still_runs() -> None:
    index = rv.entity_index(ONTO)
    rules = {r["id"]: r for r in ONTO["dqRulesCatalog"]["rules"]}
    cr = rv.project(SPEC, CELLS, index)[0]
    out = rv.evaluate_rule(rules["dq-scr-selects-wrong-id"], index, cr)
    assert out["result"] == "pass" and out["ill_formed_id"] == ["id"]


def test_a_real_failure_stays_a_failure_in_printed_units() -> None:
    index = rv.entity_index(ONTO)
    rules = {r["id"]: r for r in ONTO["dqRulesCatalog"]["rules"]}
    cells = [dict(c) for c in CELLS]
    cells[1]["value"] = "100"     # MCR 10% of the SCR
    cr = rv.project(SPEC, cells, index)[0]
    out = rv.evaluate_rule(rules["dq-mcr-corridor"], index, cr)
    assert out["result"] == "fail" and out["inputs"]["minimumCR"] == "100000"


def test_identities_compare_within_printed_precision_and_report_missing_cells() -> None:
    results = {r["id"]: r for r in rv.check_identities(SPEC, CELLS)}
    assert results["scr-ratio"]["result"] == "pass"          # 170.00% from rounded amounts against 170.04%: inside input rounding
    assert results["of-sum"]["result"] == "pass"             # 1700 against 1700.4, both rounded to thousands
    assert results["missing"]["result"] == "not evaluable" and results["missing"]["missing"] == ["S.99.99.99/R0010/C0010"]


def test_relationship_findings_report_cycles_and_parallel_edges_with_different_cardinality() -> None:
    found = rv.relationship_findings(ONTO, ["CapitalRequirement", "OwnFunds"])
    assert ["CapitalRequirement", "OwnFunds"] in [sorted(c["entities"]) for c in found["cycles"]]
    pair = found["parallel"][0]
    assert {e["name"] for e in pair["edges"]} == {"COVERS", "FUNDED_BY", "REPORTS"}
    assert pair["cardinality_conflict"] is True


@pytest.mark.skipif(not (INCUBATOR / ".git").exists(), reason="incubator checkout not on disk")
def test_real_ontology_at_the_pinned_commit_has_a_solvency_slice_and_known_ill_formed_rules() -> None:
    onto = rv.load_ontology(INCUBATOR, "bfe21f57b")
    index = rv.entity_index(onto)
    sl = rv.solvency_slice(index)
    assert {"CapitalRequirement", "OwnFunds", "TechnicalProvision", "SFCRReport"} <= set(sl)
    rules = {r["id"]: r for r in onto["dqRulesCatalog"]["rules"]}
    # siiReportId is not a core attribute of SFCRReport but is one of its object properties, so the rule is well formed
    assert rv.check_rule(rules["dq-sfcr-report-sii-report-id-not-null"], index).unknown == []
    assert rv.check_rule(rules["dq-technical-provision-identity"], index).unknown == ["technical_provisionId"]
    assert rv.check_rule(rules["dq-orsa-stress-scenario-minimum"], index).unknown == ["scenarioCount"]


def test_dremio_forms_get_their_duckdb_spelling() -> None:
    assert rv.duckdb_dialect("{currency} RLIKE '^[A-Z]{3}$'") == "regexp_matches({currency}, '^[A-Z]{3}$')"
    assert rv.duckdb_dialect("CARDINALITY({jurisdiction}) > 0") == "len({jurisdiction}) > 0"
    assert rv.duckdb_dialect("SELECT FLATTEN(j) AS elem") == "SELECT unnest(j) AS elem"


def test_an_identity_of_three_rounded_amounts_off_by_one_printed_unit_is_rounding_only() -> None:
    onto = json.loads(json.dumps(ONTO))
    onto["entityDomains"][0]["entities"][1]["coreAttributes"].append({"name": "tier3Funds", "dataType": "DECIMAL"})
    onto["dqRulesCatalog"]["rules"][1]["sqlExpression"] = ("SELECT f.ownFundsId FROM analytics.own_funds f WHERE "
                                                          "ABS(f.total_own_funds - (f.tier1_funds + f.tier2_funds)) > 1.0")
    index = rv.entity_index(onto)
    cells = [dict(c) for c in CELLS]
    cells[2]["value"] = "1501"           # 1501 + 200 = 1701 against a printed total of 1700
    of = rv.project(SPEC, cells, index)[1]
    assert rv.evaluate_rule(onto["dqRulesCatalog"]["rules"][1], index, of)["result"] == "fail (rounding only)"


def test_a_regex_quantifier_in_a_string_is_not_a_placeholder() -> None:
    index = rv.entity_index(ONTO)
    inst = rv.Instance("CapitalRequirement", "u", values={"segment": "EUR"})
    rule = {"id": "r", "evaluationStyle": "predicate", "appliesTo": ["ent-capital-requirement"],
            "sqlExpression": "{segment} RLIKE '^[A-Z]{3}$'"}
    assert rv.evaluate_rule(rule, index, inst)["result"] == "pass"


def test_narrative_facts_are_typed_by_the_attribute_and_low_confidence_or_unknown_ones_kept_out_of_the_rules() -> None:
    index = rv.entity_index(ONTO)
    index["CapitalRequirement"].attributes["usesInternalModel"] = {"dataType": "BOOLEAN"}
    narrative = {"populated": [
        {"entity": "CapitalRequirement", "attribute": "solvencyCR", "value": "EUR 1,069.8 million", "page": 70, "confidence": "high"},
        {"entity": "CapitalRequirement", "attribute": "usesInternalModel", "value": "yes", "page": 71, "confidence": "medium"},
        {"entity": "CapitalRequirement", "attribute": "segment", "value": "Motor", "page": 9, "confidence": "low"},
        {"entity": "CapitalRequirement", "attribute": "noSuchAttribute", "value": "x", "page": 1, "confidence": "high"},
        {"entity": "NoSuchEntity", "attribute": "a", "value": "x", "page": 1, "confidence": "high"}]}
    facts, seen = rv.import_narrative(narrative, index)
    assert facts == {"CapitalRequirement": {"solvencyCR": {"value": 1069.8, "page": 70},
                                            "usesInternalModel": {"value": True, "page": 71}}}
    assert set(seen["CapitalRequirement"]) == {"solvencyCR", "usesInternalModel", "segment"}


def test_narrative_facts_create_an_instance_for_an_entity_the_cells_do_not_fill() -> None:
    instances = [rv.Instance("CapitalRequirement", "u")]
    rv.apply_metadata(instances, {"OwnFunds": {"tier1Funds": {"value": 5, "page": 3}}})
    assert instances[1].entity == "OwnFunds" and instances[1].label == "from the narrative"
    assert instances[1].values["tier1Funds"] == Decimal(5)


def test_a_narrative_fact_never_overrides_a_value_from_a_cell() -> None:
    instances = [rv.Instance("CapitalRequirement", "u", values={"solvencyCR": Decimal(1_069_838_000)})]
    rv.apply_metadata(instances, {"CapitalRequirement": {"solvencyCR": {"value": 1069.8, "page": 70}}})
    assert instances[0].values["solvencyCR"] == Decimal(1_069_838_000)


def test_a_negative_amount_fails_a_conjunction_even_when_other_inputs_are_missing() -> None:
    index = rv.entity_index(ONTO)
    rule = {"id": "nonneg", "evaluationStyle": "predicate", "appliesTo": ["ent-capital-requirement"],
            "sqlExpression": "{solvencyCR} >= 0 AND {minimumCR} >= 0"}
    neg = rv.Instance("CapitalRequirement", "u", values={"solvencyCR": Decimal(-5)})
    out = rv.evaluate_rule(rule, index, neg)
    assert out["result"] == "fail" and out["partial"] is True and out["missing"] == ["minimumCR"]
    pos = rv.Instance("CapitalRequirement", "u", values={"solvencyCR": Decimal(5)})
    assert rv.evaluate_rule(rule, index, pos)["result"] == "not evaluable"
    nulltest = dict(rule, sqlExpression="{segment} IS NOT NULL AND {solvencyCR} >= 0")
    assert rv.evaluate_rule(nulltest, index, neg)["result"] == "not evaluable"


def test_a_narrative_figure_carries_the_rounding_of_its_last_digit() -> None:
    instances: list[rv.Instance] = []
    rv.apply_metadata(instances, {"CapitalRequirement": {"solvencyRatio": {"value": 1.53, "page": 9}}})
    assert instances[0].half["solvencyRatio"] == Decimal("0.005")


def test_a_narrative_amount_does_not_fill_a_row_built_from_cells_but_a_flag_does() -> None:
    instances = [rv.Instance("TechnicalProvision", "S.17.01 line C0020", values={"bestEstimateLiability": Decimal(5)})]
    rv.apply_metadata(instances, {"TechnicalProvision": {"riskMargin": {"value": 702457, "page": 9},
                                                         "volatilityAdjustmentApplied": {"value": True, "page": 9}}})
    assert "riskMargin" not in instances[0].values
    assert instances[0].values["volatilityAdjustmentApplied"] is True


def test_a_rule_that_reads_no_column_is_vacuous_not_a_dialect_error() -> None:
    onto = json.loads(json.dumps(ONTO))
    onto["dqRulesCatalog"]["rules"] += [
        {"id": "dq-always-true", "evaluationStyle": "predicate", "appliesTo": ["ent-capital-requirement"], "sqlExpression": "1 = 1"},
        {"id": "dq-count", "evaluationStyle": "predicate", "appliesTo": ["ent-capital-requirement"], "sqlExpression": "COUNT(*) >= 1"}]
    index = rv.entity_index(onto)
    rules = {r["id"]: r for r in onto["dqRulesCatalog"]["rules"]}
    cr = rv.project(SPEC, CELLS, index)[0]
    assert rv.evaluate_rule(rules["dq-always-true"], index, cr)["result"] == "vacuous"
    assert rv.evaluate_rule(rules["dq-count"], index, cr)["result"] == "vacuous"
    assert rv.evaluate_rule(rules["dq-scr-positive"], index, cr)["result"] == "pass"
    vacuous = rv.ontology_findings(onto, "abc")["vacuous"]
    assert [v["rule"] for v in vacuous] == ["dq-always-true", "dq-count"]


def test_an_ontology_can_be_read_from_a_file(tmp_path: Path) -> None:
    path = tmp_path / "monolith.json"
    path.write_text(json.dumps({"ontology": ONTO}))
    assert rv.load_ontology_file(path)["version"] == "v9.9"


def test_a_projection_overlay_adds_attributes_to_an_instance_and_new_instances() -> None:
    overlay = {"attributes": [{"label": "undertaking", "attributes": {"segment": {"value": "undertaking"}}}],
               "instances": [{"entity": "OwnFunds", "label": "extra", "attributes": {"tier1Funds": {"cells": ["S.23.01.01/R0500/C0020"]}}}]}
    merged = rv.merge_projection(SPEC, overlay)
    assert merged["instances"][0]["attributes"]["segment"] == {"value": "undertaking"}
    assert merged["instances"][-1]["label"] == "extra"
    assert "segment" not in SPEC["instances"][0]["attributes"]
    with pytest.raises(KeyError):
        rv.merge_projection(SPEC, {"attributes": [{"label": "no such instance", "attributes": {}}]})


def test_a_retired_rule_is_labelled_retired_and_left_out_of_the_vacuous_list() -> None:
    onto = json.loads(json.dumps(ONTO))
    onto["dqRulesCatalog"]["rules"].append({"id": "dq-old", "evaluationStyle": "predicate", "appliesTo": ["ent-capital-requirement"],
                                            "sqlExpression": "1 = 1", "description": "retired: superseded by dq-new."})
    index = rv.entity_index(onto)
    cr = rv.project(SPEC, CELLS, index)[0]
    assert rv.evaluate_rule(onto["dqRulesCatalog"]["rules"][-1], index, cr)["result"] == "retired"
    found = rv.ontology_findings(onto, "abc")
    assert found["vacuous"] == [] and found["retired"] == ["dq-old"]


def test_a_table_named_after_the_entity_id_resolves_to_that_entity() -> None:
    onto = json.loads(json.dumps(ONTO))
    onto["entityDomains"][0]["entities"].append({"id": "ent-cap-req-review", "name": "CapitalRequirementReview",
                                                 "coreAttributes": [{"name": "reviewDate", "dataType": "DATE"}]})
    rule = {"id": "dq-join", "evaluationStyle": "violation-select", "appliesTo": ["ent-capital-requirement"],
            "sqlExpression": "SELECT c.req_id FROM analytics.capital_requirement c JOIN master.cap_req_review r "
                             "ON c.req_id = r.req_id WHERE r.review_date IS NULL"}
    chk = rv.check_rule(rule, rv.entity_index(onto))
    assert chk.unknown == [] and chk.other_tables == ["cap_req_review"]


def test_an_input_used_only_inside_coalesce_is_optional() -> None:
    onto = json.loads(json.dumps(ONTO))
    onto["entityDomains"][0]["entities"][0]["coreAttributes"].append({"name": "mcrAbsoluteFloor", "dataType": "DECIMAL"})
    rule = {"id": "dq-floor", "evaluationStyle": "violation-select", "appliesTo": ["ent-capital-requirement"],
            "sqlExpression": "SELECT c.req_id FROM analytics.capital_requirement c "
                             "WHERE c.minimum_cr < COALESCE(c.mcr_absolute_floor, 0)"}
    index = rv.entity_index(onto)
    cr = rv.project(SPEC, CELLS, index)[0]
    assert rv.evaluate_rule(rule, index, cr)["result"] == "pass"
    used_twice = {**rule, "sqlExpression": rule["sqlExpression"] + " OR c.mcr_absolute_floor > 0"}
    assert rv.evaluate_rule(used_twice, index, cr)["result"] == "not evaluable"


def test_extra_facts_fill_gaps_but_never_replace_a_narrative_fact() -> None:
    narrative = {"SFCRReport": {"auditorSignoff": {"value": False, "page": 2}}}
    extra = {"SFCRReport": {"auditorSignoff": {"value": True, "page": 9}, "auditOpinionStatus": {"value": "Pending", "page": 2}}}
    merged = rv.merge_facts(narrative, extra)
    assert merged["SFCRReport"]["auditorSignoff"] == {"value": False, "page": 2}
    assert merged["SFCRReport"]["auditOpinionStatus"]["value"] == "Pending"
    assert "auditOpinionStatus" not in narrative["SFCRReport"]


def test_a_ratio_identity_with_a_zero_denominator_is_not_evaluable() -> None:
    cells = [dict(c) for c in CELLS]
    cells[0]["value"] = "0"      # the SCR printed blank and read as 0
    out = {r["id"]: r for r in rv.check_identities(SPEC, cells)}["scr-ratio"]
    assert out["result"] == "not evaluable" and "denominator" in out["reason"]


def test_an_instance_of_a_template_the_report_does_not_print_is_not_projected() -> None:
    spec = {"instances": [{"entity": "CapitalRequirement", "label": "S.25.05 SCR_Business", "requires_template": "S.25.05.21",
                           "attributes": {"componentType": {"value": "SCR_Business"},
                                          "requiredAmount": {"cells": ["S.25.05.21/R0270/C0100"]}}}]}
    assert rv.project(spec, CELLS, rv.entity_index(ONTO)) == []


def test_a_ratio_printed_without_a_percent_sign_keeps_its_printed_rounding() -> None:
    from decimal import Decimal as D
    cells = {"a": {"code": "a", "value": "181.00", "unit": "percent", "ratio_without_sign": True, "readers": {"pdftotext": "1.81"}},
             "b": {"code": "b", "value": "174", "unit": "percent", "ratio_without_sign": True, "readers": {"pdftotext": "174"}},
             "c": {"code": "c", "value": "181.04", "unit": "percent", "readers": {"pdftotext": "181.04%"}}}
    assert rv._half_unit("a", cells) == D("0.005")       # printed to 2 decimals of a fraction
    assert rv._half_unit("b", cells) == D("0.005")       # printed as a whole percent
    assert rv._half_unit("c", cells) == D("0.00005")
    cells["d"] = {"code": "d", "value": "181.00", "unit": "percent", "ratio_without_sign": True, "readers": {"pdftotext": "1,81"}}
    cells["e"] = {"code": "e", "value": "1234.56", "unit": "percent", "ratio_without_sign": True, "readers": {"pdftotext": "1.234,56"}}
    assert rv._half_unit("d", cells) == D("0.005") and rv._half_unit("e", cells) == D("0.00005")


def test_the_currency_comes_from_the_report_units() -> None:
    cells = [dict(c) for c in CELLS]
    for c in cells:
        if c["unit"] == "EUR thousands":
            c["unit"] = "DKK thousands"
    spec = {"instances": [{"entity": "OwnFunds", "label": "x", "attributes": {"currency": {"report_currency": True},
                                                                              "totalOwnFunds": {"cells": ["S.23.01.01/R0500/C0010"]}}}]}
    assert rv.project(spec, cells, rv.entity_index(ONTO))[0].values["currency"] == "DKK"


def test_an_identity_does_not_apply_when_a_named_template_is_printed() -> None:
    spec = {"identities": [{"id": "sf", "relationship": "x", "kind": "sum", "unless_template": "S.23.01.01",
                            "lhs": ["S.23.01.01/R0580/C0010"], "rhs": ["S.23.01.01/R0600/C0010"]}]}
    out = rv.check_identities(spec, CELLS)[0]
    assert out["result"] == "not applicable" and "S.23.01.01" in out["reason"]


def test_a_rule_for_non_public_data_is_not_applicable_on_a_public_report() -> None:
    index = rv.entity_index(ONTO)
    rules = {r["id"]: r for r in ONTO["dqRulesCatalog"]["rules"]}
    cr = rv.project(SPEC, CELLS, index)[0]
    rule = {**rules["dq-mcr-corridor"], "dataSource": ["internal"]}
    out = rv.evaluate_rule(rule, index, cr)
    assert out["result"] == "not applicable" and "internal" in out["reason"]
    assert rv.evaluate_rule({**rule, "dataSource": ["public-disclosure"]}, index, cr)["result"] == "pass"


def test_a_fill_only_fact_fills_existing_rows_and_never_makes_a_new_one() -> None:
    instances = rv.project(SPEC, CELLS, rv.entity_index(ONTO))
    n = len(instances)
    rv.apply_metadata(instances, {"OwnFunds": {"currency": {"value": "DKK", "page": "country", "fill_only": True}},
                                  "WrittenPremium": {"currency": {"value": "DKK", "page": "country", "fill_only": True}}})
    assert len(instances) == n
    assert all(i.values.get("currency") == "DKK" for i in instances if i.entity == "OwnFunds")


def test_an_empty_timestamp_keeps_its_type() -> None:
    assert rv._column_type(None, {"dataType": "TIMESTAMP"}) == "timestamp"


def test_a_rule_that_passes_whatever_the_missing_inputs_are_is_not_applicable_to_the_row() -> None:
    index = rv.entity_index(ONTO)
    cr = rv.project(SPEC, CELLS, index)[0]
    cr.values.pop("minimumCR", None)
    guard = {"id": "g", "evaluationStyle": "predicate", "appliesTo": ["ent-capital-requirement"],
             "sqlExpression": "{solvencyCR} > 0 OR {minimumCR} >= 0"}         # solvencyCR decides alone
    needs = {**guard, "id": "n", "sqlExpression": "{minimumCR} >= 0"}         # the missing input decides
    assert rv.evaluate_rule(guard, index, cr)["result"] == "not applicable"
    assert rv.evaluate_rule(needs, index, cr)["result"] == "not evaluable"


def test_a_composite_natural_key_still_fills_the_entitys_own_id_column() -> None:
    attrs = {"ownFundsId": {"dataType": "UUID"}, "undertakingId": {"dataType": "UUID"},
             "reportingDate": {"dataType": "DATE"}, "consolidationLevel": {"dataType": "ENUM"}}
    entity = rv.Entity("ent-own-funds", "OwnFunds", "d", attrs, "", ["undertakingId", "reportingDate", "consolidationLevel"])
    assert rv._id_values(entity, "group own funds") == {"ownFundsId": "group own funds", "undertakingId": "group own funds"}
    single = rv.Entity("ent-own-funds", "OwnFunds", "d", attrs, "", "ownFundsId")
    assert rv._id_values(single, "x") == {"ownFundsId": "x"}


JOINED = {"version": "v9.9", "entityDomains": [{"id": "domain-regulatory", "entities": [
    {"id": "ent-own-funds", "name": "OwnFunds", "coreAttributes": [
        {"name": "ownFundsId", "dataType": "UUID"}, {"name": "eligibleOwnFunds", "dataType": "DECIMAL"}]},
    {"id": "ent-group-own-funds", "name": "GroupOwnFunds", "coreAttributes": [
        {"name": "groupOwnFundsId", "dataType": "UUID"}, {"name": "ownFundsId", "dataType": "UUID"},
        {"name": "ownFundsOtherFinancialSectors", "dataType": "DECIMAL"},
        {"name": "eligibleOwnFundsTotalGroupScr", "dataType": "DECIMAL"}]}]}],
    "dqRulesCatalog": {"rules": [{"id": "dq-total-group", "evaluationStyle": "violation-select",
        "appliesTo": ["ent-group-own-funds"],
        "sqlExpression": "SELECT g.group_own_funds_id FROM analytics.group_own_funds g JOIN analytics.own_funds o "
                         "ON o.own_funds_id = g.own_funds_id WHERE g.eligible_own_funds_total_group_scr IS NOT NULL "
                         "AND ABS(g.eligible_own_funds_total_group_scr - (o.eligible_own_funds + "
                         "COALESCE(g.own_funds_other_financial_sectors, 0))) > 1.0"}]}}


def joined_instances(total: str, other: str = "100") -> tuple[rv.Instance, list[rv.Instance]]:
    of = rv.Instance("OwnFunds", "group own funds", {"eligibleOwnFunds": Decimal("1000000")})
    solo = rv.Instance("OwnFunds", "solo own funds", {"eligibleOwnFunds": Decimal("5")})
    g = rv.Instance("GroupOwnFunds", "group lines", {"ownFundsId": "group own funds",
                    "ownFundsOtherFinancialSectors": Decimal(other) * 1000, "eligibleOwnFundsTotalGroupScr": Decimal(total) * 1000})
    g.half = {"ownFundsOtherFinancialSectors": Decimal(500), "eligibleOwnFundsTotalGroupScr": Decimal(500)}
    return g, [of, solo, g]


def test_a_rule_over_two_linked_entities_runs_on_the_other_rows_of_the_report() -> None:
    index = rv.entity_index(JOINED)
    rule = JOINED["dqRulesCatalog"]["rules"][0]
    g, everyone = joined_instances("1100")
    assert rv.evaluate_rule(rule, index, g, everyone)["result"] == "pass"
    g, everyone = joined_instances("1150")
    assert rv.evaluate_rule(rule, index, g, everyone)["result"] == "fail"
    g, everyone = joined_instances("1101")
    assert rv.evaluate_rule(rule, index, g, everyone)["result"] == "fail (rounding only)"
    g, _ = joined_instances("1100")
    assert rv.evaluate_rule(rule, index, g, [g])["result"] == "not evaluable"


def test_an_identity_whose_whole_side_is_printed_blank_is_not_evaluable() -> None:
    spec = {"identities": [{"id": "lgt", "relationship": "x", "kind": "sum", "lhs": ["S.22.01.21/R0090/C0010"],
                            "rhs": ["S.23.01.01/R0580/C0010"]}]}
    cells = [{"code": "S.22.01.21/R0090/C0010", "value": "0", "unit": "EUR thousands", "status": "blank-as-zero"},
             {"code": "S.23.01.01/R0580/C0010", "value": "1000", "unit": "EUR thousands", "status": "agreed"}]
    out = rv.check_identities(spec, cells)[0]
    assert out["result"] == "not evaluable" and "blank" in out["reason"]
    cells[0] = {**cells[0], "value": "1000", "status": "agreed"}
    assert rv.check_identities(spec, cells)[0]["result"] == "pass"


def test_a_run_can_drop_identities_that_test_a_replaced_definition() -> None:
    spec = {"identities": [{"id": "keep"}, {"id": "old-definition"}]}
    assert [i["id"] for i in rv.drop_identities(spec, ["old-definition"])["identities"]] == ["keep"]
    assert rv.drop_identities(spec, []) == spec


def test_a_line_whose_best_estimate_the_dpm_prints_in_sub_columns_takes_their_sum() -> None:
    # S.12.01: unit-linked TP as a whole, risk margin and total sit in C0030; its best estimate sits only in C0040/C0050.
    cells = [{"code": f"S.12.01.02/{r}/{c}", "value": v, "unit": "EUR thousands", "status": "agreed"}
             for r, c, v in (("R0010", "C0030", "15172242"), ("R0030", "C0030", "0"), ("R0030", "C0040", "-360061"),
                             ("R0030", "C0050", "64312"), ("R0100", "C0030", "77288"), ("R0200", "C0030", "14953781"),
                             ("R0030", "C0020", "927452"), ("R0100", "C0020", "1173"), ("R0200", "C0020", "928625"))]
    spec = {"instances": [{"entity": "TechnicalProvision", "label": "line {col}",
                           "per_column": {"template": "S.12.01.02", "exclude": ["C0040", "C0050"]},
                           "attributes": {"bestEstimateLiability": {"rows": ["R0030"], "sub_columns": {"C0030": ["C0040", "C0050"]}},
                                          "riskMargin": {"rows": ["R0100"]}}}]}
    tps = {t.label: t for t in rv.project(spec, cells, rv.entity_index(ONTO))}
    assert sorted(tps) == ["line C0020", "line C0030"]
    assert tps["line C0030"].values["bestEstimateLiability"] == Decimal(-295749000)
    assert tps["line C0030"].sources["bestEstimateLiability"] == ["S.12.01.02/R0030/C0040", "S.12.01.02/R0030/C0050"]
    assert tps["line C0020"].values["bestEstimateLiability"] == Decimal(927452000)
