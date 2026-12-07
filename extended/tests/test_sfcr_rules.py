# ABOUTME: Tests for sfcr_rules: model loading by rule id, binding values from extracted cells with unit scaling, and
# ABOUTME: the DuckDB runner (violation-select and predicate rules, one passing and one failing row each, missing inputs).
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations
import os

import json
import sys
from decimal import Decimal
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sfcr_rules as sr

HERE = Path(__file__).resolve().parents[1]

MODEL = {"ontology": {
    "version": "v9.9",
    "entityDomains": [{"id": "d", "name": "D", "entities": [
        {"id": "ent-capital-requirement", "name": "CapitalRequirement", "coreAttributes": [{"name": "solvencyCR"}, {"name": "minimumCR"}]},
        {"id": "ent-own-funds", "name": "OwnFunds", "coreAttributes": [{"name": "totalOwnFunds"}]}]}],
    "objectProperties": {"ent-solvency-ii-report": {"entityName": "SolvencyIIReport", "properties": [
        {"name": "scrCoverageRatio", "businessDescription": "SCR coverage ratio."}]},
        "ent-capital-requirement": {"entityName": "CapitalRequirement", "properties": [
            {"name": "solvencyCR", "businessDescription": "Solvency Capital Requirement (EUR)"}]}},
    "dqRulesCatalog": {"summary": {}, "rules": [
        {"id": "dq-mcr-corridor", "name": "MCR corridor", "evaluationStyle": "violation-select", "severity": "CRITICAL",
         "description": "MCR between 25% and 45% of the SCR.", "appliesTo": ["ent-capital-requirement"],
         "sqlExpression": "SELECT c.req_id FROM analytics.capital_requirement c WHERE c.solvency_cr > 0 AND "
                          "(c.minimum_cr < 0.25 * c.solvency_cr OR c.minimum_cr > 0.45 * c.solvency_cr)"},
        {"id": "dq-coverage", "name": "Coverage above 100%", "evaluationStyle": "predicate", "severity": "ERROR",
         "description": "Coverage at least 1.00.", "appliesTo": ["ent-solvency-ii-report"],
         "sqlExpression": "scrCoverageRatio >= 1.00"}]}}}


def write_model(tmp_path: Path) -> Path:
    path = tmp_path / "model.json"
    path.write_text(json.dumps(MODEL))
    return path


def cell(code: str, value: str | None, unit: str = "EUR thousands", status: str = "agreed", page: int = 90) -> dict:
    t, r, c = code.split("/")
    return {"code": code, "template": t, "row": r, "col": c, "value": value, "unit": unit, "page": page, "status": status}


def test_model_gives_rules_by_id_version_and_attributes(tmp_path: Path) -> None:
    model = sr.load_model(write_model(tmp_path))

    assert model.version == "v9.9" and set(model.rules) == {"dq-mcr-corridor", "dq-coverage"}
    assert model.has_attribute("CapitalRequirement.minimumCR") and model.has_attribute("SolvencyIIReport.scrCoverageRatio")
    assert not model.has_attribute("CapitalRequirement.unknownThing")
    assert model.description("CapitalRequirement.solvencyCR") == "Solvency Capital Requirement (EUR)"


def test_binding_value_scales_thousands_and_percent_and_adds_several_cells() -> None:
    cells = {c["code"]: c for c in [cell("S.23.01.01/R0500/C0020", "1518364"), cell("S.23.01.01/R0500/C0030", "0"),
                                    cell("S.23.01.01/R0620/C0010", "153", unit="percent")]}

    tier1 = sr.binding_value({"id": "tier1", "cells": ["S.23.01.01/R0500/C0020", "S.23.01.01/R0500/C0030"]}, cells)
    ratio = sr.binding_value({"id": "ratio", "cells": ["S.23.01.01/R0620/C0010"]}, cells)

    assert {k: tier1[k] for k in ("value", "missing", "unit")} == {"value": Decimal("1518364000"), "missing": [], "unit": "EUR"}
    assert {k: ratio[k] for k in ("value", "missing", "unit")} == {"value": Decimal("1.53"), "missing": [], "unit": "ratio"}
    assert ratio["stated"] == [{"unit": "percent", "printed": "153"}]


def test_binding_value_is_missing_when_a_cell_has_no_agreed_value() -> None:
    cells = {"S.23.01.01/R0580/C0010": cell("S.23.01.01/R0580/C0010", None, status="disagree")}

    value = sr.binding_value({"id": "scr", "cells": ["S.23.01.01/R0580/C0010", "S.23.01.01/R0600/C0010"]}, cells)

    assert value["value"] is None and value["missing"] == ["S.23.01.01/R0580/C0010", "S.23.01.01/R0600/C0010"]


@pytest.mark.parametrize("mcr, result", [(Decimal("481427000"), "pass"), (Decimal("500000000"), "fail")])
def test_violation_select_rule_passes_when_no_row_is_returned(tmp_path: Path, mcr: Decimal, result: str) -> None:
    rule = sr.load_model(write_model(tmp_path)).rules["dq-mcr-corridor"]

    rows = sr.run_rule(rule, [{"label": "MCR", "inputs": {"solvency_cr": Decimal("1069838000"), "minimum_cr": mcr}}])

    assert [r["result"] for r in rows] == [result]


@pytest.mark.parametrize("ratio, result", [(Decimal("1.53"), "pass"), (Decimal("0.97"), "fail")])
def test_predicate_rule_passes_when_the_expression_is_true(tmp_path: Path, ratio: Decimal, result: str) -> None:
    rule = sr.load_model(write_model(tmp_path)).rules["dq-coverage"]

    rows = sr.run_rule(rule, [{"label": "Report", "inputs": {"scrCoverageRatio": ratio}}])

    assert [r["result"] for r in rows] == [result]


def test_a_missing_input_is_not_evaluated_and_never_a_pass(tmp_path: Path) -> None:
    rule = sr.load_model(write_model(tmp_path)).rules["dq-mcr-corridor"]

    rows = sr.run_rule(rule, [{"label": "MCR", "inputs": {"solvency_cr": Decimal("1069838000"), "minimum_cr": None}}])

    assert rows[0]["result"] == "not evaluated" and rows[0]["missing"] == ["minimum_cr"]


def test_an_input_the_rule_does_not_name_is_refused(tmp_path: Path) -> None:
    rule = sr.load_model(write_model(tmp_path)).rules["dq-mcr-corridor"]

    with pytest.raises(ValueError, match="not_in_rule"):
        sr.run_rule(rule, [{"label": "MCR", "inputs": {"not_in_rule": Decimal(1)}}])


def test_rule_result_is_fail_if_any_row_fails_and_not_evaluated_if_any_row_is_missing() -> None:
    assert sr.rule_result([{"result": "pass"}, {"result": "fail"}]) == "fail"
    assert sr.rule_result([{"result": "pass"}, {"result": "not evaluated"}]) == "not evaluated"
    assert sr.rule_result([{"result": "pass"}, {"result": "pass"}]) == "pass"


def test_evaluate_runs_every_configured_rule_from_bindings_and_cells(tmp_path: Path) -> None:
    model = sr.load_model(write_model(tmp_path))
    config = {"bindings": [{"id": "scr", "attribute": "CapitalRequirement.solvencyCR", "cells": ["S.23.01.01/R0580/C0010"]},
                           {"id": "mcr", "attribute": "CapitalRequirement.minimumCR", "cells": ["S.23.01.01/R0600/C0010"]},
                           {"id": "cov", "attribute": "SolvencyIIReport.scrCoverageRatio", "cells": ["S.23.01.01/R0620/C0010"]}],
              "rules": [{"id": "dq-mcr-corridor", "rows": [{"label": "MCR", "inputs": {"solvency_cr": "scr", "minimum_cr": "mcr"}}]},
                        {"id": "dq-coverage", "rows": [{"label": "Report", "inputs": {"scrCoverageRatio": "cov"}}], "fit": "Note.",
                         "plain": "Coverage at least 100%.", "check": {"kind": "share", "value": "a", "of": "b"}}]}
    cells = [cell("S.23.01.01/R0580/C0010", "1069838"), cell("S.23.01.01/R0600/C0010", "481427"),
             cell("S.23.01.01/R0620/C0010", None, unit="percent", status="one-reader")]

    results = {r["id"]: r for r in sr.evaluate(config, model, cells)}

    assert results["dq-mcr-corridor"]["result"] == "pass"
    assert results["dq-coverage"]["result"] == "not evaluated" and results["dq-coverage"]["fit"] == "Note."
    assert results["dq-coverage"]["plain"] == "Coverage at least 100%." and results["dq-coverage"]["check"]["kind"] == "share"
    assert results["dq-mcr-corridor"]["rows"][0]["inputs"] == {"solvency_cr": "1069838000", "minimum_cr": "481427000"}


@pytest.mark.skipif(not os.environ.get("VERUM_INCUBATOR"), reason="needs a Verum ontology checkout in VERUM_INCUBATOR")
def test_the_reviewed_bindings_name_existing_attributes_and_dictionary_cells() -> None:
    config = yaml.safe_load((HERE / "sfcr_bindings.yaml").read_text())
    model_path = sr.incubator_path(config["model"]["path"])
    cells_path = HERE / "out" / "sfcr" / "cells-2.8.2.json"
    if not (model_path.exists() and cells_path.exists()):
        pytest.skip("model or cell dictionary not on disk")
    model = sr.load_model(model_path)
    dictionary = {c["code"] for c in json.loads(cells_path.read_text())}

    patched = accepted_patch_attributes()   # a rule input only (figure: false) may name an attribute an accepted patch adds
    assert model.version == config["model"]["version"]
    for b in config["bindings"]:
        assert model.has_attribute(b["attribute"]) or (b.get("figure") is False and b["attribute"] in patched), b["id"]
        assert set(b["cells"]).union(*b.get("alternatives", []), b.get("group_cells", [])) <= group_dictionary(), b["id"]
    ids = {b["id"] for b in config["bindings"]}
    for r in config["rules"]:
        assert r["id"] in model.rules
        for row in r["rows"]:
            used = {**row["inputs"], **row.get("if_read", {}), **row.get("optional", {})}
            assert {v for v in used.values() if v} <= ids, r["id"]


def group_dictionary() -> set[str]:
    """Cells of the solo and the group module (group_cells name group templates)."""
    return {c["code"] for c in json.loads((HERE / "out" / "sfcr" / "cells-2.8.2-aps-apg.json").read_text())}


def accepted_patch_attributes() -> set[str]:
    """Term.attribute of every attribute_add in the three patches, for proposals that Serge accepted."""
    out = set()
    for path in ("../../reverse-feed/fixes/sii-fix-patch.yaml", "../../ff-top100/fixes/ff-fix-patch.yaml",
                 "../../ff-top100/rf/rf-top100-patch.yaml"):
        for proposal in yaml.safe_load((HERE / path).read_text())["proposals"]:
            if proposal.get("decision", {}).get("choice") == "accept":
                out |= {f"{e['entity']}.{e['attribute']['name']}" for e in proposal["edits"] if e["op"] == "attribute_add"}
    return out


def test_a_rule_input_takes_a_binding_only_when_the_binding_names_that_attribute(tmp_path: Path) -> None:
    model = sr.load_model(write_model(tmp_path))
    config = {"bindings": [{"id": "scr", "attribute": "CapitalRequirement.solvencyCR", "cells": ["S.23.01.01/R0580/C0010"]},
                           {"id": "mcr", "attribute": "OwnFunds.totalOwnFunds", "cells": ["S.23.01.01/R0600/C0010"]}],
              "rules": [{"id": "dq-mcr-corridor", "rows": [{"label": "MCR", "inputs": {"solvency_cr": "scr", "minimum_cr": "mcr"}}]}]}
    cells = [cell("S.23.01.01/R0580/C0010", "1069838"), cell("S.23.01.01/R0600/C0010", "481427")]

    result = sr.evaluate(config, model, cells)[0]

    assert result["result"] == "not evaluated" and result["rows"][0]["missing"] == ["minimum_cr"]
    assert result["rows"][0]["mismatched"] == {"minimum_cr": "binding mcr names OwnFunds.totalOwnFunds; the rule reads "
                                                              "minimum_cr of CapitalRequirement"}


def test_attribute_names_match_rule_columns_in_snake_or_camel_case(tmp_path: Path) -> None:
    model = sr.load_model(write_model(tmp_path))

    assert sr.reads_attribute(model.rules["dq-mcr-corridor"], "solvency_cr", "CapitalRequirement.solvencyCR", model)
    assert sr.reads_attribute(model.rules["dq-coverage"], "scrCoverageRatio", "SolvencyIIReport.scrCoverageRatio", model)
    assert not sr.reads_attribute(model.rules["dq-coverage"], "scrCoverageRatio", "OwnFunds.solvencyCoverageRatio", model)


PROPOSED = {"dq-of-ratio": {
    "id": "dq-of-ratio", "evaluationStyle": "violation-select", "appliesTo": ["ent-own-funds", "ent-capital-requirement"],
    "sqlExpression": "SELECT o.own_funds_id FROM analytics.own_funds o JOIN analytics.capital_requirement c ON c.own_funds_id = "
                     "o.own_funds_id WHERE c.solvency_cr > 0 AND ABS(o.solvency_coverage_ratio - (o.eligible_own_funds / "
                     "c.solvency_cr)) > {ratio_tolerance}",
    "tolerance": {"kind": "ratio", "basis": "stated-precision"}}}


def proposed_model(tmp_path: Path) -> sr.Model:
    base = sr.load_model(write_model(tmp_path))
    base.entities["ent-own-funds"] = "OwnFunds"
    return sr.Model(base.version, PROPOSED, {**base.attributes, "OwnFunds.eligibleOwnFunds": "", "OwnFunds.solvencyCoverageRatio": ""},
                    base.entities)


@pytest.mark.parametrize("printed, result", [("153", "pass"), ("150", "fail")])
def test_a_rule_over_two_joined_tables_runs_with_a_tolerance_from_the_printed_precision(tmp_path: Path, printed: str,
                                                                                         result: str) -> None:
    config = {"bindings": [{"id": "eof", "attribute": "OwnFunds.eligibleOwnFunds", "cells": ["S.23.01.01/R0540/C0010"]},
                           {"id": "ratio", "attribute": "OwnFunds.solvencyCoverageRatio", "cells": ["S.23.01.01/R0620/C0010"]},
                           {"id": "scr", "attribute": "CapitalRequirement.solvencyCR", "cells": ["S.23.01.01/R0580/C0010"]}],
              "rules": [{"id": "dq-of-ratio", "rows": [{"label": "Ratio", "inputs": {
                  "own_funds.eligible_own_funds": "eof", "own_funds.solvency_coverage_ratio": "ratio",
                  "capital_requirement.solvency_cr": "scr"}}]}]}
    cells = [cell("S.23.01.01/R0540/C0010", "1633944"), cell("S.23.01.01/R0580/C0010", "1069838"),
             cell("S.23.01.01/R0620/C0010", printed, unit="percent")]

    out = sr.evaluate(config, proposed_model(tmp_path), cells)[0]

    assert out["result"] == result and out["rows"][0]["mismatched"] == {}
    assert out["rows"][0]["parameters"] == {"ratio_tolerance": "0.005"}


def test_ratio_tolerance_follows_the_printed_decimals_and_amount_tolerance_the_rounding_unit() -> None:
    assert sr.stated_tolerance({"kind": "ratio", "basis": "stated-precision"}, [{"unit": "percent", "printed": "257.5"}]) == \
        {"ratio_tolerance": Decimal("0.0005")}
    assert sr.stated_tolerance({"kind": "amount", "basis": "stated-precision", "figures": 3},
                               [{"unit": "EUR thousands", "printed": "11455192"}]) == {"amount_tolerance": Decimal("1500")}
    assert sr.stated_tolerance(None, []) == {}


@pytest.mark.skipif(not os.environ.get("VERUM_INCUBATOR"), reason="needs a Verum ontology checkout in VERUM_INCUBATOR")
def test_proposed_rules_load_by_id_and_run_beside_the_model_rules(tmp_path: Path) -> None:
    path = tmp_path / "proposed.yaml"
    path.write_text(yaml.safe_dump({"modelVersion": "v9.9", "rules": [
        {"id": "dq-cov-of", "evaluationStyle": "predicate", "appliesTo": ["ent-own-funds"], "sqlExpression": "solvencyCoverageRatio >= 1.00",
         "proposal": {"kind": "variant", "replacesOrAmends": "dq-coverage"}}]}))
    model = sr.load_model(write_model(tmp_path))
    model.entities["ent-own-funds"] = "OwnFunds"
    config = {"bindings": [{"id": "cov", "attribute": "OwnFunds.solvencyCoverageRatio", "cells": ["S.23.01.01/R0620/C0010"]}],
              "proposals": {"path": str(path), "rules": [{"id": "dq-cov-of", "rows": [{"label": "OF", "inputs": {"solvencyCoverageRatio": "cov"}}]}]}}

    out = sr.evaluate_proposed(config, model, [cell("S.23.01.01/R0620/C0010", "153", unit="percent")])

    assert [(r["id"], r["result"], r["proposal"]["replacesOrAmends"]) for r in out] == [("dq-cov-of", "pass", "dq-coverage")]
    assert sr.evaluate_proposed({"bindings": []}, model, []) == []


@pytest.mark.skipif(not os.environ.get("VERUM_INCUBATOR"), reason="needs a Verum ontology checkout in VERUM_INCUBATOR")
def test_the_written_proposal_file_has_the_four_proposed_rules() -> None:
    config = yaml.safe_load((HERE / "sfcr_bindings.yaml").read_text())
    path = sr.incubator_path(config["proposals"]["path"])
    if not path.exists():
        pytest.skip("proposal file not on disk")
    rules = sr.load_proposals(path)

    assert set(rules) == {"dq-own-funds-solvency-ratio-identity", "dq-own-funds-coverage-above-100pct",
                          "dq-written-premium-net-not-exceed-gross", "dq-technical-provision-identity"}
    assert {r["id"] for r in config["proposals"]["rules"]} == set(rules)


def test_ontology_paths_resolve_from_the_env_root_only(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("VERUM_INCUBATOR", str(tmp_path))
    assert sr.incubator_path("data/ontology/x.json") == tmp_path / "data/ontology/x.json"

    monkeypatch.delenv("VERUM_INCUBATOR")
    with pytest.raises(EnvironmentError):
        sr.incubator_path("data/ontology/x.json")


def test_the_bindings_file_names_no_absolute_path() -> None:
    config = yaml.safe_load((HERE / "sfcr_bindings.yaml").read_text())

    assert not Path(config["model"]["path"]).is_absolute()
    assert not Path(config["proposals"]["path"]).is_absolute()


def test_a_fail_that_the_printed_rounding_explains_is_rounding_only(tmp_path: Path) -> None:
    rule = sr.load_model(write_model(tmp_path)).rules["dq-mcr-corridor"]
    row = {"label": "MCR at the 45% cap", "inputs": {"solvency_cr": Decimal("1249628000"), "minimum_cr": Decimal("562333000")},
           "half": {"solvency_cr": Decimal("500"), "minimum_cr": Decimal("500")}}
    assert [r["result"] for r in sr.run_rule(rule, [row])] == ["fail (rounding only)"]
    far = {**row, "inputs": {"solvency_cr": Decimal("1249628000"), "minimum_cr": Decimal("600000000")}}
    assert [r["result"] for r in sr.run_rule(rule, [far])] == ["fail"]
    assert sr.rule_result([{"result": "pass"}, {"result": "fail (rounding only)"}]) == "fail (rounding only)"


def test_half_a_printed_unit_follows_each_input_cell() -> None:
    stated = [{"unit": "EUR thousands", "printed": "1"}, {"unit": "EUR thousands", "printed": "2"}]
    assert sr.half_units(stated) == Decimal("1000")
    assert sr.half_units([{"unit": "percent", "printed": "153.25"}]) == Decimal("0.00005")


def test_a_rule_that_selects_a_column_the_entity_lacks_is_ill_formed_not_a_crash() -> None:
    rule = {"id": "r", "evaluationStyle": "violation-select",
            "sqlExpression": "SELECT id FROM analytics.capital_requirement WHERE solvency_cr IS NOT NULL AND solvency_cr > 0 AND solvency_ratio IS NOT NULL AND ABS(solvency_ratio - 1) > 0.0001"}
    rows = [{"label": "x", "inputs": {"solvency_cr": Decimal("10"), "solvency_ratio": Decimal("2")}}]
    out = sr.run_rule(rule, rows)
    assert out[0]["result"] == "ill-formed" and "id" in out[0]["why"]
    assert sr.rule_result(out) == "ill-formed"
    assert sr.rule_result(out + [{"result": "fail"}]) == "fail"


def test_evaluate_marks_a_rule_ill_formed_when_the_bindings_give_a_column_its_sql_does_not_read(tmp_path: Path) -> None:
    model = sr.load_model(write_model(tmp_path))
    config = {"bindings": [{"id": "cov", "attribute": "SolvencyIIReport.scrCoverageRatio", "cells": ["S.23.01.01/R0620/C0010"]}],
              "rules": [{"id": "dq-mcr-corridor", "rows": [{"label": "MCR", "inputs": {"scrCoverageRatio": "cov"}}]}]}
    out = sr.evaluate(config, model, [cell("S.23.01.01/R0620/C0010", "153", unit="percent")])[0]
    assert out["result"] == "ill-formed" and "scrCoverageRatio" in out["rows"][0]["why"]


def test_a_column_the_model_has_but_no_binding_gives_is_a_missing_input_not_an_ill_formed_rule(tmp_path: Path) -> None:
    base = sr.load_model(write_model(tmp_path))
    corridor = {**base.rules["dq-mcr-corridor"], "sqlExpression": base.rules["dq-mcr-corridor"]["sqlExpression"] + " OR c.minimum_c_r_x > 0"}
    unknown = {**corridor, "id": "unknown", "sqlExpression": base.rules["dq-mcr-corridor"]["sqlExpression"] + " OR c.no_such_thing > 0"}
    attrs = {**base.attributes, "CapitalRequirement.minimumCRX": ""}
    model = sr.Model(base.version, {"dq-mcr-corridor": corridor, "unknown": unknown}, attrs, base.entities)
    config = {"bindings": [{"id": "scr", "attribute": "CapitalRequirement.solvencyCR", "cells": ["S.23.01.01/R0580/C0010"]},
                           {"id": "mcr", "attribute": "CapitalRequirement.minimumCR", "cells": ["S.23.01.01/R0600/C0010"]}],
              "rules": [{"id": i, "rows": [{"label": "MCR", "inputs": {"solvency_cr": "scr", "minimum_cr": "mcr"}}]} for i in ("dq-mcr-corridor", "unknown")]}
    cells = [cell("S.23.01.01/R0580/C0010", "1069838"), cell("S.23.01.01/R0600/C0010", "481427")]
    out = {r["id"]: r for r in sr.evaluate(config, model, cells)}
    assert out["dq-mcr-corridor"]["result"] == "not evaluated" and out["dq-mcr-corridor"]["rows"][0]["missing"] == ["minimumCRX"]
    assert out["unknown"]["result"] == "ill-formed"


def test_a_binding_takes_an_alternative_template_when_its_own_cells_are_not_printed() -> None:
    binding = {"id": "cmcr", "cells": ["S.28.01.01/R0300/C0070"], "alternatives": [["S.28.02.01/R0300/C0130"]]}
    printed = sr.binding_value(binding, {"S.28.02.01/R0300/C0130": cell("S.28.02.01/R0300/C0130", "481427")})
    neither = sr.binding_value(binding, {})
    assert printed["value"] == Decimal("481427000") and printed["missing"] == []
    assert neither["value"] is None and neither["missing"] == ["S.28.01.01/R0300/C0070"]


def test_inputs_that_only_a_patched_rule_reads_join_the_row_only_when_the_rule_reads_them(tmp_path: Path) -> None:
    base = sr.load_model(write_model(tmp_path))
    pinned = base.rules["dq-mcr-corridor"]
    patched = {**pinned, "id": "patched", "sqlExpression": pinned["sqlExpression"]
               + " OR (c.combined_mcr IS NOT NULL AND c.combined_mcr > c.minimum_cr) OR COALESCE(c.tp_whole, 0) > c.solvency_cr"}
    attrs = {**base.attributes, "CapitalRequirement.combinedMcr": "", "CapitalRequirement.tpWhole": ""}
    model = sr.Model(base.version, {"dq-mcr-corridor": pinned, "patched": patched}, attrs, base.entities)
    bindings = [{"id": "scr", "attribute": "CapitalRequirement.solvencyCR", "cells": ["S.23.01.01/R0580/C0010"]},
                {"id": "mcr", "attribute": "CapitalRequirement.minimumCR", "cells": ["S.23.01.01/R0600/C0010"]},
                {"id": "cmcr", "attribute": "CapitalRequirement.combinedMcr", "cells": ["S.28.01.01/R0300/C0070"]},
                {"id": "whole", "attribute": "CapitalRequirement.tpWhole", "cells": ["S.02.01.02/R0530/C0010"]}]
    row = {"label": "MCR", "inputs": {"solvency_cr": "scr", "minimum_cr": "mcr"},
           "if_read": {"combined_mcr": "cmcr"}, "optional": {"tp_whole": "whole"}}
    config = {"bindings": bindings, "rules": [{"id": i, "rows": [row]} for i in ("dq-mcr-corridor", "patched")]}
    base_cells = [cell("S.23.01.01/R0580/C0010", "1069838"), cell("S.23.01.01/R0600/C0010", "481427")]

    without = {r["id"]: r for r in sr.evaluate(config, model, base_cells)}
    above = {r["id"]: r for r in sr.evaluate(config, model, base_cells + [cell("S.28.01.01/R0300/C0070", "500000")])}

    assert without["dq-mcr-corridor"]["result"] == "pass"
    assert without["patched"]["result"] == "not evaluated" and without["patched"]["rows"][0]["missing"] == ["combined_mcr"]
    assert above["patched"]["result"] == "fail" and above["patched"]["rows"][0]["inputs"]["tp_whole"] is None
