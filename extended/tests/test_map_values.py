# ABOUTME: Tests for map_values: typelists and product-model clause patterns as value-level units mapped onto Verum.
# ABOUTME: Covers unit text, hints from the column run, candidate pools, decision resolution and lineage rows.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import map_values as mv
from map_standards import Candidate

TYPELIST = {"name": "PolicyPeriodStatus", "description": "Status of a policy period", "table": "pctl_policyperiodstatus",
            "used_by": ["pc_policyperiod.status", "pc_job.periodstatus"],
            "codes": [{"code": "Draft", "name": "Draft", "description": "", "priority": 1, "retired": False},
                      {"code": "Bound", "name": "Bound", "description": "", "priority": 2, "retired": False},
                      {"code": "Old", "name": "Old", "description": "", "priority": None, "retired": True}]}
COLUMN_RUN = [
    {"subject_label": "pc_policyperiod.status", "object_label": "Policy.policyStatus", "agreement": "agree-target"},
    {"subject_label": "pc_job.periodstatus", "object_label": "", "agreement": "agree-none"},
]
CLAUSE = {"code": "BOPTenantFireCov", "name": "Tenants Fire Liability", "clausetype": "Coverage",
          "owningentitytype": "BusinessOwnersLine", "coveragecategory": "BOPLiabilityCat",
          "coveragesubtype": "BusinessOwnersCov", "coveredpartytype": "ThirdParty",
          "terms": [{"name": "Tenants Fire Liability Limit", "covtermtype": "Option", "modeltype": "Limit",
                     "options": ["50000", "100000"]}],
          "lines": ["BOPLine"], "states": ["CA", "NY"]}


def test_typelist_unit_lists_codes_users_and_column_run_hints() -> None:
    unit = mv.typelist_unit(TYPELIST, "PolicyCenter", mv.column_hints(COLUMN_RUN))

    assert unit.key == "pctl_policyperiodstatus.typecode" and unit.subject_id == "PolicyPeriodStatus.typecode"
    assert unit.kind == "typelist"
    assert "PolicyCenter typelist PolicyPeriodStatus: Status of a policy period" in unit.text
    assert "3 codes: Draft; Bound; Old (retired)" in unit.text
    assert "Used by typekey columns: pc_policyperiod.status, pc_job.periodstatus" in unit.text
    assert unit.hints == ["Policy.policyStatus"]
    assert "pc_policyperiod.status -> Policy.policyStatus (agree-target)" in unit.text


def test_clause_unit_describes_pattern_terms_and_availability() -> None:
    unit = mv.clause_unit(CLAUSE)

    assert unit.key == "pc_etlclausepattern.BOPTenantFireCov" and unit.subject_id == "ClausePattern.BOPTenantFireCov"
    assert unit.kind == "coverage pattern"
    assert 'Coverage pattern BOPTenantFireCov "Tenants Fire Liability" on BusinessOwnersLine' in unit.text
    assert "Tenants Fire Liability Limit (Option, Limit; options 50000, 100000)" in unit.text
    assert "Lines: BOPLine. States with a lookup: CA, NY." in unit.text


def test_candidate_pool_puts_hints_first_and_terms_by_name() -> None:
    attrs = [Candidate("Policy", "policyStatus", "Status", 0.0), Candidate("Claim", "status", "Claim status", 0.0)]
    hits = [Candidate("Claim", "status", "Claim status", 0.4)]
    terms = [Candidate("Coverage", "", "A coverage", 0.5)]

    pool = mv.candidate_pool(["Policy.policyStatus"], hits, terms, attrs)

    assert [mv.target_name(c) for c in pool] == ["Policy.policyStatus", "Claim.status", "Coverage"]


def test_resolve_takes_index_or_a_known_label() -> None:
    pool = ["Policy.policyStatus", "Coverage"]
    known = {"Policy.policyStatus", "Coverage", "Exclusion", "Claim.status"}

    assert mv.resolve({"predicate": "skos:exactMatch", "target": 1}, pool, known) == "Coverage"
    assert mv.resolve({"predicate": "skos:relatedMatch", "target": None, "target_label": "Exclusion"}, pool, known) == "Exclusion"
    assert mv.resolve({"predicate": "skos:relatedMatch", "target": None, "target_label": "Nope"}, pool, known) is None
    assert mv.resolve({"predicate": "NONE", "target": 0}, pool, known) is None


def test_pattern_lineage_points_each_pattern_at_the_code_column() -> None:
    rows = mv.pattern_lineage([mv.clause_unit(CLAUSE)], "guidewire_pc")

    assert rows == [{"database": "guidewire_pc", "table": "pc_etlclausepattern", "column": "codeidentifier",
                     "source_id": "ClausePattern.BOPTenantFireCov"}]


DPM_UNITS = [
    {"table": "mDomain", "source_id": "LB", "name": "Lines of businesses", "kind": "code list",
     "description": "Domain LB: Lines of businesses.", "count": 3,
     "values": [{"code": "x1", "label": "Medical expense"}, {"code": "x2", "label": "Fire"}]},
    {"table": "mMetric", "source_id": "mi100", "name": "Monetary|BC/Premiums written|CC/Ceded", "kind": "metric",
     "description": "Monetary; used in templates S.05.01.", "count": 1, "values": []},
]


def test_file_unit_lists_description_and_values_with_the_overflow_count() -> None:
    unit = mv.file_unit(DPM_UNITS[0], "EIOPA")

    assert unit.key == "mDomain.LB" and unit.subject_id == "LB" and unit.kind == "code list" and unit.table == "mDomain"
    assert unit.text == ("EIOPA code list Lines of businesses: Domain LB: Lines of businesses.\n"
                         "3 values: x1 = Medical expense; x2 = Fire (+1 more)")
    assert unit.hints == []


def test_file_unit_without_values_is_the_description_alone() -> None:
    unit = mv.file_unit(DPM_UNITS[1], "EIOPA")

    assert unit.text == "EIOPA metric Monetary|BC/Premiums written|CC/Ceded: Monetary; used in templates S.05.01."


def test_load_units_reads_the_units_file_without_a_column_run(tmp_path: Path) -> None:
    path = tmp_path / "units.json"
    path.write_text(json.dumps(DPM_UNITS))
    source = mv.ValueSource("x", "x_std", "EIOPA", None, patterns=False, units_file=path)

    assert [u.key for u in mv.load_units(source)] == ["mDomain.LB", "mMetric.mi100"]


def test_load_units_still_reads_typelists_for_sources_without_a_units_file(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "out" / "gw").mkdir(parents=True)
    (tmp_path / "out" / "gw" / "typelists.json").write_text(json.dumps([TYPELIST]))
    column_run = tmp_path / "mapping.tsv"
    column_run.write_text("subject_label\tobject_label\tagreement\npc_policyperiod.status\tPolicy.policyStatus\tagree-target\n")
    source = mv.ValueSource("gw", "guidewire_pc", "PolicyCenter", column_run, patterns=False)

    units = mv.load_units(source)

    assert [u.key for u in units] == ["pctl_policyperiodstatus.typecode"] and units[0].hints == ["Policy.policyStatus"]


def test_eiopa_source_is_registered_with_its_units_file() -> None:
    source = mv.SOURCES["eiopa"]

    assert (source.standard, source.label) == ("eiopa_dpm", "EIOPA Solvency II DPM 2.10.0")
    assert source.units_file == Path("out/eiopa/units.json") and source.column_run is None and not source.patterns


def test_file_unit_carries_hints_from_the_units_file() -> None:
    cell = {"table": "aps_cell", "source_id": "S.23.01.01/R0580/C0010", "name": "Monetary|BC/SCR", "kind": "reported cell",
            "description": "Reported in S.23.01.01.", "count": 1, "values": [], "hints": ["CapitalRequirement.solvencyCR"]}

    unit = mv.file_unit(cell, "EIOPA public disclosure")

    assert unit.key == "aps_cell.S.23.01.01/R0580/C0010" and unit.hints == ["CapitalRequirement.solvencyCR"]


def test_public_disclosure_cell_source_is_registered_with_its_units_file() -> None:
    source = mv.SOURCES["eiopa-aps"]

    assert source.standard == "eiopa_aps" and source.units_file == Path("out/eiopa-aps/units.json")
    assert "2.8.2" in source.label and source.column_run is None and not source.patterns
    rules = mv.value_rules(source)
    assert "reported data point" in rules and "value-domain" in rules


def test_value_rules_open_with_the_source_about_text_and_keep_the_shared_predicate_rules() -> None:
    eiopa = mv.value_rules(mv.SOURCES["eiopa"])
    guidewire = mv.value_rules(mv.SOURCES["claimcenter-values"])

    assert eiopa.startswith(mv.SOURCES["eiopa"].about) and "Guidewire" not in eiopa
    assert guidewire.startswith("You map value-level content of Guidewire ClaimCenter")
    assert eiopa.split("For each unit pick", 1)[1] == guidewire.split("For each unit pick", 1)[1]


def test_embed_or_none_keeps_order_and_marks_rejected() -> None:
    import map_values as mv

    def fake(texts, params, kind):
        if any("bad" in t for t in texts):
            raise mv.Rejected("input rejected by content safety screening")
        return [[1.0] for _ in texts]

    out = mv.embed_or_none(["ok", "bad", "ok2"], None, fake)
    assert out == [[1.0], None, [1.0]]


def test_unit_texts_keyed_by_unit(tmp_path) -> None:
    units = [{"table": "mDomain", "source_id": "LB", "name": "Lines of business", "kind": "code list",
              "description": "Domain LB.", "values": [{"code": "x1", "label": "Motor"}], "count": 1}]
    (tmp_path / "units.json").write_text(json.dumps(units))
    src = mv.ValueSource("t", "t_std", "Test", None, patterns=False, units_file=tmp_path / "units.json")
    texts = mv.unit_texts(src)
    assert list(texts) == ["mDomain.LB"] and "x1 = Motor" in texts["mDomain.LB"]
