# ABOUTME: Tests for productmodel_to_rows: PolicyCenter product-model XML becomes rows in PolicyCenter's own pattern tables.
# ABOUTME: Fixtures copy the real shapes: a coverage pattern with an option term, its lookups, display names, an exclusion.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import productmodel_to_rows as pm

COVERAGE = """<?xml version="1.0"?>
<CoveragePattern codeIdentifier="BOPTenantFireCov" coverageCategory="BOPLiabilityCat" coverageSubtype="BusinessOwnersCov"
  coveredPartyType="ThirdParty" existence="Required" owningEntityType="BusinessOwnersLine" policyLinePattern="BOPLine"
  priority="5" public-id="BOPTenantFireCov">
  <CovTerms>
    <OptionCovTermPattern codeIdentifier="BOPTenantsFireLiabBaseLimit" coverageColumn="ChoiceTerm1" modelType="Limit"
      public-id="BOPTenantsFireLiabBaseLimit" valueType="money">
      <Options>
        <CovTermOpt codeIdentifier="wKgURfK7adoAAAAA" currency="usd" optionCode="50000" public-id="wKgURfK7adoAAAAA" value="50000"/>
        <CovTermOpt codeIdentifier="wKgOther" optionCode="Unlimited" public-id="wKgOther" value="Unlimited"/>
      </Options>
    </OptionCovTermPattern>
  </CovTerms>
</CoveragePattern>"""
LOOKUPS = """<?xml version="1.0"?>
<import>
  <CoverageLookup public-id="wKjIlV_mMEUAAAAA">
    <Availability>Available</Availability>
    <CoveragePatternCode>BOPTenantFireCov</CoveragePatternCode>
    <EndEffectiveDate/>
    <PolicyLinePatternCode>BOPLine</PolicyLinePatternCode>
    <StartEffectiveDate>2000-01-01 00:00:00.000</StartEffectiveDate>
    <State/>
  </CoverageLookup>
  <BAExclLookup public-id="excl1">
    <Availability>Available</Availability>
    <ExclusionPatternCode>BOPMoldExcl</ExclusionPatternCode>
    <State>CA</State>
  </BAExclLookup>
</import>"""
EXCLUSION = """<?xml version="1.0"?>
<ExclusionPattern codeIdentifier="BOPMoldExcl" coverageCategory="BOPExclusionCat" owningEntityType="BusinessOwnersLine"
  policyLinePattern="BOPLine" public-id="BOPMoldExcl"/>"""
DISPLAY = """PolicyLine_BOPLine.CoveragePattern_BOPTenantFireCov.Name = Tenants Fire Liability
PolicyLine_BOPLine.CoveragePattern_BOPTenantFireCov.CovTerm_BOPTenantsFireLiabBaseLimit.Name = Tenants Fire Liability Limit
PolicyLine_BOPLine.CoveragePattern_BOPTenantFireCov.CovTerm_BOPTenantsFireLiabBaseLimit.CovTermOpt_wKgURfK7adoAAAAA.Description = 50,000
PolicyLine_BOPLine.ExclusionPattern_BOPMoldExcl.Name = Mold Exclusion
"""
COLUMNS = {
    "pc_etlclausepattern": ["id", "clausetype", "codeidentifier", "coveragecategory", "coveragesubtype", "coveredpartytype",
                            "name", "owningentitytype", "patternid", "publicid", "subtype"],
    "pc_etlcovtermpattern": ["id", "clausepatternid", "code", "codeidentifier", "columnname", "covtermtype", "modeltype",
                             "name", "patternid", "publicid", "subtype"],
    "pc_etlcovtermoption": ["id", "codeidentifier", "coveragetermpatternid", "currency", "optioncode", "patternid",
                            "publicid", "subtype", "value"],
    "pc_covlookup": ["id", "availability", "coveragepatterncode", "createtime", "endeffectivedate", "policylinepatterncode",
                     "publicid", "retired", "starteffectivedate", "state", "subtype", "updatetime"],
    "pc_excllookup": ["id", "availability", "exclusionpatterncode", "policylinepatterncode", "publicid", "state", "subtype"],
}


def write(tmp_path: Path) -> tuple[Path, Path]:
    pm_dir = tmp_path / "productmodel/policylinepatterns/BOPLine/coveragepatterns"
    pm_dir.mkdir(parents=True)
    (pm_dir / "BOPTenantFireCov.xml").write_text(COVERAGE)
    (pm_dir / "BOPTenantFireCov-lookups.xml").write_text(LOOKUPS)
    (pm_dir / "BOPMoldExcl.xml").write_text(EXCLUSION)
    display = tmp_path / "productmodel.display.properties"
    display.write_text(DISPLAY)
    return tmp_path / "productmodel", display


def test_patterns_become_clause_term_and_option_rows_with_display_names(tmp_path: Path) -> None:
    rows = pm.load(*write(tmp_path), COLUMNS)

    clauses = {r["codeidentifier"]: r for r in rows["pc_etlclausepattern"]}
    assert clauses["BOPTenantFireCov"]["name"] == "Tenants Fire Liability"
    assert clauses["BOPTenantFireCov"]["clausetype"] == "Coverage"
    assert clauses["BOPTenantFireCov"]["coveredpartytype"] == "ThirdParty"
    assert clauses["BOPMoldExcl"]["clausetype"] == "Exclusion" and clauses["BOPMoldExcl"]["name"] == "Mold Exclusion"
    term = rows["pc_etlcovtermpattern"][0]
    assert (term["clausepatternid"], term["covtermtype"], term["modeltype"], term["name"]) == (
        clauses["BOPTenantFireCov"]["id"], "Option", "Limit", "Tenants Fire Liability Limit")
    options = rows["pc_etlcovtermoption"]
    assert [(o["optioncode"], o["value"], o["coveragetermpatternid"]) for o in options] == [
        ("50000", "50000", term["id"]), ("Unlimited", None, term["id"])]


def test_lookups_go_to_their_lookup_tables_by_suffix(tmp_path: Path) -> None:
    rows = pm.load(*write(tmp_path), COLUMNS)

    cov = rows["pc_covlookup"][0]
    assert (cov["coveragepatterncode"], cov["policylinepatterncode"], cov["availability"], cov["state"]) == (
        "BOPTenantFireCov", "BOPLine", "Available", None)
    assert cov["starteffectivedate"] == "2000-01-01 00:00:00.000" and cov["subtype"] == "CoverageLookup"
    assert (cov["createtime"], cov["updatetime"], cov["retired"]) == (pm.LOAD_TIME, pm.LOAD_TIME, 0)
    excl = rows["pc_excllookup"][0]
    assert (excl["exclusionpatterncode"], excl["state"], excl["subtype"]) == ("BOPMoldExcl", "CA", "BAExclLookup")


def test_insert_sql_quotes_values_and_nulls(tmp_path: Path) -> None:
    rows = pm.load(*write(tmp_path), dict(sorted(COLUMNS.items())))  # the lineage lists tables alphabetically

    sql = pm.insert_sql(rows)

    assert "insert into pc_etlclausepattern (id, clausetype, codeidentifier" in sql
    assert "'Tenants Fire Liability'" in sql and "NULL" in sql
    assert sql.count("insert into pc_etlcovtermoption") == 1
    order = [sql.index(f"insert into {t} ") for t in ("pc_etlclausepattern", "pc_etlcovtermpattern", "pc_etlcovtermoption")]
    assert order == sorted(order)
