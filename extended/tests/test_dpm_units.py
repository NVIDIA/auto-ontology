# ABOUTME: Tests for dpm_units: EIOPA DPM code lists, metrics, measure groups and templates as value-level units.
# ABOUTME: Runs against a tiny in-memory SQLite database in the EBA DPM layout.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import dpm_units as du

SCHEMA = """
create table mLanguage (LanguageID integer, IsoCode text);
create table mConceptTranslation (ConceptID integer, LanguageID integer, Text text, Role text);
create table mDomain (DomainID integer, DomainCode text, DomainLabel text, IsTypedDomain boolean, ConceptID integer);
create table mMember (MemberID integer, DomainID integer, MemberCode text, MemberLabel text, ConceptID integer);
create table mMetric (CorrespondingMemberID integer, DataType text, ReferencedDomainID integer, ReferencedHierarchyID integer);
create table mHierarchy (HierarchyID integer, HierarchyCode text, HierarchyLabel text, DomainID integer, ConceptID integer);
create table mHierarchyNode (HierarchyID integer, MemberID integer, "Order" integer, Level integer);
create table mTable (TableID integer, TableCode text);
create table mTableCell (CellID integer, TableID integer, DPS text);
create table mTemplateOrTable (TemplateOrTableID integer, TemplateOrTableCode text, TemplateOrTableLabel text,
                               TemplateOrTableType text, ParentTemplateOrTableID integer);
create table mModule (ModuleID integer, ModuleCode text);
create table mModuleBusinessTemplate (ModuleID integer, BusinessTemplateID integer);
create table mTableAxis (AxisID integer, TableID integer);
create table mAxis (AxisID integer, IsOpenAxis boolean);
create table mAxisOrdinate (AxisID integer, OrdinateID integer, OrdinateLabel text, "Order" integer);
create table mOpenAxisValueRestriction (AxisID integer, HierarchyID integer);
"""


def build(path: str | Path = ":memory:") -> sqlite3.Connection:
    db = sqlite3.connect(path)
    db.executescript(SCHEMA)
    db.execute("insert into mLanguage values (1, 'en'), (2, 'de')")
    ids = iter(range(1000, 2000))

    def concept(text: str, language: int = 1) -> int:
        cid = next(ids)
        db.execute("insert into mConceptTranslation values (?, ?, ?, 'label')", (cid, language, text))
        return cid

    def domain(did: int, code: str | None, label: str, typed: int = 0, translated: str | None = None) -> None:
        db.execute("insert into mDomain values (?, ?, ?, ?, ?)", (did, code, label, typed, concept(translated or label)))

    def member(mid: int, did: int, code: str, label: str) -> None:
        db.execute("insert into mMember values (?, ?, ?, ?, ?)", (mid, did, code, label, concept(label)))

    domain(1, "LB", "raw LB", translated="Lines of businesses")
    domain(2, "CU", "Currencies")
    domain(3, "BC", "Basic concepts")
    domain(4, "MET", "Metric domain")
    domain(5, "CS", "Consolidation scopes")
    domain(6, "ER", "Ratings", typed=1)
    domain(7, None, "Open")
    for mid, code, label in [(10, "x1", "Medical expense"), (11, "x2", "Income protection"), (12, "x3", "Workers"),
                             (13, "x4", "Fire")]:
        member(mid, 1, code, label)
    member(20, 2, "x9", "Euro")
    member(30, 3, "x10", "Premiums written")
    member(31, 3, "x11", "Claims incurred")
    member(50, 5, "x20", "Group")
    metrics = [(40, "mi100", "Metric: Monetary|BC/Premiums written|CC/Ceded", "Monetary", None, None),
               (41, "mi101", "Metric: Monetary|BC/Premiums written|CC/Gross", "Monetary", None, None),
               (42, "mi102", "Metric: Monetary|BC/Claims incurred|CC/Gross", "Monetary", None, None),
               (43, "ei1062", "Metric: Issuer country", "Enumeration/Code", 5, 100),
               (44, "ei2000", "Metric: Only in a group template", "String", None, None),
               (45, "ei3000", "Metric: Only in an ECB template", "String", None, None)]
    for mid, code, label, dtype, ref_domain, ref_hierarchy in metrics:
        member(mid, 4, code, label)
        db.execute("insert into mMetric values (?, ?, ?, ?)", (mid, dtype, ref_domain, ref_hierarchy))
    hierarchies = [(100, "6", "Line of business [general]", 1, [10, 11, 12]), (101, "7", "Too small", 1, [10, 11]),
                   (102, "8", "Unreferenced", 1, [10, 11, 12]), (103, "2", "Currency groups", 2, [20, 20, 20]),
                   (104, "9", "Open axis lines", 1, [11, 12, 13])]
    for hid, code, label, did, members in hierarchies:
        db.execute("insert into mHierarchy values (?, ?, ?, ?, ?)", (hid, code, label, did, concept(label)))
        for order, mid in enumerate(members):
            db.execute("insert into mHierarchyNode values (?, ?, ?, 1)", (hid, mid, order))
    db.execute("insert into mModule values (16, 'ars'), (2, 'aps')")
    groups = [(100, "S.05.01.02", "Premiums, claims and expenses", 16), (110, "S.05.01.01", "Premiums, claims and expenses", 2),
              (130, "S.06.02.01", "List of assets", 16), (120, "E.01.01.16", "ECB", 16)]
    tables = [(1, 101, 100, "S.05.01.02.01", ["mi100", "mi101", "mi102"]), (2, 111, 110, "S.05.01.01.01", ["mi100", "ei2000"]),
              (3, 131, 130, "S.06.02.01.01", ["ei1062"]), (4, 121, 120, "E.01.01.16.01", ["ei3000"])]
    for gid, code, label, module in groups:
        db.execute("insert into mTemplateOrTable values (?, ?, ?, 'TableGroup', 0)", (gid, code, label))
        db.execute("insert into mModuleBusinessTemplate values (?, ?)", (module, gid))
    for tid, bid, gid, code, mets in tables:
        db.execute("insert into mTemplateOrTable values (?, ?, ?, 'BusinessTable', ?)", (bid, code, "Table label", gid))
        db.execute("insert into mTable values (?, ?)", (tid, code))
        for i, m in enumerate(mets):
            db.execute("insert into mTableCell values (?, ?, ?)", (tid * 10 + i, tid, f"MET(s2md_met:{m})|s2c_dim:SU(s2c_MC:x168)"))
    db.execute("insert into mAxis values (900, 1), (901, 0)")
    db.execute("insert into mTableAxis values (900, 3), (901, 3)")
    db.execute("insert into mAxisOrdinate values (900, 1, 'Asset ID code', 0), (901, 2, 'Closed row', 0)")
    db.execute("insert into mOpenAxisValueRestriction values (900, 104)")
    return db


def by_kind(units: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for u in units:
        out.setdefault(u["kind"], []).append(u)
    return out


def test_code_list_units_skip_reference_lists_typed_domains_and_the_metric_domain() -> None:
    lists = by_kind(du.build_units(build()))["code list"]
    domains = [u for u in lists if u["table"] == "mDomain"]

    assert [u["source_id"] for u in domains] == ["LB", "BC", "CS"]
    lb = domains[0]
    assert lb["name"] == "Lines of businesses" and lb["count"] == 4
    assert lb["values"][0] == {"code": "x1", "label": "Medical expense"}


def test_code_list_values_stop_at_forty_and_count_every_member() -> None:
    db = build()
    for i in range(60):
        db.execute("insert into mMember values (?, 1, ?, ?, null)", (500 + i, f"y{i}", f"Extra {i}"))

    lb = by_kind(du.build_units(db))["code list"][0]

    assert lb["count"] == 64 and len(lb["values"]) == 40


def test_hierarchy_units_keep_referenced_hierarchies_of_three_to_eighty_members_in_the_listed_domains() -> None:
    hierarchies = [u for u in by_kind(du.build_units(build()))["code list"] if u["table"] == "mHierarchy"]

    assert [u["source_id"] for u in hierarchies] == ["LB/6", "LB/9"]
    assert hierarchies[0]["name"] == "Line of business [general]" and hierarchies[0]["count"] == 3
    assert [v["code"] for v in hierarchies[0]["values"]] == ["x1", "x2", "x3"]


def test_metric_units_cover_metrics_of_annual_solo_s_templates_only() -> None:
    metrics = by_kind(du.build_units(build()))["metric"]

    assert [u["source_id"] for u in metrics] == ["ei1062", "mi100", "mi101", "mi102"]
    ceded = metrics[1]
    assert ceded["name"] == "Monetary|BC/Premiums written|CC/Ceded"
    assert "Monetary" in ceded["description"] and "S.05.01" in ceded["description"]
    assert ceded["count"] == 1


def test_enumeration_metric_names_the_referenced_domain() -> None:
    issuer = by_kind(du.build_units(build()))["metric"][0]

    assert issuer["name"] == "Issuer country"
    assert "Enumeration/Code" in issuer["description"] and "CS (Consolidation scopes)" in issuer["description"]
    assert "S.06.02" in issuer["description"]


def test_measure_groups_gather_monetary_metrics_per_basic_concept() -> None:
    groups = by_kind(du.build_units(build()))["measure group"]

    assert [u["name"] for u in groups] == ["Claims incurred", "Premiums written"]
    written = groups[1]
    assert written["source_id"] == "BC/x10" and written["count"] == 2
    assert written["values"] == [{"code": "mi100", "label": "Monetary|BC/Premiums written|CC/Ceded"},
                                 {"code": "mi101", "label": "Monetary|BC/Premiums written|CC/Gross"}]


def test_template_units_combine_every_version_of_a_base_template_with_its_open_axes() -> None:
    templates = by_kind(du.build_units(build()))["template"]

    assert [u["source_id"] for u in templates] == ["S.05.01", "S.06.02"]
    premiums, assets = templates
    assert premiums["name"] == "Premiums, claims and expenses" and premiums["count"] == 4
    assert "Monetary|BC/Premiums written|CC/Ceded" in premiums["description"]
    assert "Only in a group template" in premiums["description"]
    assert "Open axes: Asset ID code" in assets["description"] and "Closed row" not in assets["description"]


def test_unit_keys_are_unique() -> None:
    units = du.build_units(build())

    assert len({(u["table"], u["source_id"]) for u in units}) == len(units)


def test_main_writes_units_json(tmp_path: Path) -> None:
    path = tmp_path / "dpm.db"
    build(path).commit()
    out = tmp_path / "eiopa" / "units.json"

    du.main(path, out)

    written = json.loads(out.read_text())
    assert written == du.build_units(build())


def test_units_sql_makes_one_table_per_dpm_table_with_one_row_per_unit() -> None:
    units = [du.unit("mDomain", "LB", "Lines of business", "code list", "Domain LB: Lines of business.", [{"code": "x1", "label": "Motor"}], 1),
             du.unit("mMetric", "mi1", "Monetary|BC/Premiums", "metric", "Metric mi1.", [], 3)]
    sql = du.units_sql(units)
    assert "create table mdomain" in sql and "create table mmetric" in sql
    assert "source_id text primary key" in sql and "comment on table mdomain is" in sql
    assert "insert into mdomain" in sql and "'LB'" in sql and "'Lines of business'" in sql and "'x1 = Motor'" in sql
    assert sql.count("insert into") == 2
