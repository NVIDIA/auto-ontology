# ABOUTME: Tests for sfcr_cells: the public-disclosure (aps) cell dictionary, per-DPS value units and the release diff.
# ABOUTME: Runs against a tiny in-memory SQLite database in the EIOPA DPM layout.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sfcr_cells as sc

SCHEMA = """
create table mLanguage (LanguageID integer, IsoCode text);
create table mConceptTranslation (ConceptID integer, LanguageID integer, Text text, Role text);
create table mDomain (DomainID integer, DomainCode text, DomainLabel text, IsTypedDomain boolean, ConceptID integer);
create table mMember (MemberID integer, DomainID integer, MemberCode text, MemberLabel text, ConceptID integer);
create table mMetric (CorrespondingMemberID integer, DataType text, ReferencedDomainID integer, ReferencedHierarchyID integer);
create table mDimension (DimensionID integer, DimensionLabel text, DimensionCode text, DomainID integer);
create table mModule (ModuleID integer, ModuleCode text);
create table mModuleBusinessTemplate (ModuleID integer, BusinessTemplateID integer);
create table mTemplateOrTable (TemplateOrTableID integer, TemplateOrTableCode text, TemplateOrTableLabel text,
                               TemplateOrTableType text, ParentTemplateOrTableID integer);
create table mTable (TableID integer, TableCode text, TableLabel text);
create table mTableCell (CellID integer, TableID integer, IsShaded boolean, BusinessCode text, DPS text);
create table mAxis (AxisID integer, AxisOrientation text);
create table mAxisOrdinate (AxisID integer, OrdinateID integer, OrdinateLabel text, OrdinateCode text,
                            ParentOrdinateID integer, IsAbstractHeader boolean);
create table mCellPosition (CellID integer, OrdinateID integer);
"""

BALANCE_SHEET = "S.02.01.02.01"
OWN_FUNDS = "S.23.01.01.01"


def build(path: str | Path = ":memory:", own_funds_dps: str = "MET(s2md_met:mi472)|s2c_dim:VG(s2c_AM:x80)") -> sqlite3.Connection:
    db = sqlite3.connect(path)
    db.executescript(SCHEMA)
    db.execute("insert into mLanguage values (1, 'en')")
    db.execute("insert into mDomain values (1, 'MET', 'Metrics', 0, null), (2, 'AM', 'Amount type', 0, null),"
               " (3, 'EL', 'Tiers', 0, null)")
    db.execute("insert into mMember values (40, 1, 'mi472', 'Metric: Monetary|BC/Own funds|VM/Solvency II', null),"
               " (41, 1, 'mi100', 'Metric: Monetary|BC/Best estimate', null), (42, 1, 'pi1', 'Metric: Ratio|BC/Coverage', null),"
               " (50, 2, 'x80', 'Solvency II', null), (51, 3, 'x8', 'Tier 1 unrestricted', null)")
    db.execute("insert into mMetric values (40, 'Monetary', null, null), (41, 'Monetary', null, null),"
               " (42, 'Percentage', null, null)")
    db.execute("insert into mDimension values (264, 'Valuation general', 'VG', 2), (245, 'Tiers', 'TX', 3)")
    db.execute("insert into mModule values (1, 'aps'), (2, 'ars')")
    groups = [(100, "S.02.01.02", "Balance sheet", 1), (110, "S.23.01.01", "Own funds", 1), (120, "S.06.02.01", "Assets", 2)]
    tables = [(1, 101, 100, BALANCE_SHEET), (2, 111, 110, OWN_FUNDS), (3, 121, 120, "S.06.02.01.01")]
    for gid, code, label, module in groups:
        db.execute("insert into mTemplateOrTable values (?, ?, ?, 'TableGroup', 0)", (gid, code, label))
        db.execute("insert into mModuleBusinessTemplate values (?, ?)", (module, gid))
    for tid, bid, gid, code in tables:
        db.execute("insert into mTemplateOrTable values (?, ?, 'Table label', 'BusinessTable', ?)", (bid, code, gid))
        db.execute("insert into mTable values (?, ?, ?)", (tid, code, f"{code} label"))
    db.execute("insert into mAxis values (1, 'Y'), (2, 'X'), (3, 'Y'), (4, 'X')")
    ordinates = [(1, 10, "Technical provisions - non-life", "R0510", None), (1, 11, "Best Estimate", "R0540", 10),
                 (2, 12, "Solvency II value", "C0010", None),
                 (3, 20, "Ordinary share capital", "R0010", None), (3, 21, "Ratio of eligible own funds to SCR", "R0620", None),
                 (4, 22, "Total", "C0010", None), (4, 23, "Tier 1 - unrestricted", "C0020", None),
                 (4, 24, "Tier 1 - restricted", "C0030", None)]
    for axis, oid, label, code, parent in ordinates:
        db.execute("insert into mAxisOrdinate values (?, ?, ?, ?, ?, 0)", (axis, oid, label, code, parent))
    cells = [(1, 1, 0, "{S.02.01.02.01,R0510,C0010}", "MET(s2md_met:mi100)", (10, 12)),
             (2, 1, 0, "{S.02.01.02.01,R0540,C0010}", "MET(s2md_met:mi100)|s2c_dim:VG(s2c_AM:x80)", (11, 12)),
             (3, 2, 0, "{S.23.01.01.01,R0010,C0010,Z0001}", own_funds_dps, (20, 22)),
             (4, 2, 0, "{S.23.01.01.01,R0010,C0020,Z0001}", "MET(s2md_met:mi472)|s2c_dim:TX(s2c_EL:x8)|s2c_dim:VG(s2c_AM:x80)", (20, 23)),
             (5, 2, 1, "{S.23.01.01.01,R0010,C0030,Z0001}", None, (20, 24)),
             (6, 2, 0, "{S.23.01.01.01,R0620,C0010,Z0001}", "MET(s2md_met:pi1)", (21, 22)),
             (7, 3, 0, "{S.06.02.01.01,C0010}", "MET(s2md_met:mi100)", ())]
    for cid, tid, shaded, code, dps, positions in cells:
        db.execute("insert into mTableCell values (?, ?, ?, ?, ?)", (cid, tid, shaded, code, dps))
        for oid in positions:
            db.execute("insert into mCellPosition values (?, ?)", (cid, oid))
    return db


def test_dictionary_holds_the_data_cells_of_the_public_module_only() -> None:
    cells = sc.cell_dictionary(build())

    assert [c["code"] for c in cells] == ["S.02.01.02/R0510/C0010", "S.02.01.02/R0540/C0010", "S.23.01.01/R0010/C0010",
                                          "S.23.01.01/R0010/C0020", "S.23.01.01/R0620/C0010"]


def test_cell_carries_labels_with_the_parent_row_metric_and_dimensions() -> None:
    cell = {c["code"]: c for c in sc.cell_dictionary(build())}["S.02.01.02/R0540/C0010"]

    assert cell["template"] == "S.02.01.02" and cell["table"] == BALANCE_SHEET
    assert cell["row"] == "R0540" and cell["col"] == "C0010"
    assert cell["row_label"] == "Technical provisions - non-life / Best Estimate"
    assert cell["col_label"] == "Solvency II value"
    assert cell["template_label"] == "Balance sheet"
    assert cell["metric"] == "mi100" and cell["metric_label"] == "Monetary|BC/Best estimate"
    assert cell["data_type"] == "Monetary"
    assert cell["dimensions"] == [{"dimension": "VG", "dimension_label": "Valuation general", "member": "AM:x80",
                                   "member_label": "Solvency II"}]


def test_percentage_cells_keep_their_data_type() -> None:
    cell = {c["code"]: c for c in sc.cell_dictionary(build())}["S.23.01.01/R0620/C0010"]

    assert cell["data_type"] == "Percentage" and cell["dimensions"] == []


def test_units_are_one_per_distinct_dps_with_every_cell_that_carries_it() -> None:
    cells = sc.cell_dictionary(build(own_funds_dps="MET(s2md_met:mi100)|s2c_dim:VG(s2c_AM:x80)"))

    units = sc.cell_units(cells, {})

    shared = [u for u in units if u["cells"] == ["S.02.01.02/R0540/C0010", "S.23.01.01/R0010/C0010"]]
    assert len(units) == 4 and len(shared) == 1
    assert shared[0]["table"] == "aps_cell" and shared[0]["kind"] == "reported cell"
    assert shared[0]["source_id"] == "S.02.01.02/R0540/C0010"
    assert "row R0540 Technical provisions - non-life / Best Estimate" in shared[0]["description"]
    assert "S.23.01.01 Own funds" in shared[0]["description"]
    assert shared[0]["name"] == "Monetary|BC/Best estimate (Valuation general = Solvency II)"


def test_units_cite_the_metric_level_mapping_and_hint_its_target() -> None:
    cells = sc.cell_dictionary(build())
    metric_links = {"mi472": {"object_label": "OwnFunds.totalOwnFunds", "predicate_id": "skos:broadMatch",
                              "status": "judge-confirmed"}}

    units = {u["source_id"]: u for u in sc.cell_units(cells, metric_links)}

    tier = units["S.23.01.01/R0010/C0020"]
    assert tier["hints"] == ["OwnFunds.totalOwnFunds"]
    assert "metric-level EIOPA run mapped metric mi472 to OwnFunds.totalOwnFunds (skos:broadMatch, judge-confirmed)" in tier["description"]
    assert units["S.02.01.02/R0510/C0010"]["hints"] == []


def test_metric_links_skip_flagged_and_unmapped_rows() -> None:
    rows = [{"table": "mMetric", "subject_id": "mi1", "object_label": "A.b", "predicate_id": "skos:relatedMatch", "status": "flagged"},
            {"table": "mMetric", "subject_id": "mi2", "object_label": "", "predicate_id": "NONE", "status": "gap"},
            {"table": "mMetric", "subject_id": "mi3", "object_label": "C.d", "predicate_id": "skos:exactMatch", "status": "machine-agreed"},
            {"table": "mDomain", "subject_id": "LB", "object_label": "E.f", "predicate_id": "skos:exactMatch", "status": "machine-agreed"}]

    assert list(sc.metric_links(rows)) == ["mi3"]


def test_release_diff_reports_added_removed_and_changed_cells_per_table() -> None:
    old = sc.cell_dictionary(build())
    db = build(own_funds_dps="MET(s2md_met:mi472)|s2c_dim:VG(s2c_AM:x81)")
    db.execute("delete from mTableCell where CellID = 6")
    db.execute("insert into mTableCell values (8, 1, 0, '{S.02.01.02.01,R0550,C0010}', 'MET(s2md_met:mi100)')")
    db.execute("insert into mAxisOrdinate values (1, 13, 'Risk margin', 'R0550', 10, 0)")
    db.execute("insert into mCellPosition values (8, 13), (8, 12)")
    new = sc.cell_dictionary(db)

    diff = sc.release_diff(old, new)

    assert diff["S.02.01.02"] == {"added": ["S.02.01.02/R0550/C0010"], "removed": [], "dps_changed": []}
    assert diff["S.23.01.01"] == {"added": [], "removed": ["S.23.01.01/R0620/C0010"],
                                  "dps_changed": ["S.23.01.01/R0010/C0010"]}


def test_main_writes_dictionary_and_units(tmp_path: Path) -> None:
    path = tmp_path / "dpm.db"
    build(path).commit()
    mapping = tmp_path / "mapping.tsv"
    mapping.write_text("table\tsubject_id\tobject_label\tpredicate_id\tstatus\nmMetric\tmi100\tTechnicalProvision.bestEstimateLiability\tskos:broadMatch\tjudge-confirmed\n")

    sc.main(["dictionary", str(path), str(tmp_path / "cells.json")])
    sc.main(["units", str(tmp_path / "cells.json"), str(mapping), str(tmp_path / "units.json")])

    cells = json.loads((tmp_path / "cells.json").read_text())
    units = json.loads((tmp_path / "units.json").read_text())
    assert len(cells) == 5 and len(units) == 5
    assert units[0]["hints"] == ["TechnicalProvision.bestEstimateLiability"]


def test_cell_code_follows_the_business_code_when_a_key_ordinate_is_also_placed() -> None:
    db = build()
    db.execute("insert into mAxisOrdinate values (2, 14, 'Country', 'R0010', null, 0)")
    db.execute("insert into mCellPosition values (1, 14)")

    cell = sc.cell_dictionary(db)[0]

    assert cell["code"] == "S.02.01.02/R0510/C0010" and cell["col_label"] == "Solvency II value"


def test_a_dictionary_of_two_modules_holds_each_cell_once_with_the_modules_that_carry_it() -> None:
    db = build()
    db.execute("insert into mModuleBusinessTemplate values (2, 100)")  # the balance sheet is in both modules
    cells = sc.cell_dictionary(db, modules=("aps", "ars"))
    codes = [c["code"] for c in cells]
    assert len(codes) == len(set(codes))
    by_code = {c["code"]: c for c in cells}
    assert by_code["S.02.01.02/R0540/C0010"]["modules"] == ["aps", "ars"]
    assert by_code["S.23.01.01/R0010/C0010"]["modules"] == ["aps"]
    assert by_code["S.06.02.01/R0000/C0010" if "S.06.02.01/R0000/C0010" in by_code else next(c for c in codes if c.startswith("S.06.02.01"))]["modules"] == ["ars"]
    assert [c["code"] for c in sc.cell_dictionary(build())] == [c for c in codes if not c.startswith("S.06.02.01")]
