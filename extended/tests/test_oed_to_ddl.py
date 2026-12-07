# ABOUTME: Tests for oed_to_ddl: Oasis Open Exposure Data and Open Results Data become Postgres tables, code tables and lineage.
# ABOUTME: Fixtures copy the real CSV shapes: ';' separated file names, preamble before the ORD field list header, wide ORD type grid.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import oed_to_ddl as oed

LINEAGE_HEADER = ["database", "table", "column", "source_id", "source_name", "entity", "type", "kind", "target", "platform",
                  "extension", "description", "entity_description", "subject_area"]
FIELDS = [
    ["File Name", "Input Field Name", "Type & Description", "Property field status", "Data Type", "Default"],
    ["Acc; Loc", "PortNumber", "Portfolio number", "R", "varchar(20)", "n/a"],
    ["Acc; Loc", "AccNumber", "Account number", "R", "nvarchar(40)", "n/a"],
    ["Acc", "AccCurrency", "Account currency", "CR", "char(3)", "n/a"],
    ["Acc", "AccDedCode1Building", "Deductible code for building", "O", "tinyint", "0"],
    ["Acc", "AccPeril", "Perils covered", "O", "varchar(250)", "n/a"],
    ["Acc", "Order", "A reserved word", "O", "int", "n/a"],
    ["Loc", "OccupancyCode", "Occupancy", "R", "int", "n/a"],
    ["Loc", "ConstructionCode", "Construction", "R", "int", "n/a"],
    ["Loc", "CountryCode", "Country", "R", "char(2)", "n/a"],
    ["Loc", "Anchorage", "Anchorage of the building", "O", "tinyint", "0"],
    ["Loc", "TIV", "Total insured value", "O", "float", "n/a"],
    ["Loc", "YearBuilt", "Year built", "O", "smalldatetime", "n/a"],
    ["Loc", "Rate", "Rate", "O", "decimal", "n/a"],
    ["Loc", "Opened", "Opening date", "O", "date", "n/a"],
    ["Acc; Loc; ReinsInfo", "ReinsNumber", "Reinsurance number", "R", "int", "n/a"],
    ["ReinsInfo", "ReinsPeril", "Reinsurance perils", "O", "smallint", "n/a"],
    ["ReinsScope", "ReinsTag", "Reinsurance tag", "O", "varchar(40)", "n/a"],
    ["ReinsInfo; ReinsScope", "CededPercent", "Ceded share", "n/a", "float", "n/a"],
    ["Acc", "PayOutType", "Payout basis", "O", "tinyint", "0"],
    ["Acc", "StepTriggerType", "Step trigger", "O", "tinyint", "0"],
    ["Acc", "AccLimitType1Building", "Limit type", "O", "tinyint", "0"],
]
OCCUPANCY = [["Category", "OED Code", "CEDE code", "Name", "Description"],
             ["Occupancy", "1000", "300", "Unknown", "Unknown occupancy"], ["Occupancy", "1050", "301", "Residential", ""]]
CONSTRUCTION = [["Category", "OED Code", "CEDE code", "Name", "Description"], ["Construction", "5000", "100", "Unknown", "Not known"]]
PERIL = [["DB table PerilCode", "Peril Description", "Input format abbreviation", "Grouped PerilCode"],
         ["1", "Earthquake - Shake only", "QEQ", "No"], ["2", "Fire Following", "QFF", "No"]]
COVERAGE = [["CoverageID", "CoverageCode", "Description", "Type", "1st/3rd party", "SubCoverages"],
            ["1", "1Building", "Structure", "Property", "n/a", ""], ["7", "NPBI", "Business Interruption (non-property)", "Cyber", "1st", ""]]
FINANCIAL = [["Financial Term", "Code", "Definition", "Notes"], ["DedCode", "0", "Regular Deductible", ""],
             ["DedCode", "1", "Annual Aggregate Deductible", ""], ["DedType", "0", "Amount", ""],
             ["Limit/Ded Coverage", "1", "Building", ""], ["LimitType", "1", "% of loss", "Values <= 1 only"],
             ["PayOutType", "0", "Amount", "0 = unlimited"]]
COUNTRY = [["Category", "Code", "Name", "Inland", "Non-ISO3166 code", "Offshore"],
           ["CountryCode", "CA", "Canada", "Yes", "", ""], ["CountryCode", "A1", "Alaska Offshore", "No", "", "Arctic, Bering"]]
CURRENCY = [["Category", "Code", "Name", "Country", "Notes"], ["Currency", "CAD", "Canada Dollar", "Canada", ""]]
OTHER = [["Category", "Code", "CodeDescription", "Notes"], ["Anchorage", "0", "Unknown", "N/A"], ["Anchorage", "1", "Anchored", "N/A"],
         ["BIFloodVuln", "1", "Low", "Rating of the building"], ["StepTriggerType", "0", "Amount", "N/A"]]
ORD_TYPES = [
    ["MPLT", "", "", "EPT", "", ""],
    ["Field", "Data Type", "", "Field", "Data Type", ""],
    ["Period", "32-bit integer", "", "SummaryId", "32-bit integer", ""],
    ["MeanLoss", "float", "", "EPType", "32-bit integer", ""],
    ["", "", "", "Loss", "float", ""],
]
ORD_FIELDS = [
    ["﻿ORD - List of Fields", "", "", "", "", "", "", ""],
    ["", "", "", "", "", "", "", ""],
    ["Blue italic text", "Not a field as such", "", "", "", "", "", ""],
    ["Category", "Table/File", "File Format", "Proposed Field Name", "Current Field Name", "Field Name Description", "Comment", "Additional"],
    ["Results", "ALT,MELT,MPLT", "csv", "MeanLoss", "mean", "Mean loss", "", ""],
    ["Results", "MPLT,QPLT", "csv", "Period", "period_no", "Period No", "", ""],
    ["Results", "ALT,EPT", "csv", "SummaryId", "summary_id", "Summary ID", "", ""],
    ["Results", "EPT,PSEPT", "csv", "Loss", "loss", "Loss", "", ""],
    ["Results", "EPT, PSEPT", "csv", "EPType", "", "Describes type of EP curve: 1 = OEP", "", ""],
    ["Results", "ALT,MELT", "csv", "SampleType", "type", "ALT sample type", "", ""],
    ["Results", "MPLT", "csv", "SampleType", "", "MPLT sample type", "", ""],
]
ORD_TABLES = [
    ["﻿ORD - Tables", "", "", "", "", "", ""],
    ["", "", "", "", "", "", ""],
    ["Category", "Table", "Acroymn", "Description", "Currently in Oasis", "Previous Oasis Name", "Additional"],
    ["Results", "Moment Period Loss Table", "MPLT", "Summary stats for each period ", "Yes", "PLT", ""],
    ["Results", "Exceedance Probability Table", "EPT", "Exceedance probabilities", "Yes", "OEP", ""],
    ["Results", "Error Log", "ELOG", "Error codes", "Yes", "", ""],
]
ORD_PERSPECTIVES = [["﻿ORD - Perspective Options", "", ""], ["", "", ""], ["Perspective", "ResultsPerspective", ""],
                    ["0", "Ground-up", "currently in Oasis"], ["1", "Gross", ""]]


def write_csv(path: Path, rows: list[list[str]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows(rows)


def write_sources(tmp_path: Path) -> tuple[Path, Path]:
    oed_dir, ord_dir = tmp_path / "oed", tmp_path / "ord"
    oed_dir.mkdir()
    ord_dir.mkdir()
    for name, rows in (("OEDInputFields", FIELDS), ("OccupancyValues", OCCUPANCY), ("ConstructionValues", CONSTRUCTION),
                       ("PerilValues", PERIL), ("CoverageValues", COVERAGE), ("FinancialCodeValues", FINANCIAL),
                       ("CountryValues", COUNTRY), ("CurrencyValues", CURRENCY), ("OtherValues", OTHER)):
        write_csv(oed_dir / f"{name}.csv", rows)
    for name, rows in (("ORD_Data_Types", ORD_TYPES), ("ORD_List_of_Fields", ORD_FIELDS), ("ORD_Tables", ORD_TABLES),
                       ("ORD_Perspectives", ORD_PERSPECTIVES)):
        write_csv(ord_dir / f"{name}.csv", rows)
    return oed_dir, ord_dir


def test_file_name_cell_splits_on_semicolon_into_one_table_per_file(tmp_path: Path) -> None:
    oed_dir, _ = write_sources(tmp_path)
    tables = oed.load_oed_fields(oed_dir)

    assert list(tables) == ["Acc", "Loc", "ReinsInfo", "ReinsScope"]
    assert [f.name for f in tables["Acc"]][:2] == ["PortNumber", "AccNumber"]
    assert "PortNumber" in [f.name for f in tables["Loc"]]
    assert [f.name for f in tables["ReinsScope"]] == ["ReinsTag", "CededPercent"]
    assert [f.name for f in tables["ReinsInfo"]] == ["ReinsNumber", "ReinsPeril", "CededPercent"]


def test_source_types_map_to_postgres_types() -> None:
    expected = {"tinyint": "smallint", "smallint": "smallint", "int": "integer", "float": "double precision",
                "decimal": "numeric", "date": "date", "smalldatetime": "timestamp", "varchar(20)": "varchar(20)",
                "nvarchar(40)": "varchar(40)", "char(3)": "char(3)"}
    assert {t: oed.pg_type(t) for t in expected} == expected
    assert oed.pg_type("32-bit integer") == "integer"


def test_code_tables_cover_each_list_with_names_and_skip_empty_description_column(tmp_path: Path) -> None:
    oed_dir, ord_dir = write_sources(tmp_path)
    lists = oed.load_code_tables(oed_dir, ord_dir)

    assert sorted(lists) == [
        "oed_codes_anchorage", "oed_codes_bi_flood_vuln", "oed_codes_construction", "oed_codes_country", "oed_codes_coverage",
        "oed_codes_currency", "oed_codes_financial_ded_code", "oed_codes_financial_ded_type",
        "oed_codes_financial_limit_ded_coverage", "oed_codes_financial_limit_type", "oed_codes_financial_pay_out_type",
        "oed_codes_occupancy", "oed_codes_peril", "oed_codes_step_trigger_type",
        "ord_codes_ep_calc", "ord_codes_ep_type", "ord_codes_perspective", "ord_codes_sample_type"]
    occ = lists["oed_codes_occupancy"]
    assert [(c.code, c.name, c.description) for c in occ.codes] == [
        ("1000", "Unknown", "Unknown occupancy"), ("1050", "Residential", "")]
    assert [c.code for c in lists["oed_codes_financial_ded_code"].codes] == ["0", "1"]
    assert lists["oed_codes_peril"].codes[0].name == "Earthquake - Shake only"
    assert lists["oed_codes_peril"].codes[0].description == "Input format abbreviation QEQ"
    assert lists["oed_codes_coverage"].codes[0].code == "1Building"
    assert [c.name for c in lists["ord_codes_ep_type"].codes] == ["OEP", "OEP TVaR", "AEP", "AEP TVaR"]
    assert [c.name for c in lists["ord_codes_ep_calc"].codes] == ["MeanDR", "Full", "PerSampleMean", "MeanSample"]
    assert [(c.code, c.name) for c in lists["ord_codes_perspective"].codes] == [("0", "Ground-up"), ("1", "Gross")]
    assert [c.code for c in lists["ord_codes_sample_type"].codes] == ["1", "2"]


def test_fields_link_to_code_tables_by_name_rule() -> None:
    tables = {"oed_codes_anchorage", "oed_codes_occupancy", "oed_codes_construction", "oed_codes_peril", "oed_codes_country",
              "oed_codes_currency", "oed_codes_financial_ded_code", "oed_codes_financial_limit_type",
              "oed_codes_financial_pay_out_type", "oed_codes_step_trigger_type", "oed_codes_financial_trigger_type"}
    link = lambda name: oed.code_table_for(name, tables)  # noqa: E731
    assert link("Anchorage") == "oed_codes_anchorage"
    assert link("OccupancyCode") == "oed_codes_occupancy"
    assert link("ConstructionCode") == "oed_codes_construction"
    assert link("AccPeril") == "oed_codes_peril" and link("PolPerilsCovered") == "oed_codes_peril"
    assert link("AccDedCode1Building") == "oed_codes_financial_ded_code"
    assert link("PolLimitType2Other") == "oed_codes_financial_limit_type"
    assert link("PayOutType") == "oed_codes_financial_pay_out_type"
    assert link("StepTriggerType") == "oed_codes_step_trigger_type"
    assert link("CountryCode") == "oed_codes_country"
    assert link("AccCurrency") == "oed_codes_currency"
    assert link("TIV") == "" and link("AccNumber") == ""


def test_ord_data_types_grid_gives_one_table_per_header_with_joined_descriptions(tmp_path: Path) -> None:
    _, ord_dir = write_sources(tmp_path)
    tables = oed.load_ord_fields(ord_dir)

    assert list(tables) == ["MPLT", "EPT"]
    assert [(f.name, f.source_type, f.description) for f in tables["MPLT"]] == [
        ("Period", "32-bit integer", "Period No"), ("MeanLoss", "float", "Mean loss")]
    # a field listed for several tables takes the row that names the table, even with a space after the comma
    assert [(f.name, f.description) for f in tables["EPT"]] == [
        ("SummaryId", "Summary ID"), ("EPType", "Describes type of EP curve: 1 = OEP"), ("Loss", "Loss")]


def test_ord_field_description_prefers_the_row_naming_the_table(tmp_path: Path) -> None:
    _, ord_dir = write_sources(tmp_path)
    rows = oed.read_csv(ord_dir / "ORD_Data_Types.csv")
    rows[3][0] = "SampleType"
    write_csv(ord_dir / "ORD_Data_Types.csv", rows)

    mplt = oed.load_ord_fields(ord_dir)["MPLT"]
    assert [f.description for f in mplt if f.name == "SampleType"] == ["MPLT sample type"]


def test_sql_has_tables_comments_quoted_identifiers_and_code_inserts(tmp_path: Path) -> None:
    oed_dir, ord_dir = write_sources(tmp_path)
    sql = oed.postgres_sql(oed_dir, ord_dir)

    assert "create table oed_acc (" in sql
    assert '  "order" integer' in sql
    assert "  accdedcode1building smallint" in sql
    assert "  ceded_percent" not in sql and "  cededpercent double precision" in sql
    assert "comment on table oed_acc is 'Account and policy financial terms" in sql
    assert "comment on column oed_acc.accnumber is 'Account number, required: R (Property)';" in sql
    assert "create table ord_mplt (" in sql and "  period integer" in sql
    assert "comment on column ord_mplt.meanloss is 'Mean loss';" in sql
    assert "create table oed_codes_occupancy (\n  code text primary key,\n  name text,\n  description text\n);" in sql
    assert "create table oed_codes_financial_ded_type (\n  code text primary key,\n  name text\n);" in sql
    assert "('1000', 'Unknown', 'Unknown occupancy')" in sql


def test_lineage_rows_follow_the_shared_column_conventions(tmp_path: Path) -> None:
    oed_dir, ord_dir = write_sources(tmp_path)
    rows = {(r["table"], r["column"]): r for r in oed.lineage(oed_dir, ord_dir)}

    port = rows[("oed_acc", "portnumber")]
    assert port == {
        "database": "oasis", "table": "oed_acc", "column": "portnumber", "source_id": "Acc.PortNumber",
        "source_name": "PortNumber", "entity": "Acc", "type": "varchar(20)", "kind": "key", "target": "", "platform": "",
        "extension": "", "description": "Portfolio number, required: R (Property)",
        "entity_description": oed.OED_FILES["Acc"][0], "subject_area": "OED exposure"}
    assert rows[("oed_loc", "portnumber")]["source_id"] == "Loc.PortNumber"
    assert rows[("oed_acc", "accdedcode1building")]["kind"] == "type key"
    assert rows[("oed_acc", "accdedcode1building")]["target"] == "oed_codes_financial_ded_code"
    assert rows[("oed_acc", "acccurrency")]["description"] == "Account currency, required: CR (Property)"
    assert rows[("oed_loc", "tiv")]["kind"] == "attribute" and rows[("oed_loc", "tiv")]["type"] == "double precision"
    assert rows[("oed_reinsinfo", "reinsnumber")]["kind"] == "key"
    assert rows[("oed_reinsscope", "reinstag")]["subject_area"] == "OED reinsurance"
    ept = rows[("ord_ept", "eptype")]
    assert (ept["source_id"], ept["kind"], ept["target"], ept["subject_area"]) == (
        "EPT.EPType", "type key", "ord_codes_ep_type", "ORD results")
    assert ept["entity_description"] == "Exceedance Probability Table: Exceedance probabilities"
    assert rows[("ord_mplt", "meanloss")]["description"] == "Mean loss"
    assert list(port) == LINEAGE_HEADER


def test_typelists_json_has_one_entry_per_code_table_with_users(tmp_path: Path) -> None:
    oed_dir, ord_dir = write_sources(tmp_path)
    entries = {e["table"]: e for e in oed.typelists(oed_dir, ord_dir)}

    occ = entries["oed_codes_occupancy"]
    assert occ["name"] == "Occupancy" and occ["used_by"] == ["oed_loc.occupancycode"]
    assert occ["codes"][0] == {"code": "1000", "name": "Unknown", "description": "Unknown occupancy", "priority": None,
                               "retired": False}
    assert entries["ord_codes_ep_type"]["used_by"] == ["ord_ept.eptype"]
    assert entries["oed_codes_financial_ded_code"]["name"] == "DedCode"
    assert len(entries) == 18


def test_main_writes_sql_columns_and_typelists(tmp_path: Path) -> None:
    oed_dir, ord_dir = write_sources(tmp_path)
    out = tmp_path / "out" / "oasis"
    oed.main(oed_dir, ord_dir, out)

    assert "create table oed_loc (" in (out / "oasis.sql").read_text()
    with open(out / "columns.csv", encoding="utf-8") as fh:
        assert next(csv.reader(fh)) == LINEAGE_HEADER
    assert len(json.loads((out / "typelists.json").read_text())) == 18


def test_nvarchar_keeps_its_length() -> None:
    import oed_to_ddl as od
    assert od.pg_type("nvarchar(40)") == "varchar(40)" and od.pg_type("NVARCHAR(10)") == "varchar(10)"
