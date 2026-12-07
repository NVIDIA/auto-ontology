# ABOUTME: Tests for explore_to_ddl: Guidewire Explore model data dictionaries become Postgres tables and lineage.
# ABOUTME: Fixtures copy the real dictionary shapes: banner header cell, swapped table/column, Formula and Parameter rows.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import explore_to_ddl as ex

HEADER = ["Explore for Billing Data Dictionary\nModel: GW - Billing AR Aging\n\nPublished on 2025", "Model column name",
          "Description", "Column type", "Data type", "Source table name", "Source column name", "Formula"]
BILLING = [
    HEADER,
    ["", "Account Name", "Name of the billing account.", "Attribute", "Text", "accountname", "efr_dim_bill_account", ""],
    ["", "Aging Days", "Days past due.", "Attribute", "Number", "Formula", "Formula", "if (...)"],
    ["", "Ending Balance", "Balance at the end of the period.", "Measure", "Number", "efr_fact_bill_receivablebalance",
     "cf_endingbalance", ""],
    ["", "Snapshot Date", "Picks the snapshot.", "Parameter", "Date", "parameter", "snapshotdate", ""],
]
CLAIMS = [
    ["Explore for Claims Data Dictionary \nModel: GW - EfC Claim Inventory\n\nPublished", "Model column name",
     "Description", "Column type", "Data type", "Source table name", "Source column name", "Formula"],
    ["", "Account Name", "Account the claim's policy belongs to.", "Attribute", "Text", "efr_dim_bill_account",
     "accountname", ""],
    ["", "Prior Policy Number", "Policy number of the prior term.", "ATTRIBUTE", "VARCHAR",
     "efr_dim_policyinfo (alias: efr_dim_policyinfo_prior)", "policynumber", ""],
    ["", "Claim Closed", "Whether the claim is closed.", "Attribute", "Boolean", "GW_EfC_Claim_Table", "Is_Closed", ""],
    ["", "Report Time", "When the claim was reported.", "ATTRIBUTE", "DATE_TIME", "GW_EfC_Claim_Table", "reported_at", ""],
]


def write(tmp_path: Path) -> list[Path]:
    paths = []
    for name, rows in (("B-gw-explore-ExploreForBilling-ModelDataDictionary-ARAging.csv", BILLING),
                       ("B-gw-explore-ExploreForClaims-ModelDataDictionary-Claims.csv", CLAIMS)):
        p = tmp_path / name
        with open(p, "w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerows(rows)
        paths.append(p)
    return paths


def test_dictionaries_group_into_tables_with_swaps_fixed_and_formulas_dropped(tmp_path: Path) -> None:
    tables = ex.load(write(tmp_path))

    assert sorted(tables) == ["efr_dim_bill_account", "efr_dim_policyinfo", "efr_fact_bill_receivablebalance",
                              "gw_efc_claim_table"]
    account = tables["efr_dim_bill_account"]
    assert [c.name for c in account.columns] == ["accountname"]
    assert account.columns[0].description == "Name of the billing account."
    assert account.models == ["Explore for Billing: Billing AR Aging", "Explore for Claims: EfC Claim Inventory"]
    assert account.product == "Explore for Billing"


def test_columns_carry_label_type_and_measure_kind(tmp_path: Path) -> None:
    tables = ex.load(write(tmp_path))
    claim = {c.name: c for c in tables["gw_efc_claim_table"].columns}
    balance = tables["efr_fact_bill_receivablebalance"].columns[0]

    assert (claim["is_closed"].label, claim["is_closed"].pg_type) == ("Claim Closed", "boolean")
    assert claim["reported_at"].pg_type == "timestamp"
    assert (balance.pg_type, balance.measure) == ("numeric", True)
    assert not claim["is_closed"].measure


def test_sql_and_lineage(tmp_path: Path) -> None:
    tables = ex.load(write(tmp_path))

    sql = ex.postgres_sql(tables)
    rows = {(r["table"], r["column"]): r for r in ex.lineage(tables, "guidewire_ex")}

    assert "create table efr_fact_bill_receivablebalance (\n  cf_endingbalance numeric\n);" in sql
    assert "comment on column efr_fact_bill_receivablebalance.cf_endingbalance is 'Measure \"Ending Balance\": Balance at the end of the period.';" in sql
    assert "comment on table gw_efc_claim_table is 'Explore source table used by: Explore for Claims: EfC Claim Inventory.';" in sql
    r = rows[("efr_dim_policyinfo", "policynumber")]
    assert r["kind"] == "attribute" and r["source_name"] == "Prior Policy Number" and r["subject_area"] == "Explore for Claims"
    assert r["source_id"] == "efr_dim_policyinfo.policynumber"
