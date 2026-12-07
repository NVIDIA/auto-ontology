# ABOUTME: Tests for conventions: the two predicate rules Serge decided on 24 Nov 2026 (Socotra locators, timestamp-vs-date),
# ABOUTME: applied to reconciled rows after the second judge.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import conventions as cv


def row(key: str, target: str, pred: str, kind: str = "attribute", typ: str = "text", status: str = "judge-confirmed") -> dict[str, str]:
    return {"subject_label": key, "object_label": target, "predicate_id": pred, "kind": kind, "type": typ, "status": status,
            "checklist_ok": "", "justification": "j", "convention": ""}


def test_locator_rule_exact_on_id_or_fk_related_on_number() -> None:
    rows = [row("sct_invoice.invoice_locator", "Invoice.invoiceId", "skos:relatedMatch"),
            row("sct_invoice.policy_locator", "Invoice.policyId", "skos:relatedMatch"),
            row("sct_quote.policy_locator", "Policy.policyNumber", "skos:exactMatch"),
            row("sct_claim.locator", "ClaimFile.claimFileId", "skos:relatedMatch"),
            row("sct_x.name", "Policy.policyId", "skos:relatedMatch")]
    n = cv.apply_locator_rule(rows)
    assert n == 4
    assert [r["predicate_id"] for r in rows] == ["skos:exactMatch", "skos:exactMatch", "skos:relatedMatch", "skos:exactMatch", "skos:relatedMatch"]
    assert rows[0]["checklist_ok"] == "yes" and rows[0]["convention"] == "locator-id" and rows[2]["convention"] == "locator-number"
    assert rows[4]["convention"] == ""


def test_timestamp_rule_makes_related() -> None:
    rows = [row("sct_policy.policy_start_timestamp", "Policy.effectiveDate", "skos:broadMatch", typ="timestamptz"),
            row("pc_policy.editeffectivedate", "Policy.effectiveDate", "skos:exactMatch", typ="datetime"),
            row("sct_policy.updated_timestamp", "Policy.updatedAt", "skos:exactMatch", typ="timestamptz"),
            row("x.due_dt", "Invoice.dueDate", "skos:exactMatch", typ="date")]
    n = cv.apply_timestamp_rule(rows)
    assert n == 2
    assert [r["predicate_id"] for r in rows] == ["skos:relatedMatch", "skos:relatedMatch", "skos:exactMatch", "skos:exactMatch"]
    assert rows[1]["checklist_ok"] == "no" and rows[1]["convention"] == "timestamp-date"


def test_rules_skip_gap_and_flagged_rows() -> None:
    rows = [row("sct_invoice.invoice_locator", "", "NONE", status="gap"), row("sct_a.locator", "Invoice.invoiceId", "NONE", status="flagged")]
    assert cv.apply_locator_rule(rows) == 0 and cv.apply_timestamp_rule(rows) == 0


def test_generic_table_rule_caps_at_narrow_match() -> None:
    rows = [row("cc_contact.name", "Customer.customerName", "skos:exactMatch"),
            row("brc_location.city", "RiskLocation.city", "skos:broadMatch"),
            row("pc_address.addressline1", "RiskLocation.addressLine1", "skos:relatedMatch"),
            row("opin_insurance_person_policy_info.name", "Customer.customerName", "skos:exactMatch"),
            row("cdm_policy_transaction.amount", "PolicyTransaction.amount", "skos:exactMatch"),
            row("document.title", "PolicyDocument.documentTitle", "skos:exactMatch")]
    n = cv.apply_generic_table_rule(rows)
    assert n == 3
    assert [r["predicate_id"] for r in rows] == ["skos:narrowMatch", "skos:narrowMatch", "skos:relatedMatch", "skos:exactMatch",
                                                 "skos:exactMatch", "skos:narrowMatch"]
    assert rows[0]["convention"] == "generic-table" and rows[3]["convention"] == ""
    assert cv.generic_table("brc_contact_integration_address") and cv.generic_table("gwin_person_info")
    assert not cv.generic_table("sct_create_policy_document") and not cv.generic_table("gwin_claimant_transaction")


def orow(table: str, field: str, target: str, pred: str, status: str, checklist: str = "yes") -> dict[str, str]:
    r = row(f"{table}.{field}", target, pred, status=status)
    r["table"], r["checklist_ok"], r["confidence"], r["tier"] = table, checklist, "0.70", "T2"
    return r


def test_opin_group_rule_gives_one_verdict_per_field() -> None:
    shapes = [f"opin_{line}_company" for line in ("auto", "rural", "life", "housing", "transport", "business")]
    rows = [orow(shapes[0], "name", "Cedant.legalName", "skos:narrowMatch", "judge-confirmed"),
            orow(shapes[1], "name", "Cedant.legalName", "skos:narrowMatch", "judge-confirmed"),
            orow(shapes[2], "name", "", "NONE", "flagged", checklist=""),
            orow(shapes[3], "name", "", "NONE", "gap", checklist=""),
            orow(shapes[4], "name", "Intermediary.legalName", "skos:relatedMatch", "judge-confirmed"),
            orow(shapes[5], "name", "", "NONE", "gap", checklist=""),
            orow(shapes[0], "cnpj_number", "", "NONE", "flagged", checklist=""),
            orow(shapes[1], "cnpj_number", "", "NONE", "flagged", checklist=""),
            orow(shapes[2], "cnpj_number", "Customer.taxId", "skos:relatedMatch", "judge-confirmed"),
            orow("opin_address.name", "x", "", "NONE", "gap", checklist="")]
    n = cv.apply_opin_group_rule(rows)
    assert n == 5
    names = [r for r in rows if r["subject_label"].endswith(".name") and r["table"] in shapes]
    assert all(r["object_label"] == "Cedant.legalName" and r["predicate_id"] == "skos:narrowMatch" for r in names)
    assert all(r["status"] == "judge-confirmed" and r["checklist_ok"] == "yes" for r in names)
    assert names[2]["convention"] == "opin-group" and names[0]["convention"] == ""
    assert names[3]["justification"].startswith("Group rule")
    cnpj = [r for r in rows if r["subject_label"].endswith(".cnpj_number")]
    assert cnpj[2]["predicate_id"] == "NONE" and cnpj[2]["status"] == "flagged" and cnpj[2]["convention"] == "opin-group"
    assert rows[-1]["convention"] == ""
