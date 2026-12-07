# ABOUTME: Tests for extension_candidates: turning mapping gaps into proposed new Verum terms and attributes.
# ABOUTME: Uses small in-memory tables; the live run reads the passes' TSVs and the compiled clone.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import extension_candidates as ec
from map_schema import Column, Table


def col(table: str, name: str, compiled: str = "") -> Column:
    return Column(f"{table}.{name}", table, name, f"{table}.{name}", "attribute", "text", "", f"The {name}", compiled)


def tables() -> list[Table]:
    return [
        Table("account", "Account", "A business arrangement.", [col("account", "account_name",
              "attribute 'Account Name' of term 'Account': name")], ["Account - A customer account."]),
        Table("line_of_business", "Line_Of_Business", "A line of business.", [col("line_of_business", "lob_code")],
              ["Line Of Business - A line."]),
        Table("policy", "Policy", "A policy.", [col("policy", "policy_number"), col("policy", "policy_form_text",
              "attribute 'Form Text' of term 'Policy': text")]),
        Table("person", "Person", "A person.", []),
    ]


def test_tables_no_pass_matched_become_new_terms_named_by_the_compile() -> None:
    a = {"account": [], "line_of_business": [], "policy": ["Policy"], "person": ["Customer"]}
    b = {"account": [], "line_of_business": ["Product"], "policy": ["Policy"], "person": []}

    terms = ec.new_terms(tables(), a, b)

    by_table = {t["tables"]: t for t in terms}
    assert by_table["account"]["term"] == "Account"
    assert by_table["account"]["gap_in"] == "both"
    assert by_table["account"]["attributes"] == "Account Name"
    assert by_table["line_of_business"]["gap_in"] == "auto-ontology pass only"
    assert by_table["person"]["term"] == "Person" and by_table["person"]["gap_in"] == "framework pass only"
    assert "policy" not in by_table


def test_unmapped_columns_of_matched_tables_become_new_attributes_on_the_matched_term() -> None:
    a = {"policy": ["Policy"]}
    b = {"policy": ["Policy", "Contract"]}
    rows_a = {"policy.policy_number": "Policy.policyNumber", "policy.policy_form_text": ""}
    rows_b = {"policy.policy_number": "Policy.policyNumber", "policy.policy_form_text": ""}

    attrs = ec.new_attributes(tables(), a, b, rows_a, rows_b)

    assert attrs == [{"column": "policy.policy_form_text", "on_term": "Policy", "attribute": "Form Text",
                      "definition": "The policy_form_text", "gap_in": "both"}]
