# ABOUTME: Tests for ossie_export: folding several compiled terms of one table into one, and annotating Verum mappings.
# ABOUTME: The Ossie conversion itself is Auto-Ontology's converter, exercised on the real export.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ossie_export as ox


def doc() -> dict:
    return {
        "data_layer": {"databases": [{"schemas": [{"database_name": "guidewire_pc", "tables": [
            {"id": "t1", "name": "pc_cost", "columns": [{"id": "c1", "name": "amount"}, {"id": "c2", "name": "rate"}]},
            {"id": "t2", "name": "pc_policy", "columns": [{"id": "c3", "name": "policynumber"}]},
        ]}]}]},
        "semantic_layer": {"terms": [
            {"id": "a", "name": "Cost", "description": "", "represents": ["t1"],
             "columns_attributes": [{"id": "x1", "name": "Amount", "description": "", "column_id": "c1"},
                                    {"id": "x2", "name": "Rate", "description": "", "column_id": "c2"}]},
            {"id": "b", "name": "Rate Metadata", "description": "", "represents": ["t1"],
             "columns_attributes": [{"id": "x3", "name": "Rate", "description": "", "column_id": "c2"}]},
            {"id": "c", "name": "Policy", "description": "", "represents": ["t2"],
             "columns_attributes": [{"id": "x4", "name": "Policy Number", "description": "", "column_id": "c3"}]},
        ]},
    }


def test_each_table_keeps_one_term_and_the_others_fold_into_it() -> None:
    out, folded = ox.one_term_per_table(doc())

    names = [t["name"] for t in out["semantic_layer"]["terms"]]
    assert names == ["Cost", "Policy"]
    cost = out["semantic_layer"]["terms"][0]
    assert [a["name"] for a in cost["columns_attributes"]] == ["Amount", "Rate", "Rate (Rate Metadata)"]
    assert folded == {"pc_cost": ["Rate Metadata"]}


def test_verum_mappings_are_written_into_descriptions() -> None:
    mapping = [{"subject_label": "pc_policy.policynumber", "predicate_id": "skos:exactMatch",
                "object_label": "Policy.policyNumber", "confidence": "0.90", "agreement": "agree-target"}]
    tables = {"pc_policy": "Policy (skos:exactMatch 0.85)"}

    out = ox.annotate(doc(), mapping, tables)

    policy = out["semantic_layer"]["terms"][2]
    assert policy["description"].endswith("Verum: Policy (skos:exactMatch 0.85).")
    assert policy["columns_attributes"][0]["description"].endswith(
        "Verum: skos:exactMatch Policy.policyNumber (0.90, agree-target)."
    )
