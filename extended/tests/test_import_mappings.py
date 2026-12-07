# ABOUTME: Tests for import_mappings — proposed WCIO/IAIABC mappings become attributes on Verum terms.
# ABOUTME: Checks attachment to every layout an element appears in, NONE rows left out, idempotent ids.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import import_mappings as im

DOC = {
    "data_layer": {
        "databases": [
            {
                "id": "db-w",
                "schemas": [
                    {
                        "id": "s-w",
                        "name": "wcio",
                        "database_name": "wcio",
                        "tables": [
                            {
                                "id": "t-stat",
                                "name": "wcstat",
                                "columns": [
                                    {"id": "c-stat-acc", "name": "accident_date"}
                                ],
                            },
                            {
                                "id": "t-cdci",
                                "name": "wccdci",
                                "columns": [
                                    {"id": "c-cdci-acc", "name": "accident_date"}
                                ],
                            },
                        ],
                    }
                ],
            }
        ],
        "foreign_keys": [],
        "joins": [],
    },
    "semantic_layer": {
        "terms": [
            {
                "id": "term-loss",
                "name": "LossEvent",
                "description": "",
                "represents": ["t-loss"],
                "columns_attributes": [
                    {
                        "id": "a1",
                        "name": "lossDate",
                        "description": "",
                        "column_id": "c-loss",
                    }
                ],
            },
        ]
    },
}
LINEAGE = [
    {
        "database": "wcio",
        "table": "wcstat",
        "column": "accident_date",
        "source_id": "1001",
    },
    {
        "database": "wcio",
        "table": "wccdci",
        "column": "accident_date",
        "source_id": "1001",
    },
    {"database": "wcio", "table": "wcstat", "column": "x", "source_id": "9"},
]
ROWS = [
    {
        "standard": "wcio",
        "subject_id": "1001",
        "subject_label": "ACCIDENT DATE",
        "predicate_id": "skos:broadMatch",
        "object_label": "LossEvent.lossDate",
        "confidence": "0.82",
        "justification": "Injury date is a loss date.",
    },
    {
        "standard": "wcio",
        "subject_id": "9",
        "subject_label": "ODD",
        "predicate_id": "NONE",
        "object_label": "",
        "confidence": "0.70",
        "justification": "No such concept.",
    },
]


def test_a_mapping_attaches_every_occurrence_to_the_target_term() -> None:
    doc, stats = im.attach_mappings(copy.deepcopy(DOC), ROWS, LINEAGE)

    term = doc["semantic_layer"]["terms"][0]
    added = [a for a in term["columns_attributes"] if a["id"] != "a1"]
    assert sorted(a["column_id"] for a in added) == ["c-cdci-acc", "c-stat-acc"]
    assert set(term["represents"]) == {"t-loss", "t-stat", "t-cdci"}
    assert added[0]["name"] == "WCIO 1001 ACCIDENT DATE"
    assert (
        "skos:broadMatch" in added[0]["description"]
        and "0.82" in added[0]["description"]
    )
    assert "LossEvent.lossDate" in added[0]["description"]
    assert stats == {
        "mapped_elements": 1,
        "attributes_added": 2,
        "gaps": 1,
        "unresolved": 0,
    }


def test_ids_are_deterministic_so_a_second_import_creates_nothing() -> None:
    first, _ = im.attach_mappings(copy.deepcopy(DOC), ROWS, LINEAGE)
    second, _ = im.attach_mappings(copy.deepcopy(DOC), ROWS, LINEAGE)

    ids = lambda d: sorted(
        a["id"] for a in d["semantic_layer"]["terms"][0]["columns_attributes"]
    )
    assert ids(first) == ids(second)


def test_a_target_term_missing_from_the_model_is_counted_not_invented() -> None:
    rows = [dict(ROWS[0], object_label="Ghost.thing")]

    doc, stats = im.attach_mappings(copy.deepcopy(DOC), rows, LINEAGE)

    assert stats["unresolved"] == 1
    assert len(doc["semantic_layer"]["terms"]) == 1


def test_uploads_over_the_frontend_body_limit_go_straight_to_the_backend() -> None:
    assert im.upload_route(9_000_000) == "frontend"
    assert im.upload_route(10 * 1024 * 1024 - 1) == "frontend"
    assert im.upload_route(10 * 1024 * 1024) == "backend"
    assert im.upload_route(10_919_228) == "backend"


def test_description_carries_tier_and_status_when_present() -> None:
    row = {"predicate_id": "skos:exactMatch", "object_label": "Policy.policyNumber", "confidence": "0.90",
           "justification": "same number", "tier": "T1", "status": "machine-agreed", "agreement": "agree-target"}
    text = im.proposal_description(row)
    assert "tier T1" in text and "status machine-agreed" in text and text.endswith("same number")
    assert "tier" not in im.proposal_description({k: row[k] for k in ("predicate_id", "object_label", "confidence", "justification")})


def test_drop_proposals_removes_only_the_named_source() -> None:
    doc = copy.deepcopy(DOC)
    term = doc["semantic_layer"]["terms"][0]
    term["columns_attributes"] += [{"id": "p1", "name": "WCIO 1001 x", "description": "", "column_id": "c-loss"},
                                   {"id": "p2", "name": "OMG_PC a.b", "description": "", "column_id": "c-loss"}]
    assert im.drop_proposals(doc, "wcio") == 1
    assert [a["name"] for a in term["columns_attributes"]] == ["lossDate", "OMG_PC a.b"]


def test_replace_proposals_pure_parts() -> None:
    import replace_proposals as rp
    assert rp.prefix_pattern(["guidewire_pc", "omg_pc"]) == "^(GUIDEWIRE_PC|OMG_PC) "
    rows = [{"predicate_id": "skos:exactMatch", "object_label": "A.b"}, {"predicate_id": "NONE", "object_label": ""},
            {"predicate_id": "skos:relatedMatch", "object_label": ""}]
    assert rp.proposal_rows(rows) == rows[:1]
