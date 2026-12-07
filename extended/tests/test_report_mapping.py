# ABOUTME: Tests for report_mapping's pure measures — confidence bands, target collapse, known-gap detection.
# ABOUTME: The full analysis is verified against the live run's outputs.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import report_mapping as rm


def row(
    label: str, predicate: str = "skos:relatedMatch", target: str = ""
) -> dict[str, str]:
    return {"subject_label": label, "predicate_id": predicate, "object_label": target}


def test_confidence_bands_follow_the_mapping_spec() -> None:
    assert [rm.confidence_band(x) for x in (0.9, 0.85, 0.6, 0.3, 0.01, 0.0)] == [
        "0.85-1.00",
        "0.85-1.00",
        "0.60-0.84",
        "0.30-0.59",
        "0.01-0.29",
        "0.00",
    ]


def test_collapse_counts_rows_that_share_a_target() -> None:
    rows = [
        row("a", target="Claim.status"),
        row("b", target="Claim.status"),
        row("c", target="Policy.id"),
        row("d", "NONE"),
    ]

    c = rm.collapse(rows)

    assert c["distinct_targets"] == 2
    assert c["rows_sharing_a_target"] == 2
    assert c["top_targets"][0] == ("Claim.status", 2)


def test_known_gaps_are_found_by_whole_words() -> None:
    rows = [
        row("GROSS WEEKLY WAGE", target="Employment.salary"),
        row("EMPLOYEE ADDRESS LINE 1", "NONE"),
        row("ACCIDENT STATE CODE", "NONE"),
        row("STATED VALUE INDICATOR", "NONE"),
    ]

    g = rm.known_gap_status(rows)

    assert g["Wages and earnings"] == {
        "elements": 1,
        "mapped": 1,
        "none": 0,
        "targets": [("Employment.salary", 1)],
    }
    assert g["Party address and contact"]["none"] == 1
    assert g["US jurisdiction and state"]["elements"] == 1  # STATED is not STATE


def test_policycenter_verum_coverage_counts_terms_and_attributes_per_domain() -> None:
    import report_schema as rp

    domains = {"Policy": ["primary", "domain-contract"], "Claim": ["primary", "domain-claim"]}
    mapped = [{"a_target": "Policy.policyNumber", "b_target": "Policy.status"},
              {"a_target": "", "b_target": "Policy.policyNumber"}]

    cov = rp.verum_coverage({"Policy": 10, "Claim": 5}, domains, {"pc_policy": ["Policy"]}, {}, mapped)

    assert cov["primary/contract"] == {"terms": 1, "attributes": 10, "terms_matched_by_table": 1,
                                       "terms_reached_by_column": 1, "attributes_reached": 2}
    assert cov["primary/claim"]["terms_reached_by_column"] == 0


def test_report_page_carries_the_source_copy_with_live_counts() -> None:
    import report_schema as rp

    page = rp.build_page(rp.REPORTS["omg-pc"], {"compiled_terms": 7, "compiled_attributes": 9, "verum_terms": 504},
                         {"x": 1}, [])

    assert "<title>OMG P&amp;C on Verum</title>" in page
    assert "__" not in page
    data = page.split("const D = ", 1)[1].split(";\n", 1)[0]
    assert '"short": "OMG P&C"' in data
    assert "7 terms, 9 attributes" in data
    assert "primary/claim" in data


def test_report_page_carries_an_explanation_under_the_reach_section() -> None:
    import report_schema as rp

    page = rp.build_page(rp.REPORTS["omg-pc"], {"compiled_terms": 1, "compiled_attributes": 1, "verum_terms": 504}, {}, [])

    assert "133 of 199" in page
    assert 'id="reach-note"' in page
