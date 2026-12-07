# ABOUTME: Tests for map_standards — evidence text, candidate prompts, decision-to-SSSOM rows, run comparison.
# ABOUTME: Pure functions only; the live run is verified by its outputs against the prior agent run.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import map_standards as ms

ELEMENT = ms.Element(
    standard="wcio",
    source_id="1001",
    name="ACCIDENT DATE",
    definition="The date of the injury",
    tables=["wcstat", "wccdci"],
    column_type="date",
    compiled_term="Claim",
    compiled_attribute="Accident Date",
    compiled_description="Date the workplace injury occurred.",
)
CANDIDATES = [
    ms.Candidate("LossEvent", "lossDate", "Date of the loss event", 0.81),
    ms.Candidate("Claim", "notificationDate", "Date the claim was notified", 0.74),
]


def test_evidence_text_carries_definition_layouts_type_and_compiled_reading() -> None:
    text = ms.evidence_text(ELEMENT)

    assert "WCIO element 1001: ACCIDENT DATE" in text
    assert "Definition: The date of the injury" in text
    assert "wcstat, wccdci" in text
    assert "date" in text
    assert "term 'Claim'" in text and "Date the workplace injury occurred." in text


def test_candidates_are_numbered_for_the_judge() -> None:
    lines = ms.candidate_lines(CANDIDATES)

    assert lines.splitlines()[0] == "[0] LossEvent.lossDate: Date of the loss event"
    assert lines.splitlines()[1].startswith("[1] Claim.notificationDate")


def test_a_decision_becomes_an_sssom_row() -> None:
    decision = ms.MappingDecision(
        predicate="skos:broadMatch",
        target=0,
        cardinality="1:1",
        confidence=0.82,
        construct_class="C1",
        not_observed=False,
        justification="Injury date is a species of loss date.",
    )

    row = ms.to_row(ELEMENT, CANDIDATES, decision)

    assert row["subject_id"] == "1001" and row["subject_label"] == "ACCIDENT DATE"
    assert (row["predicate_id"], row["object_label"], row["confidence"]) == (
        "skos:broadMatch",
        "LossEvent.lossDate",
        "0.82",
    )
    assert row["retrieval_rank"] == "1" and row["retrieval_score"] == "0.810"


def test_none_or_an_unknown_target_is_a_gap_with_no_object() -> None:
    none = ms.MappingDecision(
        predicate="NONE",
        target=None,
        cardinality="",
        confidence=0.7,
        construct_class="C5",
        not_observed=False,
        justification="No injury coding in the ontology.",
    )
    bad_index = none.model_copy(update={"predicate": "skos:relatedMatch", "target": 9})

    assert ms.to_row(ELEMENT, CANDIDATES, none)["object_label"] == ""
    assert ms.to_row(ELEMENT, CANDIDATES, bad_index)["predicate_id"] == "NONE"


def test_not_observed_forces_zero_confidence_and_the_marker() -> None:
    decision = ms.MappingDecision(
        predicate="NONE",
        target=None,
        cardinality="",
        confidence=0.5,
        construct_class="C5",
        not_observed=True,
        justification="Name is too thin.",
    )

    row = ms.to_row(ELEMENT, CANDIDATES, decision)

    assert row["confidence"] == "0.00"
    assert row["justification"].startswith("NOT OBSERVED:")


def test_comparison_counts_agreement_with_the_prior_run() -> None:
    new = [
        {
            "subject_id": "1",
            "predicate_id": "skos:broadMatch",
            "object_label": "LossEvent.lossDate",
        },
        {"subject_id": "2", "predicate_id": "NONE", "object_label": ""},
        {
            "subject_id": "3",
            "predicate_id": "skos:relatedMatch",
            "object_label": "Claim.status",
        },
        {
            "subject_id": "4",
            "predicate_id": "skos:relatedMatch",
            "object_label": "Policy.premium",
        },
    ]
    prior = [
        {
            "subject_id": "1",
            "predicate_id": "skos:broadMatch",
            "object_label": "LossEvent.lossDate",
        },
        {"subject_id": "2", "predicate_id": "NONE", "object_label": ""},
        {"subject_id": "3", "predicate_id": "NONE", "object_label": ""},
        {
            "subject_id": "4",
            "predicate_id": "skos:relatedMatch",
            "object_label": "Policy.basePremium",
        },
    ]

    c = ms.compare(new, prior)

    assert c["both"] == 4
    assert c["same_mapped_or_none"] == 3
    assert c["both_mapped"] == 2
    assert c["same_target"] == 1
    assert c["same_entity"] == 2
    assert c["new_only_mapped"] == 1 and c["prior_only_mapped"] == 0


def test_pool_merges_nearest_attributes_with_top_entities_best_first_without_repeats() -> (
    None
):
    knn = [
        ms.Candidate("Claim", "status", "s", 0.70),
        ms.Candidate("Policy", "premium", "p", 0.60),
    ]
    expanded = [
        ms.Candidate("Claim", "status", "s", 0.70),
        ms.Candidate("Claim", "lossDate", "d", 0.80),
        ms.Candidate("Claim", "reserve", "r", 0.40),
    ]

    pool = ms.merge_pool(knn, expanded)

    assert [c.label for c in pool] == [
        "Claim.lossDate",
        "Claim.status",
        "Policy.premium",
        "Claim.reserve",
    ]


def test_a_judging_packet_carries_the_key_evidence_and_numbered_candidates() -> None:
    packet = ms.judging_packet(ELEMENT, CANDIDATES)

    assert packet["key"] == "wcio:1001"
    assert packet["element"] == ms.evidence_text(ELEMENT)
    assert packet["candidates"] == ms.candidate_lines(CANDIDATES).splitlines()


def test_slices_split_packets_evenly_and_keep_order() -> None:
    assert ms.slices(list(range(10)), 4) == [[0, 1, 2], [3, 4, 5], [6, 7], [8, 9]]
