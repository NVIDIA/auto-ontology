# ABOUTME: Tests for sfcr_methods: hit rates of each mapping stage (retrieval A and B, judged passes, reconciled, second
# ABOUTME: judge) against the reviewed bindings, and the agreement between the two passes.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sfcr_methods as sm

HERE = Path(__file__).resolve().parents[1]
FOLDER = HERE / "out" / "sfcr" / "zurich-insurance-europe-ag"

REFERENCE = {"u1": {"CapitalRequirement.solvencyCR"}, "u2": {"OwnFunds.tier2Funds"},
             "u3": {"CapitalRequirement.solvencyRatio", "OwnFunds.solvencyCoverageRatio"}}


def test_reference_collects_every_bound_attribute_per_unit() -> None:
    bindings = [{"attribute": "A.x", "cells": ["c1", "c2"]}, {"attribute": "B.y", "cells": ["c2"]}]
    unit_of = {"c1": "u1", "c2": "u2"}

    assert sm.reference(bindings, unit_of) == {"u1": {"A.x"}, "u2": {"A.x", "B.y"}}


def test_ranked_hits_count_attribute_hits_and_term_hits_at_one_and_five() -> None:
    ranked = {"u1": ["CapitalRequirement.solvencyCR", "OwnFunds"],
              "u2": ["OwnFunds", "X.a", "Y.b", "Z.c", "OwnFunds.tier2Funds"],
              "u3": ["Other.thing"]}

    s = sm.ranked_hits(ranked, REFERENCE)

    assert s == {"items": 3, "attribute_top1": 1, "attribute_top5": 2, "term_top1": 2, "term_top5": 2,
                 "attribute_top1_rate": 1 / 3, "attribute_top5_rate": 2 / 3}


def test_single_choice_hits_score_one_target_per_unit_and_count_no_target() -> None:
    chosen = {"u1": "CapitalRequirement.solvencyCR", "u2": "OwnFunds", "u3": ""}

    s = sm.choice_hits(chosen, REFERENCE)

    assert s == {"items": 3, "attribute": 1, "term_only": 1, "no_target": 1, "other": 0, "attribute_rate": 1 / 3}


def test_retrieved_in_run_keeps_only_attributes_that_retrieval_added_to_the_pool() -> None:
    pool = ["OwnFunds.totalOwnFunds", "OwnFunds", "CapitalRequirement", "CapitalRequirement.solvencyCR"]

    assert sm.retrieved_in_run(pool, ["OwnFunds.totalOwnFunds"]) == ["CapitalRequirement.solvencyCR"]
    assert sm.retrieved_in_run(["OwnFunds.totalOwnFunds", "OwnFunds"], ["OwnFunds.totalOwnFunds"]) == []


def test_pass_agreement_counts_same_target_and_same_term() -> None:
    a = {"u1": "A.x", "u2": "B.y", "u3": "", "u4": "C"}
    b = {"u1": "A.x", "u2": "B.z", "u3": "", "u4": "D.w"}

    assert sm.pass_agreement(a, b) == {"units": 4, "same_target": 2, "same_term": 3, "both_none": 1,
                                       "same_target_rate": 0.5, "same_term_rate": 0.75}


@pytest.mark.skipif(not (FOLDER / "method-comparison.json").exists(), reason="comparison not computed")
def test_written_comparison_has_every_stage_and_says_the_reference_is_small() -> None:
    result = json.loads((FOLDER / "method-comparison.json").read_text())

    assert result["reference"]["units"] == 27 and "small" in result["reference"]["note"]
    assert result["pass_a_retrieval_in_run"]["units_without_any_retrieved_attribute"] == 0   # after the retrieval fix
    assert set(result["stages"]) >= {"pass A retrieval as run (attributes in the judged pool)", "pass A retrieval (vector, :3011)", "pass B retrieval (BM25)", "pass A judged",
                                     "pass B judged", "reconciled (before second judge)", "after second judge"}
    assert "native Auto Ontology proposals" in result
