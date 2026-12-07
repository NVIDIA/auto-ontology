# ABOUTME: Tests for sfcr_measure: the go / no-go numbers of one SFCR (extraction on the gold set, link coverage of the
# ABOUTME: gold cells through the metric-level and the cell-level mappings, rules run) against the plan's thresholds.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sfcr_measure as sm

GOLD = [{"template": "S.23.01.01", "row": "R0580", "col": "C0010", "value": "1,069,838", "page": "90"},
        {"template": "S.23.01.01", "row": "R0600", "col": "C0010", "value": "481,427", "page": "90"},
        {"template": "S.23.01.01", "row": "R0400", "col": "C0020", "value": "0", "page": "89"}]
DICTIONARY = [{"code": "S.23.01.01/R0580/C0010", "metric": "mi1", "dps": "MET(s2md_met:mi1)"},
              {"code": "S.23.01.01/R0600/C0010", "metric": "mi2", "dps": "MET(s2md_met:mi2)"}]
CELLS = [{"code": "S.23.01.01/R0580/C0010", "value": "1069838", "unit": "EUR thousands", "status": "agreed"},
         {"code": "S.23.01.01/R0600/C0010", "value": "481427", "unit": "EUR thousands", "status": "agreed"},
         {"code": "S.23.01.01/R0400/C0020", "value": "0", "unit": "EUR thousands", "status": "agreed"}]


def test_metric_level_coverage_counts_gold_data_cells_whose_metric_kept_a_target() -> None:
    links = {"mi1": {"object_label": "CapitalRequirement.solvencyCR"}}

    cov = sm.metric_coverage(GOLD, DICTIONARY, links)

    assert cov == {"gold_cells": 3, "data_cells": 2, "not_data_cells": ["S.23.01.01/R0400/C0020"], "linked": 1, "rate": 0.5}


def test_cell_level_coverage_reads_the_pipeline_rows_of_the_unit_that_carries_each_cell() -> None:
    units = [{"source_id": "S.23.01.01/R0580/C0010", "cells": ["S.23.01.01/R0580/C0010"]},
             {"source_id": "S.23.01.01/R0600/C0010", "cells": ["S.23.01.01/R0600/C0010"]}]
    rows = [{"subject_id": "S.23.01.01/R0580/C0010", "object_label": "CapitalRequirement.solvencyCR", "status": "machine-agreed",
             "tier": "T1", "predicate_id": "skos:exactMatch"},
            {"subject_id": "S.23.01.01/R0600/C0010", "object_label": "", "status": "flagged", "tier": "T3", "predicate_id": "NONE"}]

    cov = sm.cell_coverage(GOLD, units, rows)

    assert cov["data_cells"] == 2 and cov["linked"] == 1 and cov["rate"] == 0.5
    assert cov["by_tier"] == {"T1": 1} and cov["by_predicate"] == {"skos:exactMatch": 1}
    assert cov["high_confidence"] == 0   # an exactMatch without a passed checklist is not high-confidence


def test_decision_is_go_only_when_every_threshold_holds() -> None:
    good = {"codes_printed": True, "extraction_rate": 1.0, "link_rate": 0.8, "rules_run": 8}

    assert sm.decide(good)["decision"] == "go"
    bad = sm.decide({**good, "link_rate": 0.5})
    assert bad["decision"] == "no-go" and bad["failed"] == ["link_rate"]


def test_codes_are_printed_only_when_every_gold_template_prints_row_and_column_codes() -> None:
    codes = {"S.23.01.01": {"row_codes": True, "column_codes": False}, "S.02.01.02": {"row_codes": True, "column_codes": True}}

    assert sm.codes_printed(codes, GOLD) is False
    assert sm.codes_printed(codes, [g for g in GOLD if g["template"] == "S.02.01.02"]) is True
    assert sm.codes_printed(None, GOLD) is True   # no record: the extractor found the codes it needed
