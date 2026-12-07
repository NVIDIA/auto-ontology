# ABOUTME: Tests for sfcr_apply_review: the review items exported for the hand check (one per figure, disputed flag),
# ABOUTME: and applying a person's decisions to the gold set and the bindings file with a change log.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sfcr_apply_review as ar

HERE = Path(__file__).resolve().parents[1]
FOLDER = HERE / "out" / "sfcr" / "zurich-insurance-europe-ag"

BINDINGS = """# ABOUTME: test bindings
# ABOUTME: second line
model:
  path: /x/model.json
  version: v1.210

bindings:
  - id: scr
    attribute: CapitalRequirement.solvencyCR
    cells: [S.23.01.01/R0580/C0010]
    concept: Solvency Capital Requirement
    reason: The SCR.
  # a comment that must survive
  - id: solvency_ratio
    attribute: CapitalRequirement.solvencyRatio
    cells: [S.23.01.01/R0620/C0010]
    concept: Solvency ratio
    reason: The ratio.

rules: []
"""
GOLD = "template\trow\tcol\tvalue\tpage\nS.23.01.01\tR0580\tC0010\t1,069,838\t90\nS.23.01.01\tR0620\tC0010\t153%\t90\n"
KNOWN = {"CapitalRequirement.solvencyCR", "CapitalRequirement.solvencyRatio", "OwnFunds.solvencyCoverageRatio",
         "SolvencyIIReport.scrCoverageRatio"}

REPORT = {"source": {"page_url": "https://example.test/sfcr.pdf"}, "figures": [
    {"id": "scr", "concept": "Solvency Capital Requirement", "attribute": "CapitalRequirement.solvencyCR", "derived": False,
     "cells": [{"code": "S.23.01.01/R0580/C0010", "template": "S.23.01.01", "row": "R0580", "col": "C0010", "printed": "1,069,838",
                "value": "1069838", "page": 90, "link": "https://example.test/sfcr.pdf#page=90"}],
     "pipeline": [{"cell": "S.23.01.01/R0580/C0010", "target": "CapitalRequirement.solvencyCR", "predicate": "skos:broadMatch",
                   "tier": "T1", "status": "machine-agreed", "agreement": "same attribute"}]},
    {"id": "solvency_ratio", "concept": "Solvency ratio", "attribute": "CapitalRequirement.solvencyRatio", "derived": False,
     "cells": [{"code": "S.23.01.01/R0620/C0010", "template": "S.23.01.01", "row": "R0620", "col": "C0010", "printed": "153%",
                "value": "153", "page": 90, "link": "https://example.test/sfcr.pdf#page=90"}],
     "pipeline": [{"cell": "S.23.01.01/R0620/C0010", "target": "OwnFunds.solvencyCoverageRatio", "predicate": "skos:exactMatch",
                   "tier": "T1", "status": "machine-agreed", "agreement": "other target"}]}]}
REASONS = {"S.23.01.01/R0580/C0010": "Both passes agree.", "S.23.01.01/R0620/C0010": "Both passes agree on the ratio."}


def setup(tmp_path: Path) -> tuple[Path, Path]:
    (tmp_path / "gold.tsv").write_text(GOLD)
    bindings = tmp_path / "bindings.yaml"
    bindings.write_text(BINDINGS)
    return tmp_path, bindings


def test_items_have_one_entry_per_figure_with_page_link_draft_proposal_and_dispute_flag() -> None:
    items = ar.review_items(REPORT, REASONS)

    assert [i["id"] for i in items] == ["scr", "solvency_ratio"]
    ratio = items[1]
    assert ratio["printed_value"] == "153%" and ratio["pdf_page"] == 90
    assert ratio["pdf_url"] == "https://example.test/sfcr.pdf#page=90"
    assert ratio["cells"] == [{"template": "S.23.01.01", "row": "R0620", "col": "C0010", "page": 90, "printed": "153%"}]
    assert ratio["draft_binding"] == "CapitalRequirement.solvencyRatio"
    assert ratio["pipeline_proposal"] == [{"cell": "S.23.01.01/R0620/C0010", "target": "OwnFunds.solvencyCoverageRatio",
                                           "predicate": "skos:exactMatch", "tier": "T1", "status": "machine-agreed",
                                           "reason": "Both passes agree on the ratio."}]
    assert ratio["disputed"] is True and items[0]["disputed"] is False


def test_apply_corrects_the_gold_value_switches_bindings_and_keeps_comments(tmp_path: Path) -> None:
    folder, bindings = setup(tmp_path)
    decisions = {"reviewer": "S", "items": [
        {"id": "scr", "value_ok": False, "corrected_value": "1,069,839", "binding": "draft", "note": "typo in print"},
        {"id": "solvency_ratio", "value_ok": True, "binding": "pipeline", "note": "the ratio lives on OwnFunds"}]}

    log = ar.apply(decisions, ar.review_items(REPORT, REASONS), folder / "gold.tsv", bindings, KNOWN.__contains__)

    gold = {r["row"]: r["value"] for r in csv.DictReader(open(folder / "gold.tsv"), delimiter="\t")}
    assert gold == {"R0580": "1,069,839", "R0620": "153%"}
    text = bindings.read_text()
    assert "# a comment that must survive" in text and text.startswith("# ABOUTME: test bindings")
    assert "    attribute: OwnFunds.solvencyCoverageRatio\n" in text and "CapitalRequirement.solvencyRatio" not in text
    assert text.count("    reviewed: ") == 2
    assert {(e["id"], e["change"]) for e in log} == {("scr", "gold value"), ("scr", "reviewed"),
                                                      ("solvency_ratio", "binding"), ("solvency_ratio", "reviewed")}


def test_apply_takes_an_other_target_only_when_the_model_has_it(tmp_path: Path) -> None:
    folder, bindings = setup(tmp_path)
    good = {"items": [{"id": "solvency_ratio", "value_ok": True, "binding": "other", "other_target": "SolvencyIIReport.scrCoverageRatio"}]}
    bad = {"items": [{"id": "scr", "value_ok": True, "binding": "other", "other_target": "Nothing.here"}]}

    ar.apply(good, ar.review_items(REPORT, REASONS), folder / "gold.tsv", bindings, KNOWN.__contains__)
    assert "    attribute: SolvencyIIReport.scrCoverageRatio\n" in bindings.read_text()
    with pytest.raises(ValueError, match="Nothing.here"):
        ar.apply(bad, ar.review_items(REPORT, REASONS), folder / "gold.tsv", bindings, KNOWN.__contains__)


def test_apply_refuses_a_pipeline_choice_that_is_another_term_without_an_attribute(tmp_path: Path) -> None:
    folder, bindings = setup(tmp_path)
    report = json.loads(json.dumps(REPORT))
    report["figures"][0]["pipeline"][0]["target"] = "OwnFunds"

    with pytest.raises(ValueError, match="not an attribute"):
        ar.apply({"items": [{"id": "scr", "value_ok": True, "binding": "pipeline"}]}, ar.review_items(report, REASONS),
                 folder / "gold.tsv", bindings, KNOWN.__contains__)


def test_apply_refuses_an_unknown_figure(tmp_path: Path) -> None:
    folder, bindings = setup(tmp_path)

    with pytest.raises(ValueError, match="unknown"):
        ar.apply({"items": [{"id": "nope", "value_ok": True, "binding": "draft"}]}, ar.review_items(REPORT, REASONS),
                 folder / "gold.tsv", bindings, KNOWN.__contains__)


@pytest.mark.skipif(not (FOLDER / "review-items.json").exists(), reason="review items not written")
def test_written_review_items_cover_every_figure_and_flag_three_disputes() -> None:
    items = json.loads((FOLDER / "review-items.json").read_text())["items"]

    assert len(items) == 27
    for i in items:   # disputed exactly when a proposal names another attribute than the current binding
        other = any(p["target"] and p["target"] != i["draft_binding"] and "." in p["target"] for p in i["pipeline_proposal"])
        assert i["disputed"] == other, i["id"]
    assert all(i["pdf_url"].endswith(f"#page={i['pdf_page']}") for i in items)


def test_a_review_item_of_several_cells_with_a_missing_part_shows_no_total() -> None:
    report = json.loads(json.dumps(REPORT))
    fig = report["figures"][0]
    fig["derived"] = True
    fig["cells"].append({**fig["cells"][0], "code": "S.23.01.01/R0500/C0030", "col": "C0030", "printed": None, "value": None})

    item = ar.review_items(report, REASONS)[0]

    assert item["printed_value"] == "n/a (1,069,838 + blank)"


def test_decisions_keyed_by_item_id_are_accepted() -> None:
    keyed = {"scr": {"value_ok": True, "corrected_value": "", "binding": "draft", "other_target": "", "note": ""}}

    assert ar.decision_list(keyed) == [{"id": "scr", "value_ok": True, "corrected_value": "", "binding": "draft",
                                        "other_target": "", "note": ""}]
    listed = [{"id": "x", "value_ok": True, "binding": "draft"}]
    assert ar.decision_list({"items": listed}) == listed


def test_a_pipeline_choice_that_names_only_the_draft_term_confirms_the_term_and_keeps_the_attribute(tmp_path: Path) -> None:
    folder, bindings = setup(tmp_path)
    report = json.loads(json.dumps(REPORT))
    report["figures"][0]["pipeline"][0]["target"] = "CapitalRequirement"

    log = ar.apply({"reviewer": "Serge", "date": "2026-11-30", "items": [{"id": "scr", "value_ok": True, "binding": "pipeline"}]},
                   ar.review_items(report, REASONS), folder / "gold.tsv", bindings, KNOWN.__contains__)

    text = bindings.read_text()
    assert "    attribute: CapitalRequirement.solvencyCR\n" in text
    assert "term confirmed by person; attribute from draft" in text and '"at": "2026-11-30"' in text
    assert [e["change"] for e in log] == ["reviewed"]


def test_value_checks_are_recorded_per_report() -> None:
    decisions = {"reviewer": "Serge", "date": "2026-11-30",
                 "items": [{"id": "scr", "value_ok": True, "binding": "draft"}, {"id": "mcr", "value_ok": False, "binding": "draft"}]}

    assert ar.value_checks(decisions) == {"scr": {"value_ok": True, "reviewer": "Serge", "at": "2026-11-30"},
                                          "mcr": {"value_ok": False, "reviewer": "Serge", "at": "2026-11-30"}}
