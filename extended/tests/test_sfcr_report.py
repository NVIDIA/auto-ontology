# ABOUTME: Tests for sfcr_report: person-check notes behind non-pass results, the pipeline view of each binding, the
# ABOUTME: report.json shape, the page's copy guard, and (integration) the report built from the committed experiment files.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sfcr_report as rp

HERE = Path(__file__).resolve().parents[1]
FOLDER = HERE / "out" / "sfcr" / "zurich-insurance-europe-ag"


def test_sum_gap_note_names_the_difference_in_euro_and_in_printed_thousands() -> None:
    row = {"label": "Non-life", "result": "fail", "inputs": {"technical_provision": "11455192000",
                                                              "best_estimate_liability": "11322835000", "risk_margin": "132356000"}}

    note = rp.gap_note(row, {"kind": "sum", "total": "technical_provision", "parts": ["best_estimate_liability", "risk_margin"]})

    assert "11,455,192,000" in note and "11,455,191,000" in note and "1,000 EUR" in note
    assert "rounds each figure to EUR thousands" in note and "up to 1.5 thousand" in note


def test_ratio_gap_note_compares_the_printed_ratio_with_the_ratio_of_the_printed_amounts() -> None:
    row = {"label": "Ratio", "result": "fail", "inputs": {"solvency_ratio": "1.53", "own_funds_available": "1633944000",
                                                           "solvency_cr": "1069838000"}}

    note = rp.gap_note(row, {"kind": "ratio", "ratio": "solvency_ratio", "numerator": "own_funds_available",
                             "denominator": "solvency_cr"})

    assert "1.5273" in note and "1.53" in note and "whole percent" in note


def test_not_evaluated_note_lists_the_inputs_without_a_value() -> None:
    row = {"label": "SST", "result": "not evaluated", "missing": ["sstCoverageRatio", "targetCapital"], "inputs": {}}

    assert rp.gap_note(row, None) == "Not evaluated: no value for sstCoverageRatio, targetCapital."


def test_pipeline_view_compares_the_proposal_with_the_reviewed_binding() -> None:
    unit_of = {"S.23.01.01/R0580/C0010": "S.23.01.01/R0580/C0010", "S.23.01.01/R0600/C0010": "S.23.01.01/R0600/C0010",
               "S.23.01.01/R0500/C0040": "S.23.01.01/R0500/C0040"}
    rows = {"S.23.01.01/R0580/C0010": {"object_label": "CapitalRequirement.solvencyCR", "predicate_id": "skos:broadMatch",
                                       "tier": "T1", "status": "machine-agreed"},
            "S.23.01.01/R0600/C0010": {"object_label": "CapitalRequirement.solvencyCR", "predicate_id": "skos:relatedMatch",
                                       "tier": "T2", "status": "judge-confirmed"},
            "S.23.01.01/R0500/C0040": {"object_label": "", "predicate_id": "NONE", "tier": "T4", "status": "gap"}}

    same = rp.pipeline_view({"attribute": "CapitalRequirement.solvencyCR", "cells": ["S.23.01.01/R0580/C0010"]}, unit_of, rows)
    term = rp.pipeline_view({"attribute": "CapitalRequirement.minimumCR", "cells": ["S.23.01.01/R0600/C0010"]}, unit_of, rows)
    none = rp.pipeline_view({"attribute": "OwnFunds.tier2Funds", "cells": ["S.23.01.01/R0500/C0040"]}, unit_of, rows)
    rows["S.23.01.01/R0580/C0010"] = {**rows["S.23.01.01/R0580/C0010"], "object_label": "CapitalRequirement"}
    term_only = rp.pipeline_view({"attribute": "CapitalRequirement.solvencyCR", "cells": ["S.23.01.01/R0580/C0010"]}, unit_of, rows)

    assert same[0]["agreement"] == "same attribute" and same[0]["tier"] == "T1"
    assert term[0]["agreement"] == "same term, other attribute"
    assert none[0]["agreement"] == "no proposal"
    assert term_only[0]["agreement"] == "same term, no attribute"


def test_copy_guard_finds_banned_words_other_insurers_and_images() -> None:
    page = "<p>Zurich Insurance Europe AG figures, certified by our ontology.</p><p>Compared with AXA.</p><img src=x>"

    problems = rp.copy_problems(page)

    assert {"certified", "ontology", "AXA", "<img"} <= set(problems)
    assert rp.copy_problems("<p>Zurich Insurance Europe AG: own funds 1,633,944.</p>") == []


@pytest.mark.skipif(not (FOLDER / "rules.json").exists(), reason="experiment files not on disk")
def test_report_built_from_the_experiment_files_has_every_section_and_a_trace_per_figure() -> None:
    report = rp.build_from_folder(FOLDER, HERE / "sfcr_bindings.yaml")

    assert set(report) >= {"insurer", "source", "model", "taxonomy", "figures", "rules", "scope", "measurements"}
    assert len(report["figures"]) == 27
    for f in report["figures"]:
        assert f["cells"] and all(c["page"] and c["link"].endswith(f"#page={c['page']}") for c in f["cells"])
        assert f["attribute"] and f["reason"] and f["concept"]
    results = {r["id"]: r for r in report["rules"]}
    assert "dq-finma-sst-ratio-identity" not in results     # a Swiss SST rule (scope CH, FINMAReturn): not in EU bindings
    for r in report["rules"]:
        if r["result"] != "pass":
            assert all(row["person_check"] for row in r["rows"] if row["result"] != "pass")
    assert report["scope"]["only_published_report"] is True
    assert rp.copy_problems(rp.render_html(report)) == []


def _two_segment_report() -> dict:
    config = {"bindings": [{"id": f"{k}_{s}", "attribute": a, "concept": k, "reason": "r", "cells": [f"S.02.01.02/R{n}/C0010"]}
                           for s, base in (("nl", 520), ("hnl", 560))
                           for k, a, n in (("tp", "TechnicalProvision.technicalProvision", f"0{base}"),
                                           ("be", "TechnicalProvision.bestEstimateLiability", f"0{base + 20}"),
                                           ("rm", "TechnicalProvision.riskMargin", f"0{base + 30}"))]}
    cells = [{"code": b["cells"][0], "template": "S.02.01.02", "value": "1", "unit": "EUR thousands", "page": 80, "status": "agreed",
              "readers": {"pdftotext": "1"}} for b in config["bindings"]]
    rows = [{"label": "Non-life", "result": "fail", "missing": [], "inputs": {"technical_provision": "3000", "best_estimate_liability": "1000", "risk_margin": "1000"},
             "bindings": {"technical_provision": "tp_nl", "best_estimate_liability": "be_nl", "risk_margin": "rm_nl"}},
            {"label": "Health", "result": "pass", "missing": [], "inputs": {"technical_provision": "2000", "best_estimate_liability": "1000", "risk_margin": "1000"},
             "bindings": {"technical_provision": "tp_hnl", "best_estimate_liability": "be_hnl", "risk_margin": "rm_hnl"}}]
    rules = [{"id": "dq-tp", "name": "TP", "plain": "TP = BE + RM.", "fit": "", "result": "fail", "evaluation_style": "violation-select",
              "sql": "", "check": None, "rows": rows}]
    source = {"insurer": "X", "page_url": "https://example.test/r.pdf", "report": "R", "taxonomy": {"release": "DPM"},
              "audit_note": "", "downloaded": "2026-11-29", "sha256": "0" * 64}
    return rp.build_report(config, {"version": "v1", "commit": "abc"}, source, cells, rules, [], [], [], {}, {})


def test_a_figure_shows_the_result_of_the_rule_rows_that_used_it_not_the_rule_overall() -> None:
    report = _two_segment_report()
    figs = {f["id"]: f for f in report["figures"]}

    assert figs["tp_nl"]["rules"] == [{"id": "dq-tp", "result": "fail"}]
    assert figs["be_hnl"]["rules"] == [{"id": "dq-tp", "result": "pass"}]
    page = rp.render_html(report)
    health_row = page[page.index('id="fig-be_hnl"'):].split("</tr>")[0]
    assert "Pass" in health_row and "Does not reconcile" not in health_row


@pytest.mark.skipif(not (FOLDER / "triangle-methods.json").exists(), reason="triangle comparison not on disk")
def test_report_carries_the_checked_claims_triangle_cells() -> None:
    report = rp.build_from_folder(FOLDER, HERE / "sfcr_bindings.yaml")

    tri = report["claims_triangle"]
    assert tri["sample"]["exact"] == tri["sample"]["cells"] == 100
    assert len(tri["cells"]) == 148 and all(c["code"].startswith("S.19.01.21/") and c["link"] for c in tri["cells"])
    assert tri["zeros_outside_dictionary"] == 110
    assert "claims triangle" in rp.render_html(report).lower()


def test_copy_guard_allows_the_page_s_own_insurer_but_not_the_others() -> None:
    page = "<p>AXA Versicherung AG figures.</p>"

    assert rp.copy_problems(page, "AXA Versicherung AG") == []
    assert rp.copy_problems(page + "<p>Generali</p>", "AXA Versicherung AG") == ["Generali"]


def test_report_lists_the_bindings_that_do_not_carry_over_and_why() -> None:
    report = _two_segment_report()
    assert report["carryover"]["carried"] == 6 and report["carryover"]["not_carried"] == []

    config_cells = [c for f in report["figures"] for c in f["cells"]]
    assert all(c["value"] is not None for c in config_cells)
    figs = rp.carryover([{"id": "tier3", "attribute": "OwnFunds.tier3Funds", "cells": ["S.23.01.01/R0500/C0050"]},
                         {"id": "scr", "attribute": "CapitalRequirement.solvencyCR", "cells": ["S.23.01.01/R0580/C0010"]},
                         {"id": "own", "attribute": "OwnFunds.totalOwnFunds", "cells": ["S.23.01.01/R0500/C0010"]},
                         {"id": "floor", "attribute": "CapitalRequirement.mcrAbsoluteFloor", "cells": ["S.28.01.01/R0350/C0070"]}],
                        {"S.23.01.01/R0580/C0010": {"value": None, "status": "disagree", "template": "S.23.01.01"}},
                        gold_codes={"S.23.01.01/R0500/C0010"})
    assert figs["carried"] == 0
    assert [f["reason"] for f in figs["not_carried"]] == [
        "no value printed at S.23.01.01/R0500/C0050 (blank cell), or not read",
        "the two readers did not agree at S.23.01.01/R0580/C0010",
        "printed at S.23.01.01/R0500/C0010 (in the gold set) but not read",
        "the report has no S.28.01.01 table"]


def test_a_figure_of_several_cells_with_a_missing_part_shows_no_total() -> None:
    fig = {"derived": True, "cells": [{"printed": "2,687,559", "value": "2687559"}, {"printed": None, "value": None}]}

    shown = rp._printed(fig)

    assert shown.startswith("n/a") and "2,687,559" in shown and "5,069" not in shown and "2,687,559<" not in shown.split("<br>")[0]


def test_the_lead_says_how_many_figures_have_a_value() -> None:
    report = _two_segment_report()
    report["carryover"] = {"carried": 5, "not_carried": [{"id": "x", "attribute": "A.b", "cells": [], "reason": "r"}]}

    assert "5 of them have a value in this report" in rp.render_html(report)


def test_a_cell_with_no_value_gets_no_page_link() -> None:
    fig = {"cells": [{"template": "S.23.01.01", "row": "R0500", "col": "C0030", "page": None, "link": "https://x.test/r.pdf#page=None"}]}

    assert "#page=None" not in rp._where(fig) and "no value" in rp._where(fig)


def test_a_cell_printed_blank_shows_that_it_was_read_as_zero() -> None:
    single = {"derived": False, "cells": [{"printed": None, "value": "0", "status": "blank-as-zero"}]}
    derived = {"derived": True, "cells": [{"printed": "2,687,559", "value": "2687559", "status": "agreed"},
                                          {"printed": None, "value": "0", "status": "blank-as-zero"}]}

    assert "printed blank, read as 0" in rp._printed(single)
    shown = rp._printed(derived)
    assert shown.startswith("2,687,559") and "blank = 0" in shown


def test_the_trace_of_a_blank_cell_says_it_was_read_as_zero() -> None:
    c = {"status": "blank-as-zero", "value": "0", "printed": None, "unit": "EUR thousands", "page": 120, "link": "https://x.test/r.pdf#page=120"}

    assert "Printed blank" in rp._cell_note(c) and "read as 0" in rp._cell_note(c) and "None" not in rp._cell_note(c)


def test_the_scope_counts_the_blank_cells_read_as_zero() -> None:
    report = _two_segment_report()
    report["scope"]["cells_blank_as_zero"] = 4

    assert "4 cells that the report prints blank, in rows it shows, are read as 0" in rp.render_html(report)


def test_a_rule_input_whose_binding_names_another_attribute_is_explained() -> None:
    row = {"label": "Ratio", "result": "not evaluated", "missing": ["solvency_ratio"], "inputs": {},
           "mismatched": {"solvency_ratio": "binding solvency_ratio names OwnFunds.solvencyCoverageRatio; the rule reads "
                                            "solvency_ratio of CapitalRequirement"}}

    note = rp.gap_note(row, None)

    assert "OwnFunds.solvencyCoverageRatio" in note and "model question" in note


def test_the_draft_banner_goes_only_when_every_binding_was_checked_by_a_person() -> None:
    checked = {"value_ok": True, "binding": "pipeline", "note": "", "reviewer": "Serge", "at": "2026-11-30"}
    values = {"a": {"value_ok": True, "reviewer": "Serge", "at": "2026-11-30"}}
    assert rp.review_state([{"id": "a", "reviewed": checked}, {"id": "b"}], values) == {
        "draft": True, "checked": 1, "bindings": 2, "dates": ["2026-11-30"]}
    assert rp.review_state([{"id": "a", "reviewed": checked}], None)["draft"] is True   # links checked, values of this report not
    state = rp.review_state([{"id": "a", "reviewed": checked}], values)
    assert state["draft"] is False

    report = _two_segment_report()
    report["draft"], report["review"] = False, state
    page = rp.render_html(report)
    assert "Draft for internal review" not in page and "checked by a person on 2026-11-30" in page and "Serge" not in page


def test_proposed_rules_appear_in_their_own_section_and_leave_the_official_counts_alone() -> None:
    report = _two_segment_report()
    before = rp.render_html(report)
    report["proposed_rules"] = [{"id": "dq-own-funds-coverage-above-100pct", "result": "pass",
                                 "description": "OwnFunds.solvencyCoverageRatio must be at least 1.00 (100%).",
                                 "proposal": {"kind": "variant", "replacesOrAmends": "dq-orsa-coverage-above-100pct"},
                                 "rows": [{"label": "SCR coverage", "result": "pass", "missing": [], "mismatched": {},
                                           "parameters": {}, "inputs": {"solvencyCoverageRatio": "1.53"}}]}]

    page = rp.render_html(report)

    section = page[page.index('id="proposed-rules"'):]
    assert "proposed, not in the model yet" in section and "dq-orsa-coverage-above-100pct" in section
    lead = lambda html: html[html.index('<p class="lead">'):html.index("</p>", html.index('<p class="lead">'))]  # noqa: E731
    assert lead(page) == lead(before)
