# ABOUTME: Tests for sfcr_labels: QRT rows printed without codes, matched to the DPM row labels of the template in the
# ABOUTME: order the template prints them, with the template taken from the title or from the labels themselves.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sfcr_labels as sl

DICT = [{"code": f"S.02.01.02/{r}/C0010", "template": "S.02.01.02", "row": r, "col": "C0010", "row_label": lab}
        for r, lab in (("R0030", "Assets / Intangible assets"), ("R0040", "Assets / Deferred tax assets"),
                       ("R0520", "Liabilities / Technical provisions - non-life (excluding health)"),
                       ("R0540", "Liabilities / Technical provisions - non-life / Technical provisions - non-life (excluding health) / Best Estimate"),
                       ("R0550", "Liabilities / Technical provisions - non-life / Technical provisions - non-life (excluding health) / Risk margin"),
                       ("R0580", "Liabilities / Technical provisions - health / Best Estimate"),
                       ("R0590", "Liabilities / Technical provisions - health / Risk margin"))]
DICT += [{"code": f"S.23.01.01/R0010/{c}", "template": "S.23.01.01", "row": "R0010", "col": c,
          "row_label": "Basic own funds / Ordinary share capital (gross of own shares)"} for c in ("C0010", "C0020")]


def test_rows_without_codes_are_matched_to_labels_in_template_order() -> None:
    page = ["Table S.02.01.02: Balance sheet", "In thousands of euros      Solvency II value",
            " Intangible assets                    -", " Deferred tax assets             116,712",
            "Technical provisions – Non-life (excluding Health)   16,576,086",
            "    Best estimate                     16,029,557", "    Risk margin    546,528",
            "  Technical provisions – Health (similar to Non-life)      124,347",
            "    Best estimate                         118,874", "    Risk margin                5,473"]
    cells = {c.code: c.text for c in sl.cells_from_label_page(page, 80, None, DICT, None)[0]}
    assert cells["S.02.01.02/R0040/C0010"] == "116,712"
    assert cells["S.02.01.02/R0540/C0010"] == "16,029,557"       # the first "Best estimate" belongs to non-life
    assert cells["S.02.01.02/R0580/C0010"] == "118,874"          # the second one to health
    assert "S.02.01.02/R0030/C0010" not in cells                  # printed "-": no value


def test_the_template_comes_from_the_labels_when_the_title_has_no_code() -> None:
    page = ["Liabilities as at December 31, 2025", "    Best estimate          16,029,557", "    Risk margin     546,528",
            "Deferred tax assets     12"]
    cells, template = sl.cells_from_label_page(page, 153, None, DICT, None)
    assert template == "S.02.01.02" and cells


def test_a_page_can_start_far_into_the_template() -> None:
    rows = [(f"R{i:04d}", f"asset line {i}") for i in range(10, 500, 10)] + [("R0510", "technical provisions non life"),
                                                                             ("R0520", "best estimate")]
    lines = [("Technical provisions – Non-life", ["16"]), ("Best estimate", ["15"])]
    assert sl._match(lines, rows) == [(0, "R0510"), (1, "R0520")]
