# ABOUTME: Tests for sfcr_ocr: tesseract's word table turned into the word positions the shared line, template and
# ABOUTME: column logic reads, and cells from OCR words marked as read by one engine.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sfcr_ocr as so

TSV = """level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext
5\t1\t1\t1\t1\t1\t100\t1000\t300\t40\t95\tBest
5\t1\t1\t1\t1\t2\t2000\t1000\t160\t40\t91\tR0670
5\t1\t1\t1\t1\t3\t2500\t1002\t60\t40\t90\t30
5\t1\t1\t1\t1\t4\t2575\t1002\t90\t40\t90\t227
5\t1\t1\t1\t1\t5\t2680\t1002\t90\t40\t90\t357
5\t1\t1\t1\t1\t6\t2800\t1002\t90\t40\t-1\t
4\t1\t1\t1\t1\t0\t100\t1000\t2700\t40\t-1\t
5\t1\t1\t1\t2\t1\t2000\t1100\t160\t40\t91\tRO680
5\t1\t1\t1\t2\t2\t2575\t1102\t90\t40\t90\t444
5\t1\t1\t1\t2\t3\t2680\t1102\t90\t40\t90\t835
5\t1\t1\t1\t3\t1\t2000\t1200\t160\t40\t91\tR0700
5\t1\t1\t1\t3\t2\t2770\t1202\t20\t40\t90\t0
"""


def test_tesseract_words_become_word_positions_in_points() -> None:
    words = so.tsv_words(TSV, dpi=300)
    assert [w["text"] for w in words][:5] == ["Best", "R0670", "30", "227", "357"]
    assert words[5]["text"] == "R0680"     # read as RO680, a letter O for the zero
    assert words[1]["x0"] == 2000 * 72 / 300 and words[1]["top"] == 1000 * 72 / 300


def test_ocr_cells_carry_one_reader_and_join_spaced_thousands() -> None:
    columns_of = {("S.02.01.02", r): ["C0010"] for r in ("R0670", "R0680", "R0700")}
    words = so.tsv_words(TSV, dpi=300)
    cells = so.cells_from_ocr_pages([(70, words)], {"thousands": "space", "decimal": ","}, columns_of, "EUR thousands")
    assert cells[0] == {"code": "S.02.01.02/R0670/C0010", "template": "S.02.01.02", "row": "R0670", "col": "C0010",
                      "value": "30227357", "unit": "EUR thousands", "page": 70, "status": "ocr", "repeated": False,
                      "readers": {"tesseract": "30227357"}}
    assert [c["value"] for c in cells] == ["30227357", "444835", "0"]


def test_in_a_report_with_comma_thousands_ocr_reads_a_dot_before_three_digits_as_a_comma() -> None:
    assert so.comma_misread("6.918", None) == "6,918" and so.comma_misread("-1.779.441", None) == "-1,779,441"
    assert so.comma_misread("2.18", None) == "2.18" and so.comma_misread("12.5%", None) == "12.5%"
    assert so.comma_misread("6.918", {"thousands": ".", "decimal": ","}) == "6.918"   # the report's own format
