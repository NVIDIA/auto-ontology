# ABOUTME: Tests for sfcr_triangle: extra readers for the S.19.01 claims triangle (pdftotext -bbox words, tesseract OCR
# ABOUTME: words as a cross-check only) and the comparison of every method with the hand-keyed triangle sample.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations
import os

import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sfcr_triangle as st

HERE = Path(__file__).resolve().parents[1]
FOLDER = HERE / "out" / "sfcr" / "zurich-insurance-europe-ag"
SFCR = Path(os.environ.get("SFCR_ZIE_PDF", "/nonexistent"))

BBOX = """<doc>
<page width="841.9" height="595.3">
<word xMin="60.0" yMin="60.0" xMax="95.0" yMax="66.0">S.19.01.21</word>
<word xMin="240.0" yMin="80.0" xMax="262.0" yMax="86.0">C0010</word>
<word xMin="220.0" yMin="90.0" xMax="238.0" yMax="96.0">R0160</word>
<word xMin="241.0" yMin="90.2" xMax="270.0" yMax="96.0">1,285,266</word>
</page>
<page width="841.9" height="595.3">
<word xMin="60.0" yMin="60.0" xMax="95.0" yMax="66.0">other</word>
</page>
</doc>"""

TSV = """level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext
5\t1\t1\t1\t1\t1\t120\t120\t70\t12\t96.1\tS.19.01.21
5\t1\t1\t1\t2\t1\t480\t160\t44\t12\t95.0\tC0010
5\t1\t1\t1\t3\t1\t440\t180\t36\t12\t94.0\tR0160
5\t1\t1\t1\t3\t2\t482\t181\t58\t12\t91.0\t1,285,266
4\t1\t1\t1\t3\t0\t440\t180\t100\t12\t-1\t
"""


def test_bbox_words_are_read_per_page_with_their_coordinates() -> None:
    pages = st.bbox_pages(BBOX)

    assert len(pages) == 2 and pages[0][3] == {"text": "1,285,266", "x0": 241.0, "x1": 270.0, "top": 90.2}


def test_bbox_words_give_cells_through_the_shared_line_and_column_rules() -> None:
    cells = st.cells_from_bbox(st.bbox_pages(BBOX)[0], page=88)

    assert [(c.code, c.text) for c in cells] == [("S.19.01.21/R0160/C0010", "1,285,266")]


def test_tesseract_words_skip_empty_and_structural_rows() -> None:
    words = st.ocr_words(TSV)

    assert [w["text"] for w in words] == ["S.19.01.21", "C0010", "R0160", "1,285,266"]
    assert words[3] == {"text": "1,285,266", "x0": 482.0, "x1": 540.0, "top": 181.0}


def test_method_scores_count_exact_cells_and_agreement_between_two_methods() -> None:
    gold = [{"template": "S.19.01.21", "row": "R0160", "col": "C0010", "value": "1,285,266", "page": "88"},
            {"template": "S.19.01.21", "row": "R0160", "col": "C0020", "value": "946,481", "page": "88"}]
    a = {"S.19.01.21/R0160/C0010": "1,285,266", "S.19.01.21/R0160/C0020": "946,481"}
    b = {"S.19.01.21/R0160/C0010": "1,285,266", "S.19.01.21/R0160/C0020": "946.481"}

    assert st.score(gold, a) == {"cells": 2, "exact": 2, "rate": 1.0, "misses": []}
    assert st.score(gold, b)["exact"] == 1
    assert st.agreement(a, b) == {"common": 2, "same": 1, "rate": 0.5}


@pytest.mark.skipif(not (SFCR.exists() and (FOLDER / "gold-triangle.tsv").exists()), reason="SFCR or triangle sample not on disk")
def test_the_two_text_engines_read_the_triangle_sample_exactly() -> None:
    with open(FOLDER / "gold-triangle.tsv", encoding="utf-8") as fh:
        gold = list(csv.DictReader(fh, delimiter="\t"))

    results = st.compare_methods(SFCR, gold, ocr=False)

    assert results["methods"]["agreed (pdfplumber + pdftotext layout)"]["rate"] == 1.0
    assert results["methods"]["pdftotext bbox words"]["rate"] == 1.0


def test_ocr_code_tokens_are_normalised_but_numbers_are_kept_as_read() -> None:
    tsv = TSV.replace("\tS.19.01.21\n", "\t$.19.01.21\n").replace("\tC0010\n", "\tco010\n").replace("\tR0160\n", "\tRO160\n")
    tsv = tsv.replace("\t1,285,266\n", "\t1,285,2O6\n")

    assert [w["text"] for w in st.ocr_words(tsv)] == ["S.19.01.21", "C0010", "R0160", "1,285,2O6"]
