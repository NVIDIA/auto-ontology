# ABOUTME: Reads QRT cells from annex pages printed as images: renders each page, runs tesseract (sparse text mode) and
# ABOUTME: feeds the word positions to the same line, template and column logic as the two text readers.
# SPDX-License-Identifier: Apache-2.0
"""One engine reads these pages, so a cell has status "ocr", never "agreed". The template comes from the page's row
codes (the titles of image annexes are often text outside the image, or absent)."""

from __future__ import annotations

import csv
import io
import re
import subprocess
import tempfile
from pathlib import Path

import sfcr_extract as se

DPI = 300


CODE_LIKE = re.compile(r"^[RC][0-9OoIl]{4}$")


def fix_code(text: str) -> str:
    """OCR reads the zero of a row or column code as the letter O, and a one as I or l: R0510 comes out as RO510."""
    return text[0] + text[1:].translate(str.maketrans("OoIl", "0011")) if CODE_LIKE.match(text) else text


def tsv_words(tsv: str, dpi: int = DPI) -> list[dict]:
    """Word rows of tesseract's TSV output as word dicts in points (the unit pdfplumber uses)."""
    scale = 72 / dpi
    out = []
    for r in csv.DictReader(io.StringIO(tsv), delimiter="\t", quoting=csv.QUOTE_NONE):
        text = (r.get("text") or "").strip()
        if r.get("level") != "5" or not text:
            continue
        left, top, width, height = (int(r[k]) for k in ("left", "top", "width", "height"))
        out.append({"text": fix_code(text), "x0": left * scale, "x1": (left + width) * scale, "top": top * scale,
                    "bottom": (top + height) * scale})
    return out


def ocr_page(pdf: Path, page: int, lang: str = "eng") -> list[dict]:
    with tempfile.TemporaryDirectory() as tmp:
        prefix = Path(tmp) / "p"
        subprocess.run(["pdftoppm", "-r", str(DPI), "-f", str(page), "-l", str(page), "-png", str(pdf), str(prefix)],
                       check=True, capture_output=True)
        image = next(Path(tmp).glob("p-*.png"))
        tsv = subprocess.run(["tesseract", str(image), "-", "--psm", "11", "-l", lang, "tsv"],
                             check=True, capture_output=True, text=True).stdout
    return tsv_words(tsv)


DOT_THOUSANDS = re.compile(r"\(?-?\d{1,3}(?:\.\d{3})+\)?")


def comma_misread(text: str, fmt: dict | None) -> str:
    """OCR often reads a printed comma as a dot. In a report that prints comma thousands (no number format in the
    config), an amount like 6.918 or 1.779.441 is 6,918 or 1,779,441: amounts in a QRT are not printed to three decimals."""
    return text.replace(".", ",") if fmt is None and DOT_THOUSANDS.fullmatch(text) else text


def cells_from_ocr_pages(pages: list[tuple[int, list[dict]]], fmt: dict | None,
                         columns_of: dict[tuple[str, str], list[str]], unit: str,
                         titles: dict[str, set[str]] | None = None) -> list[dict]:
    template = None
    found: dict[str, se.Cell] = {}
    for n, words in pages:
        lines = se.word_lines(words)
        texts = [" ".join(t[0] for t in ln) for ln in lines]
        template = se.page_template(template, texts, columns_of, titles)
        for c in se.cells_from_lines(lines, n, template, fmt=fmt, columns_of=columns_of):
            found.setdefault(c.code, c)
        template = se.last_template(texts, template)
    out = []
    for code, c in sorted(found.items()):
        parsed = se.parse_number(comma_misread(c.text, fmt))
        if parsed is None:
            continue
        value = str(parsed[0])
        out.append({"code": code, "template": c.template, "row": c.row, "col": c.col, "value": value,
                    "unit": "percent" if parsed[1] else unit, "page": c.page, "status": "ocr", "repeated": False,
                    "readers": {"tesseract": value}})
    return out


def extract_ocr(pdf: Path, pages: list[int], fmt: dict | None, columns_of: dict[tuple[str, str], list[str]],
                unit: str, lang: str = "eng", titles: dict[str, set[str]] | None = None) -> list[dict]:
    return cells_from_ocr_pages([(n, ocr_page(pdf, n, lang)) for n in pages], fmt, columns_of, unit, titles)
