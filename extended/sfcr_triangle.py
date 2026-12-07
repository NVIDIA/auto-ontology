# ABOUTME: Extra readers for the S.19.01 claims triangle of an SFCR (pdftotext -bbox words; tesseract OCR words as a
# ABOUTME: cross-check only) and a comparison of every reading method with a hand-keyed triangle sample.
# SPDX-License-Identifier: Apache-2.0
"""Usage (from nvidia-verum/):

    uv run --project .. --with pdfplumber python sfcr_triangle.py <sfcr.pdf> out/sfcr/<slug>/gold-triangle.tsv \\
        out/sfcr/<slug>/triangle-methods.json

Every method turns words with coordinates into cells with the same row and column rules as sfcr_extract. Numbers
come from deterministic text extraction; OCR is only a cross-check and never a source of a shown value. No language
model reads any number.
"""

from __future__ import annotations

import csv
import html
import json
import re
import subprocess
import sys
import tempfile
from decimal import Decimal
from pathlib import Path

import sfcr_extract as se

TEMPLATE = "S.19.01.21"
PAGE = re.compile(r"<page\b.*?</page>", re.S)
WORD = re.compile(r'<word xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="[\d.]+">(.*?)</word>')
OCR_DPI = 300
OCR_CODE = re.compile(r"^[RrCc][0-9Oo]{4}$")
OCR_TEMPLATE = re.compile(r"^[$S]\.(\d{2}\.\d{2}\.\d{2})$")


def _ocr_token(text: str) -> str:
    """OCR reads the letter O for the digit 0 in row and column codes, and $ for S in a template code. Only these
    code tokens are normalised; amounts stay exactly as OCR read them."""
    if OCR_CODE.match(text):
        return text[0].upper() + text[1:].replace("O", "0").replace("o", "0")
    m = OCR_TEMPLATE.match(text)
    return f"S.{m.group(1)}" if m else text


def bbox_pages(text: str) -> list[list[dict]]:
    """pdftotext -bbox output: the words of each page with x0, x1 and top in points."""
    return [[{"text": html.unescape(w), "x0": float(x0), "x1": float(x1), "top": float(top)}
             for x0, top, x1, w in WORD.findall(page)] for page in PAGE.findall(text)]


def cells_from_bbox(words: list[dict], page: int, fmt: dict | None = None) -> list[se.Cell]:
    return se.cells_from_words(words, page, None, fmt=fmt)


def ocr_words(tsv: str) -> list[dict]:
    """tesseract TSV output: the recognised words (level 5) with their pixel coordinates."""
    out = []
    for r in csv.DictReader(tsv.splitlines(), delimiter="\t"):
        if r["level"] == "5" and r["text"].strip():
            left, width = float(r["left"]), float(r["width"])
            out.append({"text": _ocr_token(r["text"].strip()), "x0": left, "x1": left + width, "top": float(r["top"])})
    return out


def _values(cells: list[se.Cell]) -> dict[str, str]:
    return {c.code: c.text for c in cells if c.template == TEMPLATE}


def score(gold: list[dict], got: dict[str, str]) -> dict:
    misses = []
    for g in gold:
        code = f"{g['template']}/{g['row']}/{g['col']}"
        want, have = se.parse_number(g["value"]), se.parse_number(got.get(code))
        if want is None or have != want:
            misses.append({"code": code, "gold": g["value"], "got": got.get(code)})
    exact = len(gold) - len(misses)
    return {"cells": len(gold), "exact": exact, "rate": exact / len(gold) if gold else 0.0, "misses": misses}


def agreement(a: dict[str, str], b: dict[str, str]) -> dict:
    common = sorted(set(a) & set(b))
    same = sum(1 for c in common if se.parse_number(a[c]) is not None and se.parse_number(a[c]) == se.parse_number(b[c]))
    return {"common": len(common), "same": same, "rate": same / len(common) if common else 0.0}


def triangle_pages(pages_text: list[str]) -> list[int]:
    return [n for n in se.annex_pages(pages_text) if TEMPLATE in pages_text[n - 1]]


def read_ocr(pdf: Path, page: int, fmt: dict | None = None) -> list[se.Cell]:
    with tempfile.TemporaryDirectory() as tmp:
        stem = Path(tmp) / "p"
        subprocess.run(["pdftoppm", "-r", str(OCR_DPI), "-f", str(page), "-l", str(page), "-png", str(pdf), str(stem)],
                       check=True, capture_output=True)
        image = next(Path(tmp).glob("p*.png"))
        tsv = subprocess.run(["tesseract", str(image), "stdout", "--psm", "11", "tsv"], check=True, capture_output=True,
                             text=True).stdout
    return se.cells_from_words(ocr_words(tsv), page, None, fmt=fmt)


def compare_methods(pdf: Path, gold: list[dict], ocr: bool = True, fmt: dict | None = None) -> dict:
    pages_text = se.layout_pages(pdf)
    pages = triangle_pages(pages_text)
    plumber = se.read_words(pdf, pages, fmt=fmt)
    layout = se.read_layout(pages_text, pages, fmt=fmt)
    agreed = {c["code"]: c["readers"]["pdftotext"] for c in se.agree(plumber, layout, {}) if c["status"] == "agreed"}
    bbox_text = subprocess.run(["pdftotext", "-bbox", str(pdf), "-"], capture_output=True, text=True, check=True).stdout
    bbox_words = bbox_pages(bbox_text)
    bbox = [c for n in pages for c in cells_from_bbox(bbox_words[n - 1], n, fmt)]
    methods = {"pdfplumber words": _values(plumber), "pdftotext layout": _values(layout),
               "agreed (pdfplumber + pdftotext layout)": {k: v for k, v in agreed.items() if k.startswith(TEMPLATE)},
               "pdftotext bbox words": _values(bbox)}
    if ocr:
        methods["tesseract OCR (cross-check only)"] = _values([c for n in pages for c in read_ocr(pdf, n, fmt)])
    names = list(methods)
    return {"pages": pages, "sample_cells": len(gold),
            "methods": {n: score(gold, methods[n]) | {"cells_read": len(methods[n])} for n in names},
            "agreement": {f"{a} vs {b}": agreement(methods[a], methods[b])
                          for i, a in enumerate(names) for b in names[i + 1:]}}


def main(argv: list[str]) -> None:
    with open(argv[1], encoding="utf-8") as fh:
        gold = list(csv.DictReader(fh, delimiter="\t"))
    result = compare_methods(Path(argv[0]), gold)
    Path(argv[2]).write_text(json.dumps(result, indent=1, default=str))
    for name, s in result["methods"].items():
        print(f"{s['exact']:>4}/{s['cells']} {s['rate']:.1%}  read {s['cells_read']:>4}  {name}")
    for name, a in result["agreement"].items():
        print(f"  agree {a['same']}/{a['common']}  {name}")


if __name__ == "__main__":
    main(sys.argv[1:])
