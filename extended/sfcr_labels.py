# ABOUTME: Reads QRT rows that an annex prints without row and column codes, by matching each row's label to the DPM row
# ABOUTME: labels of the template in the order the template prints them (English labels only: the DPM has no others).
# SPDX-License-Identifier: Apache-2.0
"""A label can repeat inside a template ("Best estimate" once per block), so a row is matched only after the last row
matched before it, within a short window: the order of the printed table decides between equal labels. The values are
read only when their count is the count of data columns of that row; "-" counts as a column with no value. One reader
reads these pages, so a cell has status "label"."""

from __future__ import annotations

import re
from difflib import SequenceMatcher

import sfcr_extract as se

WINDOW = 25
MIN_RATIO = 0.82
FAR_RATIO = 0.92
TITLE_CODE = re.compile(r"S\.\d{2}\.\d{2}(?:\.\d{2})?")
DASHES = re.compile(r"[–—−-]")


def _norm(text: str) -> str:
    text = DASHES.sub(" ", text.lower()).replace("&", " and ")
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def template_rows(dictionary: list[dict]) -> dict[str, list[tuple[str, str]]]:
    """template -> [(row code, normalised leaf label)] in row-code order (the order the template prints)."""
    rows: dict[str, dict[str, str]] = {}
    for c in dictionary:
        rows.setdefault(c["template"], {})[c["row"]] = _norm(c["row_label"].split(" / ")[-1])
    return {t: sorted(r.items()) for t, r in rows.items()}


def _split(line: str, fmt: dict | None) -> tuple[str, list[str]]:
    """The label (text before the first value) and the values ("-" kept as an empty value)."""
    line = re.sub(r"(?<=\d)\ufffd(?=\d{3})", ",", line)   # a thousands separator the text engine could not map (Munich Re)
    tokens = se.merge_spaced_numbers(se._tokens(line), fmt)
    values, label_end = [], None
    for i, (text, start, _) in enumerate(tokens):
        t = se.normalise(text, fmt)
        if se.parse_number(t) is not None or t in {"-", "–", "—"}:
            if label_end is None:
                label_end = start
            values.append(t if se.parse_number(t) is not None else "-")
        elif label_end is not None:
            return "", []          # text after a value: not a table row
    label = line[:label_end] if label_end is not None else line
    return label.strip(), values


def _match(lines: list[tuple[str, list[str]]], rows: list[tuple[str, str]]) -> list[tuple[int, str]]:
    """(line index, row code) pairs, matched in order."""
    out, pointer = [], 0
    for i, (label, _) in enumerate(lines):
        n = _norm(label)
        if not n:
            continue
        # the first match of a page may start anywhere; later ones follow the last within a window, or further
        # on only with a near-exact label
        near = range(pointer, min(len(rows), pointer + WINDOW)) if out else range(pointer, len(rows))
        best, best_j = _best(n, rows, near)
        if (best_j is None or best < MIN_RATIO) and out:
            far_best, far_j = _best(n, rows, range(pointer + WINDOW, len(rows)))
            if far_j is not None and far_best >= FAR_RATIO:
                best, best_j = far_best, far_j
        if best_j is not None and best >= MIN_RATIO:
            out.append((i, rows[best_j][0]))
            pointer = best_j + 1
    return out


def _best(n: str, rows: list[tuple[str, str]], span: range) -> tuple[float, int | None]:
    best, best_j = 0.0, None
    for j in span:
        r = SequenceMatcher(None, n, rows[j][1]).ratio()
        if r > best:
            best, best_j = r, j
    return best, best_j


def cells_from_label_page(page_lines: list[str], page: int, carried: str | None, dictionary: list[dict],
                          fmt: dict | None) -> tuple[list[se.Cell], str | None]:
    rows_of = template_rows(dictionary)
    columns_of = se.taxonomy_columns(dictionary)
    lines = [_split(ln, fmt) for ln in page_lines]
    title = next((m.group(0) for ln in page_lines[:6] if (m := TITLE_CODE.search(ln))), None)
    candidates = [t for t in rows_of if title and t.startswith(title)] or ([carried] if carried in rows_of else []) or list(rows_of)
    scored = [(len(_match(lines, rows_of[t])), t) for t in candidates]
    best_n, template = max(scored) if scored else (0, None)
    if best_n < 2:
        return [], carried
    cells = []
    for i, row in _match(lines, rows_of[template]):
        values = lines[i][1]
        cols = columns_of.get((template, row), [])
        if values and len(values) == len(cols):
            cells += [se.Cell(template, row, col, v, page) for v, col in zip(values, cols) if v != "-"]
    return cells, template


def extract_labels(pages_text: list[str], pages: list[int], dictionary: list[dict], fmt: dict | None,
                   unit: str) -> list[dict]:
    found: dict[str, se.Cell] = {}
    template = None
    for n in pages:
        cells, template = cells_from_label_page(pages_text[n - 1].splitlines(), n, template, dictionary, fmt)
        for c in cells:
            found.setdefault(c.code, c)
    out = []
    for code, c in sorted(found.items()):
        parsed = se.parse_number(c.text)
        if parsed is None:
            continue
        out.append({"code": code, "template": c.template, "row": c.row, "col": c.col, "value": str(parsed[0]),
                    "unit": "percent" if parsed[1] else unit, "page": c.page, "status": "label", "repeated": False,
                    "readers": {"labels": c.text}})
    return out
