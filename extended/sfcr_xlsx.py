# ABOUTME: Reads QRT cells from an SFCR annex published as a workbook (one sheet per template, a header row of column
# ABOUTME: codes, rows carrying their row code), and names each sheet by the dictionary template its row codes fit best.
# SPDX-License-Identifier: Apache-2.0
"""The cells come from the workbook's own values, so there is one reader and no second one to agree with: the status is
"structured". Values keep the precision the workbook holds; the unit comes from the sheet's own unit line."""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from pathlib import Path

ROW = re.compile(r"^R\d{4}$")
COL = re.compile(r"^C\d{4}$")
SHEET_CODE = re.compile(r"S\.\d{2}\.\d{2}(?:\.\d{2})?")
UNITS = [(re.compile(r"(?i)\b(?:in\s+)?thousands?\s+(EUR|DKK|SEK|PLN|USD|GBP)\b|\b(EUR|DKK|SEK|PLN|USD|GBP)\s*thousands?\b"), "thousands"),
         (re.compile(r"(?i)\b(?:in\s+)?millions?\s+(EUR|DKK|SEK|PLN|USD|GBP)\b|\b(EUR|DKK|SEK|PLN|USD|GBP)\s*millions?\b"), "millions")]


def sheet_unit(texts: list[str]) -> str:
    for text in texts:
        for pattern, scale in UNITS:
            m = pattern.search(text)
            if m:
                return f"{(m.group(1) or m.group(2)).upper()} {scale}"
    return ""


def _template_for(prefix: str, rows: set[str], dictionary: list[dict]) -> str | None:
    """The dictionary template that starts with the sheet's code and holds most of the sheet's row codes."""
    candidates: dict[str, set[str]] = {}
    for c in dictionary:
        if c["template"].startswith(prefix):
            candidates.setdefault(c["template"], set()).add(c["row"])
    if not candidates:
        return None
    return max(candidates, key=lambda t: (len(rows & candidates[t]), -len(candidates[t])))


def _value(v) -> str | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        return str(Decimal(str(v)).normalize()) if not isinstance(v, str) else str(Decimal(v.replace(",", "")))
    except InvalidOperation:
        return None


def read_workbook(path: Path, dictionary: list[dict]) -> list[dict]:
    import openpyxl

    data_cells = {c["code"] for c in dictionary}
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    out: list[dict] = []
    for ws in wb.worksheets:
        code = SHEET_CODE.search(ws.title)
        if not code:
            continue
        rows = [list(r) for r in ws.iter_rows(values_only=True)]
        texts = [str(v) for r in rows for v in r if isinstance(v, str)]
        found = []
        header: dict[int, str] = {}
        for r in rows:
            strings = [(i, str(v).strip()) for i, v in enumerate(r) if v is not None]
            cols = {i: s for i, s in strings if COL.match(s)}
            row_code = next((s for _, s in strings if ROW.match(s)), None)
            if cols and not row_code:
                header = cols
                continue
            if row_code and header:
                for i, col in header.items():
                    if i < len(r):
                        val = _value(r[i])
                        if val is not None:
                            found.append((row_code, col, val))
        template = _template_for(code.group(0), {rc for rc, _, _ in found}, dictionary)
        if not template:
            continue
        unit = sheet_unit(texts)
        for rc, col, val in found:
            cell = f"{template}/{rc}/{col}"
            if cell in data_cells:
                out.append({"code": cell, "template": template, "row": rc, "col": col, "value": val, "unit": unit,
                            "page": ws.title, "status": "structured", "repeated": False,
                            "readers": {"workbook": val}})
    return out
