# ABOUTME: Tests for sfcr_xlsx: QRT cells read from a workbook with one sheet per template, a header row of column
# ABOUTME: codes and rows that carry their row code, resolved to the dictionary's template codes.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import sys
from pathlib import Path

import openpyxl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sfcr_xlsx as sx

DICT = [{"code": f"S.02.01.02/{r}/C0010", "template": "S.02.01.02", "row": r, "col": "C0010", "modules": ["aps", "apg"]}
        for r in ("R0030", "R0040", "R0500")]
DICT += [{"code": f"S.23.01.{s}/{r}/{c}", "template": f"S.23.01.{s}", "row": r, "col": c, "modules": [m]}
         for s, m, rows in (("01", "aps", ("R0010", "R0580")), ("22", "apg", ("R0010", "R0610", "R0680")))
         for r in rows for c in ("C0010", "C0020")]


def test_cells_come_from_rows_with_a_row_code_under_the_column_code_header(tmp_path: Path) -> None:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "S.02.01"
    for row in (["S.02.01"], ["in Thousand EUR"], ["Assets", None, None, "C0010"], ["AST", "Intangible assets", "R0030", 433.7094],
                ["AST", "Deferred tax assets", "R0040", 417576.5], ["Total assets", None, "R0500", None]):
        ws.append(row)
    ws2 = wb.create_sheet("S.23.01")
    for row in (["Own funds"], ["", "", "C0010", "C0020"], ["Share capital", "R0010", 100, 100], ["Min group SCR", "R0610", 5, None],
                ["Total group SCR", "R0680", 40, None]):
        ws2.append(row)
    path = tmp_path / "qrt.xlsx"
    wb.save(path)
    cells = {c["code"]: c for c in sx.read_workbook(path, DICT)}
    assert cells["S.02.01.02/R0030/C0010"]["value"] == "433.7094"
    assert cells["S.02.01.02/R0030/C0010"]["unit"] == "EUR thousands"
    assert cells["S.02.01.02/R0030/C0010"]["status"] == "structured"
    assert "S.02.01.02/R0500/C0010" not in cells
    assert cells["S.23.01.22/R0610/C0010"]["value"] == "5"      # the group template: its rows fit best
    assert "S.23.01.22/R0610/C0020" not in cells
    assert sx.sheet_unit(["in Thousand EUR"]) == "EUR thousands" and sx.sheet_unit(["EUR millions"]) == "EUR millions"
