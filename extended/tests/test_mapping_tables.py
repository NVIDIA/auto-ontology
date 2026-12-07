# ABOUTME: Tests for mapping_tables: the full-row Markdown rendering of a source's mapping.tsv with the certified flag and
# ABOUTME: pipe/newline escaping so every judge sentence survives in a table cell.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mapping_tables as mt


def test_render_marks_certified_rows_and_escapes_cells() -> None:
    rows = [{"standard": "omg_pc", "subject_id": "Account.Name", "subject_label": "account.account_name", "kind": "attribute",
             "predicate_id": "skos:exactMatch", "object_label": "Account.accountName", "confidence": "0.90", "tier": "T1",
             "status": "machine-agreed", "agreement": "agree-target", "a_target": "Account.accountName", "b_target": "Account.accountName",
             "second_judge": "", "checklist_ok": "yes", "convention": "", "justification": "Both passes agree.\nName | definition match."},
            {"standard": "omg_pc", "subject_id": "Account.X", "subject_label": "account.x", "kind": "attribute", "predicate_id": "NONE",
             "object_label": "", "confidence": "0.00", "tier": "T4", "status": "gap", "agreement": "agree-none", "a_target": "",
             "b_target": "", "second_judge": "", "checklist_ok": "", "convention": "", "justification": "Neither pass found a target."}]
    md = mt.render("omg-pc", rows, {"omg_pc:Account.Name"})
    lines = md.splitlines()
    assert lines[0].startswith("# omg-pc") and "Rows: 2. Mapped: 1. Certified: 1." in md
    table = [ln for ln in lines if ln.startswith("| account.")]
    assert len(table) == 2
    assert "| yes | Both passes agree. Name \\| definition match. |" in table[0]
    assert table[1].count("|") == len(mt.COLUMNS) + 1 and "| gap |" in table[1]


def test_certified_keys_skip_comment_lines(tmp_path) -> None:
    p = tmp_path / "m.tsv"
    p.write_text("# curie_map: x\nsubject_id\tpredicate_id\nomg_pc:A.b\tskos:exactMatch\n")
    assert mt.certified_keys(p) == {"omg_pc:A.b"}
    assert mt.certified_keys(tmp_path / "none.tsv") == set()
