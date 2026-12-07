# ABOUTME: Tests for sfcr_batch: which templates print row and column codes, the per-insurer config, and a batch run
# ABOUTME: of the whole chain for one insurer (when its downloaded report is on disk).
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sfcr_batch as sb

HERE = Path(__file__).resolve().parents[1]
ZIE = HERE / "out" / "sfcr" / "zurich-insurance-europe-ag"


def test_code_presence_reports_row_and_column_codes_per_template() -> None:
    pages = ["S.02.01.02\n  C0010\nAssets R0030 1", "S.23.01.01\nTotale Classe 1\nCapitale R0010 1.618.628"]
    cells = [{"template": "S.02.01.02", "page": 1}, {"template": "S.23.01.01", "page": 2}]

    assert sb.code_presence(pages, cells) == {"S.02.01.02": {"row_codes": True, "column_codes": True, "pages": [1]},
                                              "S.23.01.01": {"row_codes": True, "column_codes": False, "pages": [2]}}


def test_config_needs_the_pdf_the_page_url_and_its_hash(tmp_path: Path) -> None:
    folder = tmp_path / "x"
    folder.mkdir()
    (folder / "source.json").write_text(json.dumps({"insurer": "X", "page_url": "https://x.test/r.pdf"}))

    with pytest.raises(ValueError, match="pdf_path"):
        sb.load_config(folder)


def test_config_checks_the_pdf_against_its_recorded_hash(tmp_path: Path) -> None:
    folder = tmp_path / "x"
    folder.mkdir()
    pdf = tmp_path / "r.pdf"
    pdf.write_bytes(b"%PDF-1.7 test")
    (folder / "source.json").write_text(json.dumps({"insurer": "X", "page_url": "https://x.test/r.pdf",
                                                    "pdf_path": str(pdf), "sha256": "0" * 64}))

    with pytest.raises(ValueError, match="sha256"):
        sb.load_config(folder)


@pytest.mark.skipif(not (ZIE / "source.json").exists(), reason="first insurer not on disk")
def test_batch_run_of_the_first_insurer_reproduces_its_go_decision(tmp_path: Path, monkeypatch) -> None:
    pytest.importorskip("playwright")
    config = json.loads((ZIE / "source.json").read_text())
    if not Path(config.get("pdf_path", "")).exists():
        pytest.skip("downloaded SFCR not on disk")
    monkeypatch.chdir(HERE)
    folder = tmp_path / "zie"
    folder.mkdir()
    for name in ("source.json", "gold.tsv", "gold-triangle.tsv"):
        shutil.copy(ZIE / name, folder / name)

    sb.run(folder, HERE / "sfcr_bindings.yaml")

    measurements = json.loads((folder / "measurements.json").read_text())
    committed = json.loads((ZIE / "measurements.json").read_text())
    assert measurements["go_no_go"] == committed["go_no_go"] and measurements["numbers"]["extraction_rate"] == 1.0
    assert json.loads((folder / "codes.json").read_text())["S.23.01.01"]["column_codes"] is True
    for name in ("report.json", "page.html", "page.pdf", "page.png", "review-items.json", "triangle-methods.json"):
        assert (folder / name).exists(), name


def test_column_codes_count_as_printed_only_when_every_needed_column_code_is_on_the_pages() -> None:
    pages = ["S.23.01.01\nTotale Classe 1\nR0010 1.618.628\n C0060\nR0700 1"]
    cells = [{"template": "S.23.01.01", "page": 1}]

    presence = sb.code_presence(pages, cells, needed={"S.23.01.01": {"C0010", "C0020", "C0060"}})

    assert presence["S.23.01.01"]["column_codes"] is False
    assert presence["S.23.01.01"]["missing_column_codes"] == ["C0010", "C0020"]
