# ABOUTME: End-to-end test of the SFCR page: extract the downloaded report, run the rules, measure, build the page, then
# ABOUTME: open it in headless Chromium, open one trace and check its link goes to the insurer's PDF at the right page.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations
import os

import json
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

HERE = Path(__file__).resolve().parents[1]
FOLDER = HERE / "out" / "sfcr" / "zurich-insurance-europe-ag"
SFCR = Path(os.environ.get("SFCR_ZIE_PDF", "/nonexistent"))

pytestmark = pytest.mark.skipif(not (SFCR.exists() and (FOLDER / "source.json").exists()),
                                reason="downloaded SFCR or source record not on disk")


def test_page_built_from_the_pdf_opens_a_trace_with_a_link_to_the_source_page(tmp_path: Path, monkeypatch) -> None:
    pytest.importorskip("playwright")
    import sfcr_extract
    import sfcr_measure
    import sfcr_report
    import sfcr_rules
    from playwright.sync_api import sync_playwright

    monkeypatch.chdir(HERE)
    folder = tmp_path / "insurer"
    folder.mkdir()
    for name in ("source.json", "gold.tsv"):
        shutil.copy(FOLDER / name, folder / name)

    sfcr_extract.main([str(SFCR), str(folder / "cells.json")])
    sfcr_rules.main(["sfcr_bindings.yaml", str(folder / "cells.json"), str(folder / "rules.json")])
    sfcr_measure.main([str(folder), "out/eiopa-aps/mapping.tsv"])
    sfcr_report.main([str(folder), str(HERE / "sfcr_bindings.yaml")])

    measurements = json.loads((folder / "measurements.json").read_text())
    assert measurements["go_no_go"] == json.loads((FOLDER / "measurements.json").read_text())["go_no_go"]
    source = json.loads((folder / "source.json").read_text())
    with sync_playwright() as p:
        browser = p.chromium.launch()
        tab = browser.new_page()
        tab.goto((folder / "page.html").resolve().as_uri())
        row = tab.locator("#fig-scr")
        row.locator("summary").click()
        trace = row.locator("dl.trace")
        assert trace.is_visible()
        assert "CapitalRequirement.solvencyCR" in trace.inner_text()
        link = trace.locator("a").first
        assert link.get_attribute("href") == f"{source['page_url']}#page=90"
        assert "1,069,838" in row.inner_text()
        tab.screenshot(path=str(folder / "trace.png"), full_page=False)
        browser.close()
    assert (folder / "page.png").stat().st_size > 0 and (folder / "page.pdf").stat().st_size > 0
