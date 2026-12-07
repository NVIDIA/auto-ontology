# ABOUTME: Runs the SFCR experiment for one or more insurers from one config file each (out/sfcr/<slug>/source.json):
# ABOUTME: extract, rules, measurements, triangle check, report and page, review items. Same code for every insurer.
# SPDX-License-Identifier: Apache-2.0
"""Usage (from nvidia-verum/):

    uv run --project .. --with pdfplumber --with playwright==1.58.0 python sfcr_batch.py [slug ...]

Without slugs, every folder under out/sfcr/ that has a source.json runs. The config (source.json) holds the insurer
name, the report, page_url (the insurer's own address, used for #page links), pdf_path (the local copy, outside the
repo), sha256 (checked before anything runs), and optional number_format ({"thousands": ".", "decimal": ","}) and unit
("EUR thousands") for reports that do not print numbers or the unit in English. The folder also needs gold.tsv
(hand-keyed) for the measurements; gold-triangle.tsv is optional.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import sfcr_extract as se

HERE = Path(__file__).resolve().parent
SFCR = HERE / "out" / "sfcr"
REQUIRED = ("insurer", "page_url", "pdf_path", "sha256")


def load_config(folder: Path) -> dict:
    config = json.loads((folder / "source.json").read_text())
    missing = [k for k in REQUIRED if not config.get(k)]
    if missing:
        raise ValueError(f"{folder.name}: source.json lacks {', '.join(missing)}")
    digest = hashlib.sha256(Path(config["pdf_path"]).read_bytes()).hexdigest()
    if digest != config["sha256"]:
        raise ValueError(f"{folder.name}: the PDF's sha256 {digest} is not the recorded {config['sha256']}")
    return config


def code_presence(pages_text: list[str], cells: list[dict], needed: dict[str, set[str]] | None = None) -> dict[str, dict]:
    """Per template read: do its pages print row codes (R0010) and column codes? With needed (template -> the column
    codes of its gold cells), every needed column code must be printed; otherwise any column code counts."""
    pages: dict[str, set[int]] = {}
    for c in cells:
        pages.setdefault(c["template"], set()).add(c["page"])
    out = {}
    for t, ps in sorted(pages.items()):
        text = "\n".join(pages_text[p - 1] for p in ps)
        entry = {"row_codes": bool(re.search(r"\bR\d{4}\b", text)), "pages": sorted(ps)}
        if needed and t in needed:
            printed = set(re.findall(r"\bC\d{4}\b", text))
            entry["missing_column_codes"] = sorted(needed[t] - printed)
            entry["column_codes"] = not entry["missing_column_codes"]
        else:
            entry["column_codes"] = bool(re.search(r"\bC\d{4}\b", text))
        out[t] = entry
    return out


def run(folder: Path, bindings: Path) -> None:
    import sfcr_apply_review
    import sfcr_measure
    import sfcr_report
    import sfcr_rules
    import sfcr_triangle

    config = load_config(folder)
    pdf = Path(config["pdf_path"])
    dictionary = json.loads((SFCR / "cells-2.8.2.json").read_text())
    cells = se.extract(pdf, config.get("number_format"), config.get("unit"), se.taxonomy_columns(dictionary),
                       {c["code"] for c in dictionary}, titles=se.template_titles(dictionary))
    (folder / "cells.json").write_text(json.dumps(cells, ensure_ascii=False, indent=1))
    with open(folder / "gold.tsv", encoding="utf-8") as fh:
        needed: dict[str, set[str]] = {}
        for g in csv.DictReader(fh, delimiter="\t"):
            needed.setdefault(g["template"], set()).add(g["col"])
    (folder / "codes.json").write_text(json.dumps(code_presence(se.layout_pages(pdf), cells, needed), indent=1))
    sfcr_rules.main([str(bindings), str(folder / "cells.json"), str(folder / "rules.json")])
    if (folder / "gold-triangle.tsv").exists():
        with open(folder / "gold-triangle.tsv", encoding="utf-8") as fh:
            gold = list(csv.DictReader(fh, delimiter="\t"))
        (folder / "triangle-methods.json").write_text(json.dumps(sfcr_triangle.compare_methods(pdf, gold, fmt=config.get("number_format")), indent=1))
    sfcr_measure.main([str(folder), "out/eiopa-aps/mapping.tsv"])
    sfcr_report.main([str(folder), str(bindings)])
    sfcr_apply_review.main(["export", str(folder)])


def main(argv: list[str]) -> None:
    slugs = argv or sorted(p.parent.name for p in SFCR.glob("*/source.json"))
    for slug in slugs:
        print(f"== {slug}")
        run(SFCR / slug, HERE / "sfcr_bindings.yaml")


if __name__ == "__main__":
    main(sys.argv[1:])
