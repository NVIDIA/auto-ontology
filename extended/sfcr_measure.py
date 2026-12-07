# ABOUTME: Go / no-go numbers for one SFCR: extraction accuracy on the hand-keyed gold set, link coverage of the gold
# ABOUTME: cells (metric-level EIOPA mapping and cell-level pipeline mapping), and rules run, against the plan's thresholds.
# SPDX-License-Identifier: Apache-2.0
"""Usage (from nvidia-verum/):

    python3 sfcr_measure.py out/sfcr/<slug>  [out/eiopa-aps/mapping.tsv]

Reads gold.tsv, cells.json and rules.json from the insurer folder, out/sfcr/cells-2.8.2.json, out/eiopa/mapping.tsv
and out/eiopa-aps/units.json; writes measurements.json in the insurer folder.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

from extend_verum import select
from sfcr_cells import metric_links
from sfcr_extract import compare_gold

THRESHOLDS = {"codes_printed": True, "extraction_rate": 0.99, "link_rate": 0.70, "rules_run": 6}
DROPPED = {"flagged", "gap"}


def _code(g: dict[str, str]) -> str:
    return f"{g['template']}/{g['row']}/{g['col']}"


def metric_coverage(gold: list[dict], dictionary: list[dict], links: dict[str, dict]) -> dict:
    by_code = {c["code"]: c for c in dictionary}
    data = [_code(g) for g in gold if _code(g) in by_code]
    linked = sum(1 for code in data if by_code[code]["metric"] in links)
    return {"gold_cells": len(gold), "data_cells": len(data),
            "not_data_cells": [_code(g) for g in gold if _code(g) not in by_code], "linked": linked,
            "rate": linked / len(data) if data else 0.0}


def cell_coverage(gold: list[dict], units: list[dict], rows: list[dict]) -> dict:
    unit_of = {cell: u["source_id"] for u in units for cell in u["cells"]}
    row_of = {r["subject_id"]: r for r in rows}
    data = [_code(g) for g in gold if _code(g) in unit_of]
    linked = [row_of[unit_of[c]] for c in data
              if unit_of[c] in row_of and row_of[unit_of[c]]["object_label"] and row_of[unit_of[c]].get("status", "") not in DROPPED]
    return {"data_cells": len(data), "linked": len(linked), "rate": len(linked) / len(data) if data else 0.0,
            "by_tier": dict(Counter(r.get("tier", "") or "no tier" for r in linked)),
            "by_predicate": dict(Counter(r["predicate_id"] for r in linked)),
            "by_status": dict(Counter(r.get("status", "") or "no status" for r in linked)),
            "high_confidence": len(select(linked))}


def codes_printed(codes: dict | None, gold: list[dict]) -> bool:
    """True when every template of the gold set prints its row codes and its column codes (codes.json from the batch)."""
    if codes is None:
        return True
    templates = {g["template"] for g in gold}
    return all(codes.get(t, {}).get("row_codes") and codes.get(t, {}).get("column_codes") for t in templates)


def decide(numbers: dict) -> dict:
    failed = [k for k, t in THRESHOLDS.items()
              if (numbers[k] is not t if isinstance(t, bool) else numbers[k] < t)]
    return {"decision": "no-go" if failed else "go", "failed": failed, "thresholds": THRESHOLDS}


def _tsv(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def main(argv: list[str]) -> None:
    folder = Path(argv[0])
    gold = _tsv(folder / "gold.tsv")
    cells = json.loads((folder / "cells.json").read_text())
    rules = json.loads((folder / "rules.json").read_text())
    dictionary = json.loads(Path("out/sfcr/cells-2.8.2.json").read_text())
    extraction = compare_gold(gold, cells)
    metric = metric_coverage(gold, dictionary, metric_links(_tsv(Path("out/eiopa/mapping.tsv"))))
    out = {"extraction": extraction, "link_metric_level": metric,
           "rules": {r["id"]: r["result"] for r in rules},
           "rules_run": sum(1 for r in rules if r["result"] in ("pass", "fail"))}
    link_rate = metric["rate"]
    if len(argv) > 1 and Path(argv[1]).exists():
        out["link_cell_level"] = cell_coverage(gold, json.loads(Path("out/eiopa-aps/units.json").read_text()), _tsv(Path(argv[1])))
        link_rate = out["link_cell_level"]["rate"]
    codes = json.loads((folder / "codes.json").read_text()) if (folder / "codes.json").exists() else None
    out["codes"] = codes
    numbers = {"codes_printed": bool(cells) and codes_printed(codes, gold), "extraction_rate": extraction["rate"], "link_rate": link_rate,
               "rules_run": out["rules_run"]}
    out["numbers"] = numbers
    out["go_no_go"] = decide(numbers)
    (folder / "measurements.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"numbers": numbers, **out["go_no_go"]}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
