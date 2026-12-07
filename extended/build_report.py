# ABOUTME: Builds the WCIO/IAIABC -> Verum mapping report page from the run's own output files.
# ABOUTME: Injects analysis, mapping rows, judge-pilot scores and a UI screenshot into report/template.html.
# SPDX-License-Identifier: Apache-2.0
"""Usage: python build_report.py <screenshot.png> > out/report/index.html"""

from __future__ import annotations

import base64
import csv
import json
import sys
from collections import Counter
from pathlib import Path


def pilot_scores() -> list[dict]:
    """Per judge model: exact share, NONE share, agreement with both annotators (pilot 2)."""
    out = []
    for folder, label in (
        ("pilot2-lightning", "Nemotron 3.5 Lightning (tool default)"),
        ("pilot2-super", "Nemotron 3 Super 120B"),
        ("pilot2-sonnet", "Claude Sonnet 5.5, paid API"),
        ("agents-pilot", "Claude Sonnet, Claude Code sub-agents"),
    ):
        run = Path(f"out/{folder}")
        with open(run / "mapping.tsv", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh, delimiter="\t"))
        comparison = json.loads((run / "comparison.json").read_text())
        predicates = Counter(r["predicate_id"] for r in rows)
        mapped_conf = [
            float(r["confidence"]) for r in rows if r["predicate_id"] != "NONE"
        ]
        scores = {}
        for who in ("annotator-A", "annotator-B"):
            c = comparison[who]
            both = max(1, c.get("both_mapped", 0))
            scores[who] = {
                "mapped_or_none": c["same_mapped_or_none"] / c["both"],
                "same_target": c.get("same_target", 0) / both,
                "same_entity": c.get("same_entity", 0) / both,
            }
        out.append(
            {
                "label": label,
                "exact": predicates["skos:exactMatch"] / len(rows),
                "none": predicates["NONE"] / len(rows),
                "mean_conf": sum(mapped_conf) / max(1, len(mapped_conf)),
                "scores": scores,
            }
        )
    return out


def main(screenshot: Path) -> None:
    data = {
        "analysis": json.loads(Path("out/report/analysis.json").read_text()),
        "rows": json.loads(Path("out/report/rows.json").read_text()),
        "pilot": pilot_scores(),
    }
    image = (
        "data:image/png;base64," + base64.b64encode(screenshot.read_bytes()).decode()
    )
    template = Path("report/template.html").read_text()
    page = template.replace("__DATA__", json.dumps(data).replace("</", "<\\/")).replace(
        "__SCREENSHOT__", image
    )
    sys.stdout.write(page)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
