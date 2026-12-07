# ABOUTME: Analyses a WCIO/IAIABC -> Verum mapping run: coverage, collapse, gaps both ways, agreement with prior run.
# ABOUTME: Writes out/report/analysis.json and rows.json for the HTML report.
# SPDX-License-Identifier: Apache-2.0
"""Usage: python report_mapping.py <mapping-framework dir> <run dir> <out dir>"""

from __future__ import annotations

import csv
import glob
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

# The three gaps the September agent run found (RESULTS.md), checked again against v1.210.
KNOWN_GAPS = {
    "Wages and earnings": r"\b(WAGE|WAGES|EARNING|EARNINGS|SALARY|REMUNERATION)\b",
    "Party address and contact": r"\b(ADDRESS|CITY|POSTAL|ZIP|PHONE|TELEPHONE|EMAIL|BIRTH)\b",
    "US jurisdiction and state": r"\b(STATE|JURISDICTION)\b",
}


def confidence_band(value: float) -> str:
    if value >= 0.85:
        return "0.85-1.00"
    if value >= 0.60:
        return "0.60-0.84"
    if value >= 0.30:
        return "0.30-0.59"
    if value > 0.0:
        return "0.01-0.29"
    return "0.00"


def collapse(rows: list[dict[str, str]]) -> dict[str, object]:
    """How many mapped elements land on a target shared with another element."""
    targets = Counter(r["object_label"] for r in rows if r["predicate_id"] != "NONE")
    shared = sum(n for n in targets.values() if n > 1)
    return {
        "distinct_targets": len(targets),
        "rows_sharing_a_target": shared,
        "top_targets": targets.most_common(12),
    }


def known_gap_status(rows: list[dict[str, str]]) -> dict[str, dict[str, object]]:
    out = {}
    for label, pattern in KNOWN_GAPS.items():
        hits = [r for r in rows if re.search(pattern, r["subject_label"].upper())]
        mapped = [r for r in hits if r["predicate_id"] != "NONE"]
        out[label] = {
            "elements": len(hits),
            "mapped": len(mapped),
            "none": len(hits) - len(mapped),
            "targets": Counter(r["object_label"] for r in mapped).most_common(6),
        }
    return out


def _rate(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 3) if denominator else 0.0


def analyse(
    framework: Path, run: Path, verum_entities: list[str]
) -> tuple[dict, list[dict]]:
    with open(run / "mapping.tsv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    comparison = json.loads((run / "comparison.json").read_text())
    n = len(rows)
    mapped = [r for r in rows if r["predicate_id"] != "NONE"]
    none = [r for r in rows if r["predicate_id"] == "NONE"]
    by_table = defaultdict(lambda: Counter())
    for r in rows:
        for table in r["tables"].split(";"):
            by_table[f"{r['standard']}.{table}"][
                "mapped" if r["predicate_id"] != "NONE" else "none"
            ] += 1
    prior = []
    for std in ("wcio", "iaiabc"):
        for path in sorted(glob.glob(str(framework / std / "out" / "*.tsv"))):
            with open(path, encoding="utf-8") as fh:
                prior.extend(csv.DictReader(fh, delimiter="\t"))
    hit_entities = Counter(r["object_label"].split(".")[0] for r in mapped)
    analysis = {
        "elements": n,
        "by_standard": {
            s: {
                "elements": sum(r["standard"] == s for r in rows),
                "mapped": sum(r["standard"] == s for r in mapped),
            }
            for s in ("wcio", "iaiabc")
        },
        "mapped": len(mapped),
        "mapped_rate": _rate(len(mapped), n),
        "predicates": Counter(r["predicate_id"] for r in rows).most_common(),
        "construct_classes": Counter(r["construct_class"] for r in rows).most_common(),
        "none_split": {
            "not_observed": sum(
                r["justification"].startswith("NOT OBSERVED:") for r in none
            ),
            "absent_c5_or_other": sum(
                not r["justification"].startswith("NOT OBSERVED:") for r in none
            ),
        },
        "confidence_bands_mapped": Counter(
            confidence_band(float(r["confidence"])) for r in mapped
        ).most_common(),
        "chosen_rank": Counter(
            "1"
            if r["retrieval_rank"] == "1"
            else "2-5"
            if int(r["retrieval_rank"] or 0) <= 5
            else "6-20"
            if int(r["retrieval_rank"] or 0) <= 20
            else "21+"
            for r in mapped
        ).most_common(),
        "collapse": collapse(rows),
        "prior_run": {
            "elements": len(prior),
            "mapped": sum(r["predicate_id"] != "NONE" for r in prior),
            "collapse": collapse(prior),
        },
        "agreement": comparison,
        "gaps_by_layout": sorted(
            ({"layout": k, **v} for k, v in by_table.items()),
            key=lambda x: -x.get("none", 0),
        ),
        "known_gaps": known_gap_status(rows),
        "target_side": {
            "verum_entities": len(verum_entities),
            "entities_hit": len(hit_entities),
            "top_entities": hit_entities.most_common(15),
        },
    }
    return analysis, rows


def main(framework: Path, run: Path, out_dir: Path) -> None:
    import psycopg

    with psycopg.connect(
        host="localhost",
        port=5432,
        user="postgres",
        password=os.environ["POSTGRES_PASSWORD"],
        dbname="auto_ontology_verum",
    ) as conn:
        entities = [r[0] for r in conn.execute("select name from term")]
    analysis, rows = analyse(framework, run, entities)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "analysis.json").write_text(json.dumps(analysis, indent=1))
    (out_dir / "rows.json").write_text(json.dumps(rows))
    print(
        json.dumps(
            {
                k: analysis[k]
                for k in (
                    "elements",
                    "mapped",
                    "mapped_rate",
                    "predicates",
                    "none_split",
                )
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
