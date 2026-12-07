# ABOUTME: Builds the data files of the FF-solvency top-100 dashboard from the run outputs: one row per insurer, the gold
# ABOUTME: comparison, the group-module mapping of Method A against Method B, and each rule's results across reports.
# SPDX-License-Identifier: Apache-2.0
"""Usage (from nvidia-verum/):

    python3 ff_top100_report.py <ff-top100 dir> <run.json> <out dir>

Reads <ff-top100>/roster.tsv, fetch-status.json, found/*.json, annex/*.json, gold-comparison.json, the run file, and
out/sfcr/<slug>/rules.json and out/eiopa-apg/mapping.tsv. Writes reports.csv, gold.csv, apg_mapping.csv and rules.csv.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SFCR = HERE / "out" / "sfcr"
KEPT = {"machine-agreed", "judge-confirmed"}
ANNEX_FORM = {"annex-as-images": "annex as images", "annex-no-codes": "annex without codes",
              "annex-not-in-pdf": "separate QRT file", "pdf-found": "annex not checked", "not-found": "not downloaded"}


def _load_list(folder: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for f in sorted(folder.glob("batch-*.json")):
        if ".input." in f.name:
            continue
        for row in json.loads(f.read_text()):
            out[row["slug"]] = row
    return out


def report_rows(base: Path, run: list[dict]) -> list[dict]:
    roster = list(csv.DictReader((base / "roster.tsv").open(), delimiter="\t"))
    status = {r["slug"]: r for r in json.loads((base / "fetch-status.json").read_text())}
    annex = _load_list(base / "annex")
    runs = {r["slug"]: r for r in run}
    rows = []
    for r in roster:
        slug = r["slug"]
        st, ran, ax = status.get(slug, {}), runs.get(slug), annex.get(slug, {})
        downloaded = (SFCR / slug / "source.json").exists()
        config = json.loads((SFCR / slug / "source.json").read_text()) if downloaded else {}
        if ran:
            form = {"workbook": "separate XLSX file", "ocr": "annex as images (OCR)", "labels": "annex without codes (labels)",
                    "decoded text": "annex in a broken font (decoded)"}.get(ran.get("reader"),
                    "separate QRT file" if config.get("annex_pdf_path") else "annex in text")
        elif downloaded:
            form = ANNEX_FORM.get(ax.get("finding"), "no annex found")
            if ax.get("finding") == "annex-not-in-pdf":
                form = ("separate XLSX file" if ax.get("annex_format") == "xlsx" else
                        "separate file without codes" if ax.get("annex_url") else "separate file not found")
        else:
            form = "not downloaded"
        rules = (ran or {}).get("rules", {})
        links = (ran or {}).get("links", {})
        rows.append({
            "rank": int(r["rank"]), "insurer": r["insurer"], "country": r["country"], "scope": r["scope"],
            "report_kind": (ran or {}).get("report_kind", ""), "language": st.get("language") or "",
            "downloaded": "yes" if downloaded else "no", "annex": form,
            "pages": config.get("pages", ""),
            "number_format": {"": "", ",": "1,234.5", ".": "1.234,5", "space": "1 234,5", "nbsp": "1 234,5"}.get(
                (ran or {}).get("number_format", st.get("number_format") or ""), ""),
            "unit": (ran or {}).get("unit", ""),
            "cells": (ran or {}).get("cells", ""),
            "reader": (ran or {}).get("reader", ""),
            "reader_agreement": round(100 * ran["agreed_share"], 1) if ran and ran.get("agreed_share") is not None else "",
            "link_rate": round(100 * links["rate"], 1) if ran and links.get("rate") is not None else "",
            "cells_linked_to_attribute": links.get("linked_to_attribute", "") if ran else "",
            "rules_pass": rules.get("pass", 0) if ran else "", "rules_fail": rules.get("fail", 0) if ran else "",
            "rules_rounding_only": rules.get("fail (rounding only)", 0) if ran else "",
            "rules_not_evaluated": rules.get("not evaluated", 0) if ran else "",
            "note": (ax.get("note") or ("" if st.get("note") == "source.json exists" else st.get("note")) or "")[:240],
        })
    return rows


def _rule_counts(run: list[dict], name: str) -> tuple[dict[str, Counter], dict[str, Counter]]:
    per: dict[str, Counter] = defaultdict(Counter)
    reasons: dict[str, Counter] = defaultdict(Counter)
    for r in run:
        path = SFCR / r["slug"] / name
        if not path.exists():
            continue
        for rule in json.loads(path.read_text()):
            per[rule["id"]][rule["result"]] += 1
            for row in rule.get("rows", []):
                for m in row.get("missing") or []:
                    reasons[rule["id"]][m] += 1
    return per, reasons


def rule_rows(run: list[dict]) -> list[dict]:
    """Per rule on the pinned ontology, and on the patched copy (rules-patched.json) where that run exists."""
    per, reasons = _rule_counts(run, "rules.json")
    after, _ = _rule_counts(run, "rules-patched.json")
    return [{"rule": rid, "pass": c["pass"], "fail": c["fail"], "rounding_only": c["fail (rounding only)"],
             "ill_formed": c["ill-formed"], "not_evaluated": c["not evaluated"],
             "missing_inputs": ", ".join(f"{k} ({v})" for k, v in reasons[rid].most_common(4)),
             "patched_pass": after[rid]["pass"] if after else "", "patched_fail": after[rid]["fail"] if after else "",
             "patched_not_evaluated": after[rid]["not evaluated"] if after else ""}
            for rid, c in sorted(per.items())]


def apg_rows(mapping: Path) -> list[dict]:
    out = []
    for r in csv.DictReader(mapping.open(), delimiter="\t"):
        target = r["object_label"] if r.get("status") in KEPT else ""
        out.append({"cell": r["subject_id"], "template": r["subject_id"].split("/")[0],
                    "agreement": r["agreement"], "pass_a_target": r.get("a_target", ""), "pass_b_target": r.get("b_target", ""),
                    "final_target": target, "predicate": r["predicate_id"] if target else "", "status": r.get("status", ""),
                    "level": "attribute" if "." in target else "entity" if target else "none"})
    return out


def gold_rows(base: Path, reports: list[dict]) -> list[dict]:
    comp = json.loads((base / "gold-comparison.json").read_text())
    names = {r["insurer"]: r for r in reports}
    roster = {r["slug"]: r for r in csv.DictReader((base / "roster.tsv").open(), delimiter="\t")}
    out = []
    for slug, g in comp.items():
        cause = Counter(m["status"] for m in g["misses"]).most_common(1)
        out.append({"insurer": roster[slug]["insurer"], "country": roster[slug]["country"], "gold_cells": g["gold"],
                    "exact": g["exact"], "accuracy": round(100 * g["rate"], 1),
                    "main_miss": cause[0][0] if cause else "", "templates_missed": ", ".join(
                        f"{k} ({v})" for k, v in Counter(m["code"].split("/")[0] for m in g["misses"]).most_common(3))})
    return sorted(out, key=lambda r: -r["accuracy"])


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main(argv: list[str]) -> None:
    base, run_path, out = Path(argv[0]), Path(argv[1]), Path(argv[2])
    out.mkdir(parents=True, exist_ok=True)
    run = json.loads(run_path.read_text())
    reports = report_rows(base, run)
    write_csv(out / "reports.csv", reports)
    write_csv(out / "gold.csv", gold_rows(base, reports))
    write_csv(out / "apg_mapping.csv", apg_rows(HERE / "out" / "eiopa-apg" / "mapping.tsv"))
    write_csv(out / "rules.csv", rule_rows(run))
    print("written", sorted(p.name for p in out.glob("*.csv")), Counter(r["annex"] for r in reports))


if __name__ == "__main__":
    main(sys.argv[1:])
