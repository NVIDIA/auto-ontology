# ABOUTME: Sums up the RF-solvency top-100 run: rule and identity results before and after the patches, per rule, per
# ABOUTME: report and per unhomed cell, from out/rf100-{solo,group}-{before,after}/<slug>/reverse.json.
# SPDX-License-Identifier: Apache-2.0
"""Usage (from nvidia-verum/):

    python3 rf_top100_summary.py ../../ff-top100/run5.json ../../ff-top100/rf

Writes rules.csv, identities.csv, reports.csv, unhomed.csv and slice.json to the output folder. A rule result counts
once per projected row (one report can project several rows of one entity, for example one per line of business).
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = ("before", "after")


def kind_of(result: dict) -> str:
    r = result.get("result", "")
    if r == "fail" and result.get("partial"):
        return "fail (partial inputs)"
    return r


def load(kind: str, run: str, slug: str) -> dict | None:
    path = HERE / "out" / f"rf100-{kind}-{run}" / slug / "reverse.json"
    return json.loads(path.read_text()) if path.exists() else None


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        fields = list(dict.fromkeys(k for r in rows for k in r))   # a report can lack one run
        w = csv.DictWriter(fh, fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def summarise(run_file: Path, out: Path) -> dict:
    reports = [r for r in json.loads(run_file.read_text()) if r.get("status") == "extracted"]
    rules: dict[str, dict[str, Counter]] = defaultdict(lambda: {r: Counter() for r in RUNS})
    entity_of: dict[str, str] = {}
    idents: dict[str, dict[str, Counter]] = defaultdict(lambda: {r: Counter() for r in RUNS})
    ident_text: dict[str, str] = {}
    unhomed: dict[str, dict] = {}
    report_rows = []
    for rep in reports:
        slug, kind = rep["slug"], rep["report_kind"]
        row = {"slug": slug, "insurer": rep["insurer"], "country": rep["country"], "kind": kind, "reader": rep.get("reader", "")}
        for run in RUNS:
            d = load(kind, run, slug)
            if d is None:
                continue
            c = Counter(kind_of(x) for x in d["rules"])
            ci = Counter(x.get("result", "") for x in d["identities"])
            row.update({f"{run}_rule_pass": c["pass"], f"{run}_rule_fail": c["fail"] + c["fail (partial inputs)"],
                        f"{run}_rule_rounding": c["fail (rounding only)"], f"{run}_rule_ill_formed": c["ill-formed"],
                        f"{run}_rule_not_evaluable": c["not evaluable"], f"{run}_rule_not_applicable": c["not applicable"],
                        f"{run}_identity_pass": ci["pass"],
                        f"{run}_identity_fail": ci["fail"],
                        f"{run}_attributes_from_cells": sum(1 for x in d["coverage"] if x["where"] == "QRT cell")})
            for x in d["rules"]:
                rules[x["rule"]][run][kind_of(x)] += 1
                entity_of[x["rule"]] = x.get("entity", "")
            for x in d["identities"]:
                idents[x["id"]][run][x.get("result", "")] += 1
                ident_text[x["id"]] = x.get("plain", "")
            if run == "after":
                for u in d["unhomed"]:
                    if u["home"] == "attribute (pipeline)":
                        continue
                    e = unhomed.setdefault(u["code"], {"code": u["code"], "template": u["template"], "row_label": u["row_label"],
                                                       "col_label": u["col_label"], "home": u["home"], "target": u.get("target", ""),
                                                       "reports": 0})
                    e["reports"] += 1
        report_rows.append(row)

    def counts(c: Counter, prefix: str) -> dict:
        return {f"{prefix}_pass": c["pass"], f"{prefix}_fail": c["fail"] + c["fail (partial inputs)"],
                f"{prefix}_rounding": c["fail (rounding only)"], f"{prefix}_ill_formed": c["ill-formed"],
                f"{prefix}_not_evaluable": c["not evaluable"], f"{prefix}_not_applicable": c["not applicable"],
                f"{prefix}_retired": c["retired"]}

    rule_rows = [{"rule": rid, "entity": entity_of[rid], **counts(v["before"], "before"), **counts(v["after"], "after")}
                 for rid, v in rules.items()]
    rule_rows = [r for r in rule_rows if r["before_pass"] + r["before_fail"] + r["before_rounding"] + r["before_ill_formed"]
                 + r["after_pass"] + r["after_fail"] + r["after_rounding"] + r["after_ill_formed"] + r["after_retired"]
                 + r["before_not_evaluable"] + r["after_not_evaluable"] + r["after_not_applicable"]]
    rule_rows.sort(key=lambda r: (-(r["before_fail"] + r["after_fail"]), r["rule"]))
    ident_rows = [{"identity": iid, "plain": ident_text[iid],
                   **{f"{run}_{k.replace(' ', '_')}": v[run][k] for run in RUNS for k in ("pass", "fail", "not evaluable", "not applicable")}}
                  for iid, v in idents.items()]
    unhomed_rows = sorted(unhomed.values(), key=lambda e: -e["reports"])
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "rules.csv", rule_rows)
    write_csv(out / "identities.csv", ident_rows)
    write_csv(out / "reports.csv", report_rows)
    write_csv(out / "unhomed.csv", unhomed_rows)
    onto = {run: json.loads((HERE / "out" / f"rf100-solo-{run}" / "reverse-ontology.json").read_text()) for run in RUNS}
    totals = {run: {k: sum(r.get(f"{run}_{k}", 0) for r in report_rows)
                    for k in ("rule_pass", "rule_fail", "rule_rounding", "rule_ill_formed", "rule_not_evaluable",
                              "rule_not_applicable", "identity_pass", "identity_fail")} for run in RUNS}
    summary = {"reports": len(report_rows), "solo": sum(r["kind"] == "solo" for r in report_rows),
               "group": sum(r["kind"] == "group" for r in report_rows), "totals": totals,
               "ontology": {run: {k: (len(v) if isinstance(v, list) else v) for k, v in onto[run].items()
                                  if k in ("ill_formed", "vacuous", "retired")} | {"slice": len(onto[run].get("slice", []))}
                            for run in RUNS},
               "unhomed_cells": len(unhomed_rows)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    print(json.dumps(summarise(Path(sys.argv[1]), Path(sys.argv[2])), indent=1))
