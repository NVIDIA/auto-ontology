# ABOUTME: Cross-source statistics over the reconciled mapping TSVs: mapped shares, agreement, predicates, confidence bands,
# ABOUTME: promotion tiers from the two passes, and targets that recur across sources. Writes out/programme-stats.json.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"

# Reconciled runs with pass-a / pass-b folders. Values runs map typelists and product-model patterns, not columns.
SOURCES = {
    "policycenter": "schema", "omg-pc": "schema", "claimcenter": "schema", "billingcenter": "schema",
    "contactmanager": "schema", "explore": "schema", "insurancenow": "schema", "socotra": "schema", "britecore": "schema", "cdm": "schema", "oasis": "schema", "opin": "schema",
    "policycenter-values": "values", "claimcenter-values": "values", "eiopa": "values",
}
TIER_THRESHOLD = 0.70


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def mapped(row: dict[str, str]) -> bool:
    """A row that still proposes a target after reconcile, the joint re-judge and the second judge."""
    return row["predicate_id"] != "NONE" and bool(row["object_label"])


def band(conf: str) -> str:
    c = float(conf or 0)
    return ">=0.85" if c >= 0.85 else "0.60-0.84" if c >= 0.60 else "<0.60"


def summarize(rows: list[dict[str, str]]) -> dict:
    hits = [r for r in rows if mapped(r)]
    return {
        "columns": len(rows),
        "mapped": len(hits),
        "agreement": dict(Counter(r["agreement"] for r in rows)),
        "predicates": dict(Counter(r["predicate_id"] for r in hits)),
        "bands": {k: v for k, v in Counter(band(r["confidence"]) for r in hits).items()},
        "construct_classes": dict(Counter(r["construct_class"] for r in rows if r["construct_class"])),
        "b_rescued_by_full_list": sum("targets.csv" in r.get("evidence", "") for r in hits),
    }


def term_of(target: str) -> str:
    return target.split(".")[0]


def tiers(rows: list[dict[str, str]], pass_a: list[dict[str, str]], pass_b: list[dict[str, str]],
          threshold: float = TIER_THRESHOLD) -> dict[str, str]:
    """T1: both passes same target and predicate, both at or above threshold. T2: same target, or same term.
    T3: one pass only or different terms. T4: neither pass found a target."""
    a = {r["subject_id"]: r for r in pass_a if r["object_label"]}
    b = {r["subject_id"]: r for r in pass_b if r["object_label"]}
    out: dict[str, str] = {}
    for r in rows:
        ra, rb = a.get(r["subject_id"]), b.get(r["subject_id"])
        if not ra and not rb:
            out[r["subject_id"]] = "T4"
        elif not ra or not rb:
            out[r["subject_id"]] = "T3"
        elif ra["object_label"] == rb["object_label"] and ra["predicate_id"] == rb["predicate_id"] \
                and min(float(ra["confidence"]), float(rb["confidence"])) >= threshold:
            out[r["subject_id"]] = "T1"
        elif term_of(ra["object_label"]) == term_of(rb["object_label"]):
            out[r["subject_id"]] = "T2"
        else:
            out[r["subject_id"]] = "T3"
    return out


def tier_counts(t: dict[str, str]) -> dict[str, int]:
    return dict(Counter(t.values()))


def recurrence(by_source: dict[str, list[dict[str, str]]]) -> dict[str, dict[str, int]]:
    """Per target attribute agreed by both passes: how many sources and how many columns land on it."""
    sources: dict[str, set[str]] = defaultdict(set)
    columns: Counter = Counter()
    for name, rows in by_source.items():
        for r in rows:
            if r["agreement"] == "agree-target":
                sources[r["object_label"]].add(name)
                columns[r["object_label"]] += 1
    return {t: {"sources": len(s), "columns": columns[t]} for t, s in sources.items()}


def shared_targets(rows: list[dict[str, str]]) -> dict[str, int]:
    """n:1 collapse within one source: distinct targets and how many mapped columns share a target with another."""
    hits = Counter(r["object_label"] for r in rows if mapped(r))
    return {"targets": len(hits), "columns_sharing": sum(n for n in hits.values() if n > 1)}


def compare_runs(old: list[dict[str, str]], new: list[dict[str, str]]) -> dict[str, int]:
    """One source, two runs: how the mapped sets and their targets overlap, column by column."""
    o = {r["subject_label"]: r for r in old}
    n = {r["subject_label"]: r for r in new}
    om = {k for k, r in o.items() if mapped(r)}
    nm = {k for k, r in n.items() if mapped(r)}
    both = om & nm
    return {
        "columns": len(set(o) | set(n)), "mapped_old": len(om), "mapped_new": len(nm), "both_mapped": len(both),
        "same_target": sum(o[k]["object_label"] == n[k]["object_label"] for k in both),
        "new_only": len(nm - om), "old_only": len(om - nm),
        "agreed_old": sum(r["agreement"] == "agree-target" for r in old),
        "agreed_new": sum(r["agreement"] == "agree-target" for r in new),
    }


BASELINE = "baseline-2026-11-19"


def main() -> None:
    by_source = {name: read_tsv(OUT / name / "mapping.tsv") for name in SOURCES}
    result: dict = {"sources": {}, "recurrence": {}}
    for name, rows in by_source.items():
        s = summarize(rows)
        s["kind"] = SOURCES[name]
        s["shared"] = shared_targets(rows)
        pa, pb = OUT / name / "pass-a" / "mapping.tsv", OUT / name / "pass-b" / "mapping.tsv"
        if pa.exists() and pb.exists():
            t = tiers(rows, read_tsv(pa), read_tsv(pb))
            s["tiers"] = tier_counts(t)
            s["tiers_at_0.85"] = tier_counts(tiers(rows, read_tsv(pa), read_tsv(pb), threshold=0.85))
        base = OUT / name / BASELINE / "mapping.tsv"
        if base.exists():
            s["versus_baseline"] = compare_runs(read_tsv(base), rows)
        result["sources"][name] = s
    rec = recurrence({n: r for n, r in by_source.items() if SOURCES[n] == "schema"})
    result["recurrence"] = {
        "targets_agreed": len(rec),
        "in_2_plus_sources": sum(v["sources"] >= 2 for v in rec.values()),
        "in_3_plus_sources": sum(v["sources"] >= 3 for v in rec.values()),
        "top": sorted(rec.items(), key=lambda kv: (-kv[1]["sources"], -kv[1]["columns"]))[:40],
    }
    (OUT / "programme-stats.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    for name, s in result["sources"].items():
        ex = s["predicates"].get("skos:exactMatch", 0)
        print(f"{name:20s} cols {s['columns']:5d} mapped {s['mapped']:5d} agree {s['agreement'].get('agree-target', 0):5d} "
              f"exact {ex:4d} tiers {s.get('tiers', {})}" + (f" vs baseline {s['versus_baseline']}" if "versus_baseline" in s else ""))
    print("recurrence", {k: v for k, v in result["recurrence"].items() if k != "top"})


if __name__ == "__main__":
    main()
