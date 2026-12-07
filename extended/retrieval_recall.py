# ABOUTME: Measures pass-B retrieval on a known-hard set: the baseline rows whose Sonnet judge found the target only by
# ABOUTME: searching the full target list. Reports how many of those targets the new BM25 shortlist now contains (recall@k).
# SPDX-License-Identifier: Apache-2.0
"""Usage (from nvidia-verum/):

    uv run --project .. --env-file .env python retrieval_recall.py <source> [<source> ...]

Judge-independent: it only asks whether the accepted baseline target is in the new per-column shortlist.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

from map_schema import (BM25, PER_COLUMN, SECOND_CHANCE, SOURCES, VERUM_ENRICHED, column_query, enriched_text,
                        load_enriched, load_tables, verum_targets)


def hard_set(rows: list[dict[str, str]]) -> dict[str, str]:
    return {r["subject_label"]: r["object_label"] for r in rows
            if r["predicate_id"] != "NONE" and "targets.csv" in r.get("evidence", "")}


def recall_at(hard: dict[str, str], shortlists: dict[str, list[str]], k: int) -> tuple[int, int]:
    hit = sum(1 for key, target in hard.items() if target in shortlists.get(key, [])[:k])
    return hit, len(hard)


def measure(name: str, enriched_on: bool = True) -> dict[str, tuple[int, int]]:
    source = SOURCES[name]
    base = source.out / "baseline-2026-11-19" / "pass-b" / "mapping.tsv"
    with open(base, encoding="utf-8") as fh:
        hard = hard_set(list(csv.DictReader(fh, delimiter="\t")))
    with open(source.out / "columns.csv", encoding="utf-8") as fh:
        tables = load_tables(list(csv.DictReader(fh)), source.codes())
    _, attrs = verum_targets()
    verum = load_enriched(VERUM_ENRICHED) if enriched_on else {}
    cols = load_enriched(source.out / "columns-enriched.json") if enriched_on else {}
    index = BM25([enriched_text(a.label, f"{a.term} {a.attribute} {a.description[:200]}", verum) for a in attrs])
    width = PER_COLUMN + SECOND_CHANCE
    shortlists = {}
    for t in tables:
        for c in t.columns:
            if c.key in hard:
                shortlists[c.key] = [attrs[i].label for i, _ in index.rank(column_query(c, cols), width)]
    return {f"@{k}": recall_at(hard, shortlists, k) for k in (PER_COLUMN, width)}


if __name__ == "__main__":
    for name in sys.argv[1:]:
        plain, rich = measure(name, False), measure(name, True)
        n = next(iter(plain.values()))[1]
        print(f"{name:16s} hard set {n:4d} | plain text: " + ", ".join(f"{k} {h}/{n}" for k, (h, _) in plain.items())
              + " | enriched: " + ", ".join(f"{k} {h}/{n}" for k, (h, _) in rich.items()))
