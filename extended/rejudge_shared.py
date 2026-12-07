# ABOUTME: Joint re-judging of many-to-one targets after reconcile: one model call per Verum attribute that more than
# ABOUTME: two source columns map to, with all those columns in the prompt, so near-duplicates are told apart (the N-to-1 shape).
# SPDX-License-Identifier: Apache-2.0
"""Usage (from nvidia-verum/):

    uv run --project .. --env-file .env python rejudge_shared.py <source> [--min 3] [--chunk 60]

Reads and rewrites out/<source>/mapping.tsv in place, adding the column n1_rejudged (kept | changed:<old predicate> | dropped).
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

SYSTEM = """Several columns of one insurance data model were each mapped, one at a time, to the SAME attribute of an
insurance ontology (Verum). Judge them together. For each column decide:
- "keep": the column really holds this attribute with the predicate given;
- "change": the column maps to this attribute but with another SKOS predicate (give it: skos:exactMatch, skos:broadMatch,
  skos:narrowMatch, skos:relatedMatch);
- "drop": the column is a different concept and must not map here.
exactMatch means the same concept, the same granularity and the same code list; it has no target share.
Answer with JSON only: {"columns": [{"key": "<key>", "decision": "keep|change|drop", "predicate": "<only for change>",
"reason": "one sentence specific to this column"}]}"""

PREDICATES = {"skos:exactMatch", "skos:broadMatch", "skos:narrowMatch", "skos:relatedMatch"}


def shared_groups(rows: list[dict[str, str]], min_columns: int = 3) -> dict[str, list[dict[str, str]]]:
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        if r["predicate_id"] != "NONE" and r["object_label"]:
            groups[r["object_label"]].append(r)
    return {t: g for t, g in groups.items() if len(g) >= min_columns}


def chunks(rows: list[dict[str, str]], size: int) -> list[list[dict[str, str]]]:
    return [rows[i:i + size] for i in range(0, len(rows), size)]


def apply_verdict(rows: list[dict[str, str]], verdict: dict) -> None:
    by = {r["subject_label"]: r for r in rows}
    for v in verdict.get("columns", []) or []:
        r = by.get(v.get("key"))
        if r is None:
            continue
        d = v.get("decision")
        reason = str(v.get("reason", "")).replace("\t", " ").replace("\n", " ")
        if d == "change" and v.get("predicate") in PREDICATES and v["predicate"] != r["predicate_id"]:
            r["n1_rejudged"] = f"changed:{r['predicate_id']}"
            r["predicate_id"] = v["predicate"]
            r["justification"] = f"Joint re-judge: {reason} {r['justification']}".strip()
        elif d == "drop":
            r["n1_rejudged"] = "dropped"
            r["predicate_id"], r["object_label"] = "NONE", ""
            r["justification"] = f"Joint re-judge dropped it: {reason} {r['justification']}".strip()
        else:
            r["n1_rejudged"] = "kept"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("--min", type=int, default=3)
    ap.add_argument("--chunk", type=int, default=60)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    from llm_client import Client, UsageLog
    from map_schema import SOURCES, load_tables, verum_targets

    source = SOURCES[args.source]
    path = source.out / "mapping.tsv"
    with open(path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    with open(source.out / "columns.csv", encoding="utf-8") as fh:
        tables = load_tables(list(csv.DictReader(fh)), source.codes())
    columns = {c.key: (c, t) for t in tables for c in t.columns}
    _, attrs = verum_targets()
    definitions = {a.label: a.description for a in attrs}
    client = Client(usage=UsageLog(source.out / "llm-usage.jsonl"))
    for r in rows:
        r.setdefault("n1_rejudged", "")
    groups = shared_groups(rows, args.min)
    jobs = [(target, part) for target, g in groups.items() for part in chunks(g, args.chunk)]

    def one(job: tuple[str, list[dict[str, str]]]) -> int:
        target, part = job
        lines = []
        for r in part:
            c, t = columns.get(r["subject_label"], (None, None))
            desc = f"{c.description} (table {t.entity}: {t.description[:120]})" if c else ""
            lines.append(f"key={r['subject_label']} | current predicate {r['predicate_id']} (confidence {r['confidence']})\n  {desc}")
        user = f"ATTRIBUTE {target}: {definitions.get(target, '')}\n\nCOLUMNS MAPPED TO IT ({len(part)})\n" + "\n".join(lines)
        try:
            apply_verdict(part, client.json(SYSTEM, user, purpose="n1"))
            return 1
        except Exception as exc:  # noqa: BLE001
            print(f"  ! {target}: {exc}")
            return 0
    ok = sum(client.map(one, jobs, workers=args.workers))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    from collections import Counter
    print(f"{args.source}: {len(groups)} shared targets, {len(jobs)} calls ({ok} ok); "
          f"{Counter(r['n1_rejudged'].split(':')[0] for r in rows if r['n1_rejudged'])}; usage {client.usage.totals()}")


if __name__ == "__main__":
    sys.exit(main())
