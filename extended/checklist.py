# ABOUTME: The three-question checklist (same extension, same granularity, same code list) on tier-1 rows that the second
# ABOUTME: judge did not see, answered by the API model; exactMatch rows that fail any question are downgraded to relatedMatch.
# SPDX-License-Identifier: Apache-2.0
"""Usage (from nvidia-verum/):

    uv run --project .. --env-file .env python checklist.py <source> [--workers 8]

Rewrites out/<source>/mapping.tsv in place (column checklist_ok).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

SYSTEM = """You check column-to-attribute mappings between an insurance data model and the Verum ontology.
For each mapping answer three questions about the column and the Verum attribute:
same_extension: do they describe the same set of things (not a subset, not a different role or record type)?
same_granularity: the same level of detail (one value, not an aggregate or a part)?
same_code_list: the same allowed values, or both free values (not two different code lists)?
Answer with JSON only: {"answers": [{"key": "<key>", "same_extension": true|false, "same_granularity": true|false,
"same_code_list": true|false, "note": "one short sentence"}]}"""

QUESTIONS = ("same_extension", "same_granularity", "same_code_list")


def needs_check(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return [r for r in rows if r.get("tier") == "T1" and r["predicate_id"] != "NONE" and not r.get("checklist_ok")]


def apply_answers(rows: list[dict[str, str]], answers: dict[str, dict]) -> None:
    by = {r["subject_label"]: r for r in rows}
    for key, a in answers.items():
        r = by.get(key)
        if r is None:
            continue
        ok = all(a.get(q) is True for q in QUESTIONS)
        r["checklist_ok"] = "yes" if ok else "no"
        if not ok and r["predicate_id"] == "skos:exactMatch":
            failed = ", ".join(q for q in QUESTIONS if a.get(q) is not True)
            r["predicate_id"] = "skos:relatedMatch"
            r["justification"] = f"Downgraded from exactMatch: checklist failed on {failed}. {a.get('note', '')} {r['justification']}".strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    from llm_client import Client, UsageLog
    from map_schema import SOURCES, load_tables, verum_targets
    from map_values import SOURCES as VALUE_SOURCES, unit_texts

    values = args.source in VALUE_SOURCES
    source = VALUE_SOURCES[args.source] if values else SOURCES[args.source]
    path = source.out / "mapping.tsv"
    with open(path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    for r in rows:
        r.setdefault("checklist_ok", "")
    if values:
        descriptions = unit_texts(source)
    else:
        with open(source.out / "columns.csv", encoding="utf-8") as fh:
            tables = load_tables(list(csv.DictReader(fh)), source.codes())
        descriptions = {c.key: f"{c.description} (table {t.entity})" for t in tables for c in t.columns}
    term_defs, attrs = verum_targets()
    definitions = {**term_defs, **{a.label: a.description for a in attrs}}
    todo = needs_check(rows)
    batches = [todo[i:i + 25] for i in range(0, len(todo), 25)]
    client = Client(usage=UsageLog(source.out / "llm-usage.jsonl"))

    def one(batch: list[dict[str, str]]) -> dict[str, dict]:
        lines = []
        for r in batch:
            desc = descriptions.get(r["subject_label"], "")
            lines.append(f"key={r['subject_label']} | column: {desc}\n  attribute {r['object_label']}: {definitions.get(r['object_label'], '')} | predicate on record {r['predicate_id']}")
        try:
            reply = client.json(SYSTEM, "\n".join(lines), purpose="checklist")
            return {a["key"]: a for a in reply.get("answers", []) if a.get("key")}
        except Exception as exc:  # noqa: BLE001
            print(f"  ! batch {batch[0]['subject_label']}: {exc}")
            return {}
    answers: dict[str, dict] = {}
    for part in client.map(one, batches, workers=args.workers):
        answers.update(part)
    apply_answers(rows, answers)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    from collections import Counter
    print(f"{args.source}: {len(todo)} tier-1 rows checked, {len(answers)} answered; "
          f"{Counter(r['checklist_ok'] for r in rows if r.get('tier') == 'T1')}; usage {client.usage.totals()}")


if __name__ == "__main__":
    sys.exit(main())
