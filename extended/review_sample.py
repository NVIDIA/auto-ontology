# ABOUTME: The review sample for the promotion rule: a stratified draw of mappings by tier and source, reviewer packets that
# ABOUTME: show no judge verdict, and the precision per tier and agreement rate computed from two reviewers' answers.
# SPDX-License-Identifier: Apache-2.0
"""Usage (from nvidia-verum/):

    uv run --project .. --env-file .env python review_sample.py export [--seed 1]
    uv run --project .. --env-file .env python review_sample.py score

export writes out/review/sample.tsv (the draw with tiers, for scoring) and out/review/packets/reviewer-NN.json
(what a reviewer sees). Reviewers write out/review/answers/<reviewer>.jsonl with {"id", "answer": correct|wrong|unsure, "note"}.
score reads two answer files and prints precision per tier (low = both correct; high = at least one correct) and agreement.
"""
from __future__ import annotations

import csv
import glob
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

SOURCES = ["policycenter", "omg-pc", "claimcenter", "billingcenter", "contactmanager", "explore", "insurancenow", "socotra", "britecore", "cdm", "oasis", "opin"]
QUOTA = {"T1": 250, "T2": 250, "T3": 250, "T4": 125}
PACKET = 125
OUT = Path("out/review")


def draw(pool: dict[str, list[dict[str, str]]], quota: dict[str, int], seed: int = 1) -> list[dict[str, str]]:
    """Per tier, the quota spread evenly over the sources that have rows of that tier; deterministic for a seed."""
    rnd = random.Random(seed)
    out = []
    for tier, n in quota.items():
        per_source = {s: [dict(r, source=s) for r in rows if r["tier"] == tier] for s, rows in pool.items()}
        per_source = {s: v for s, v in per_source.items() if v}
        for v in per_source.values():
            rnd.shuffle(v)
        taken = 0
        while taken < n and any(per_source.values()):
            for s in sorted(per_source):
                if per_source[s] and taken < n:
                    out.append(per_source[s].pop())
                    taken += 1
    return out


def packet_row(r: dict[str, str], element: str, definition: str) -> dict:
    return {"id": r["subject_label"], "source": r["source"], "column": element, "proposed_attribute": r["object_label"] or "(no attribute: the column has no counterpart in Verum)",
            "definition": definition, "predicate": r["predicate_id"]}


def score(sample: list[dict], a: dict, b: dict) -> dict:
    by_tier: dict[str, list] = defaultdict(list)
    for r in sample:
        by_tier[r["tier"]].append(r["id"])
    out: dict = {}
    for tier, ids in by_tier.items():
        both = sum(a.get(i) == "correct" and b.get(i) == "correct" for i in ids)
        any_wrong = sum(a.get(i) == "wrong" or b.get(i) == "wrong" for i in ids)
        at_least_one = sum(a.get(i) == "correct" or b.get(i) == "correct" for i in ids)
        out[tier] = {"n": len(ids), "correct_both": both, "wrong_any": any_wrong,
                     "precision_low": round(both / len(ids), 4), "precision_high": round(at_least_one / len(ids), 4)}
    ids = [r["id"] for r in sample]
    out["agreement"] = round(sum(a.get(i) == b.get(i) for i in ids) / len(ids), 4) if ids else 0.0
    return out


def export(seed: int) -> None:
    from map_schema import SOURCES as SRC, load_tables, verum_targets

    pool, elements = {}, {}
    for s in SOURCES:
        with open(Path("out") / s / "mapping.tsv", encoding="utf-8") as fh:
            pool[s] = list(csv.DictReader(fh, delimiter="\t"))
        with open(Path("out") / s / "columns.csv", encoding="utf-8") as fh:
            tables = load_tables(list(csv.DictReader(fh)), SRC[s].codes())
        for t in tables:
            for c in t.columns:
                elements[(s, c.key)] = f"{c.key} ({c.kind}, {c.type}). {c.description} [table {t.entity}: {t.description[:160]}]"
    _, attrs = verum_targets()
    definitions = {a.label: a.description for a in attrs}
    sample = draw(pool, QUOTA, seed)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "packets").mkdir(exist_ok=True)
    (OUT / "answers").mkdir(exist_ok=True)
    with open(OUT / "sample.tsv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["id", "source", "tier", "status", "predicate_id", "object_label", "construct_class"])
        for r in sample:
            w.writerow([r["subject_label"], r["source"], r["tier"], r["status"], r["predicate_id"], r["object_label"], r["construct_class"]])
    rnd = random.Random(seed)
    rnd.shuffle(sample)
    for i in range(0, len(sample), PACKET):
        part = [packet_row(r, elements.get((r["source"], r["subject_label"]), r["subject_label"]), definitions.get(r["object_label"], ""))
                for r in sample[i:i + PACKET]]
        (OUT / "packets" / f"reviewer-{i // PACKET + 1:02d}.json").write_text(json.dumps(part, indent=1))
    print(f"{len(sample)} rows in {(len(sample) + PACKET - 1) // PACKET} packets -> {OUT / 'packets'}")


def score_files() -> None:
    with open(OUT / "sample.tsv", encoding="utf-8") as fh:
        sample = list(csv.DictReader(fh, delimiter="\t"))
    answers = {}
    for path in sorted(glob.glob(str(OUT / "answers" / "*.jsonl"))):
        name = Path(path).stem.split("-")[0]
        for line in Path(path).read_text().splitlines():
            if line.strip():
                v = json.loads(line)
                answers.setdefault(name, {})[v["id"]] = v["answer"]
    names = sorted(answers)
    if len(names) < 2:
        raise SystemExit(f"need two reviewers, found {names}")
    result = score(sample, answers[names[0]], answers[names[1]])
    (OUT / "score.json").write_text(json.dumps({"reviewers": names[:2], **result}, indent=1))
    print(json.dumps({"reviewers": names[:2], **result}, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "export":
        export(int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 1)
    else:
        score_files()
