# ABOUTME: Second judge for the uncertain tiers (T2, T3): exports packets for Claude sub-agents with pass identity hidden
# ABOUTME: and candidates shuffled, then merges their structured verdicts and writes tier and status onto every row.
# SPDX-License-Identifier: Apache-2.0
"""Usage (from nvidia-verum/):

    uv run --project .. --env-file .env python second_judge.py <source> export [--size 160] [--seed 1]
    uv run --project .. --env-file .env python second_judge.py <source> merge

export writes out/<source>/second-judge/packets/slice-NN.json and rules.txt; judges write
out/<source>/second-judge/decisions/*.jsonl ({key, verdict, predicate, target, checklist, confidence, justification}).
merge rewrites out/<source>/mapping.tsv with the columns tier, status and second_judge.
"""
from __future__ import annotations

import csv
import glob
import json
import random
import sys
from pathlib import Path

RULES = """You are the second judge of column-to-attribute mappings between an insurance data model and the Verum ontology.
Two independent passes mapped each column below; their choices are shown as candidates in random order, without saying
which pass chose what. Decide for each column:
- "accept": the first-listed current mapping (marked current=true) is right as it stands;
- "change-predicate": the target is right, the SKOS predicate is wrong (give the predicate);
- "change-target": another candidate is the right target (give target and predicate);
- "reject": no candidate is right; the column has no attribute in Verum.
Answer the checklist for the chosen target: same_extension (same set of things), same_granularity (same level of
detail), same_code_list (same allowed values, or not coded). exactMatch requires all three true. Predicate direction: skos:broadMatch means the Verum attribute is broader
than the source column; skos:narrowMatch means the Verum attribute is narrower than the column. There is no target
share for any predicate. Confidence = your honest belief the verdict survives expert review (0 to 1).
Write one line of JSON per column to the decisions file named in your task:
{"key": "...", "verdict": "accept|change-predicate|change-target|reject", "target": "<label or null>",
 "predicate": "<skos predicate or null>", "checklist": {"same_extension": bool, "same_granularity": bool, "same_code_list": bool},
 "confidence": 0.0-1.0, "justification": "one sentence specific to this column"}
Give a column-specific justification also for reject."""

UNCERTAIN = ("T2", "T3")

VALUE_NOTE = """The rows below are value-level units (code lists, metrics, measure groups and reporting templates), not columns.
A target that is a Verum attribute (Term.attribute) means the unit's codes are that attribute's values; a target that is a
Term alone means the unit is one kind or instance of that term. Judge the unit as a whole.
"""


def rules_for(values: bool) -> str:
    return (VALUE_NOTE + RULES.replace("column", "unit")) if values else RULES


def build_packets(rows: list[dict[str, str]], tiers: dict[str, str], passes: dict[str, dict[str, dict]],
                  definitions: dict[str, str], recurrence: dict[str, int], elements: dict[str, str],
                  seed: int, size: int) -> list[dict]:
    items = []
    rnd = random.Random(seed)
    for r in rows:
        key = r["subject_label"]
        if tiers.get(r["subject_id"]) not in UNCERTAIN:
            continue
        cands = []
        for p in ("a", "b"):
            target = r.get(f"{p}_target", "")
            if not target:
                continue
            pr = passes[p].get(key, {})
            cands.append({"label": target, "definition": definitions.get(target, "")[:240], "predicate": pr.get("predicate_id", ""),
                          "confidence": pr.get("confidence", ""), "reason": pr.get("justification", "")[:300],
                          "recurrence": recurrence.get(target, 0), "current": target == r["object_label"]})
        if not cands:
            continue
        rnd.shuffle(cands)
        items.append({"key": key, "tier": tiers[r["subject_id"]], "element": elements.get(key, key), "current_predicate": r["predicate_id"],
                      "construct_class": r.get("construct_class", ""), "candidates": cands})
    return [{"rows": items[i:i + size]} for i in range(0, len(items), size)]


def read_packets(folder: Path) -> dict[str, set[str]]:
    """Key -> candidate labels of the packets written by the previous export."""
    out = {}
    for path in sorted(glob.glob(str(folder / "packets" / "slice-*.json"))):
        for r in json.loads(Path(path).read_text())["rows"]:
            out[r["key"]] = {c["label"] for c in r["candidates"]}
    return out


def read_verdicts(folder: Path) -> dict[str, dict]:
    verdicts = {}
    for path in sorted(glob.glob(str(folder / "decisions" / "*.jsonl"))):
        for line in Path(path).read_text().splitlines():
            if line.strip():
                v = json.loads(line)
                verdicts[v["key"]] = v
    return verdicts


def keep_unchanged_verdicts(packets: list[dict], previous: dict[str, set[str]], verdicts: dict[str, dict]
                            ) -> tuple[list[dict], dict[str, dict]]:
    """Rows whose candidate labels did not change since the last export keep their verdict and leave the packets."""
    kept = {}
    rows = []
    for p in packets:
        for r in p["rows"]:
            labels = {c["label"] for c in r["candidates"]}
            if r["key"] in verdicts and previous.get(r["key"]) == labels:
                kept[r["key"]] = verdicts[r["key"]]
            else:
                rows.append(r)
    size = max((len(p["rows"]) for p in packets), default=160)
    return [{"rows": rows[i:i + size]} for i in range(0, len(rows), size)], kept


def merge(rows: list[dict[str, str]], tiers: dict[str, str], verdicts: dict[str, dict]) -> None:
    for r in rows:
        key = r["subject_label"]
        tier = tiers.get(r["subject_id"], "T4")   # tiers are keyed by the source field id
        r["tier"] = tier
        v = verdicts.get(key)
        r["second_judge"] = v["verdict"] if v else ""
        cl = (v or {}).get("checklist") or {}
        r["checklist_ok"] = "yes" if cl and all(cl.get(k) is True for k in ("same_extension", "same_granularity", "same_code_list")) \
            else ("no" if cl else "")
        if tier == "T4" or r["predicate_id"] == "NONE" and not v:
            r["status"] = "gap"
            continue
        if tier == "T1":
            r["status"] = "machine-agreed"
            continue
        if not v:
            r["status"] = "unreviewed"
            continue
        why = str(v.get("justification", "")).replace("\t", " ").replace("\n", " ")
        if v.get("predicate") and "closeMatch" in v["predicate"]:   # not one of the four predicates in use here
            v["predicate"] = "skos:relatedMatch"
        if v["verdict"] == "reject":
            r["status"], r["predicate_id"], r["object_label"] = "flagged", "NONE", ""
            r["justification"] = f"Second judge rejected: {why} {r['justification']}".strip()
        else:
            if v["verdict"] == "change-target" and v.get("target"):
                r["object_label"] = v["target"]
            if v["verdict"] in ("change-target", "change-predicate") and v.get("predicate"):
                r["predicate_id"] = v["predicate"]
            r["status"] = "judge-confirmed"
            r["justification"] = f"Second judge ({v['verdict']}): {why} {r['justification']}".strip()


def _read_rows(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def _tiers(source) -> dict[str, str]:
    from programme_stats import tiers

    rows = _read_rows(source.out / "mapping.tsv")
    return tiers(rows, _read_rows(source.out / "pass-a" / "mapping.tsv"), _read_rows(source.out / "pass-b" / "mapping.tsv"))


def main() -> None:
    from map_schema import SOURCES, load_tables, verum_targets
    from map_values import SOURCES as VALUE_SOURCES, unit_texts
    from programme_stats import SOURCES as ALL, recurrence

    name, command = sys.argv[1], sys.argv[2]
    values = name in VALUE_SOURCES
    source = VALUE_SOURCES[name] if values else SOURCES[name]
    folder = source.out / "second-judge"
    rows = _read_rows(source.out / "mapping.tsv")
    tiers = _tiers(source)
    if command == "export":
        size = int(sys.argv[sys.argv.index("--size") + 1]) if "--size" in sys.argv else 160
        seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 1
        passes = {p: {r["subject_label"]: r for r in _read_rows(source.out / f"pass-{p}" / "mapping.tsv")} for p in "ab"}
        term_defs, attrs = verum_targets()
        definitions = {**term_defs, **{a.label: a.description for a in attrs}}
        rec = recurrence({n: _read_rows(Path("out") / n / "mapping.tsv") for n, k in ALL.items()
                          if k == "schema" and (Path("out") / n / "mapping.tsv").exists()})
        recur = {t: v["sources"] for t, v in rec.items()}
        if values:
            elements = unit_texts(source)
        else:
            with open(source.out / "columns.csv", encoding="utf-8") as fh:
                tables = load_tables(list(csv.DictReader(fh)), source.codes())
            elements = {c.key: f"{c.key} ({c.kind}, {c.type}). {c.description} [table {t.entity}: {t.description[:160]}]"
                        for t in tables for c in t.columns}
        packets = build_packets(rows, tiers, passes, definitions, recur, elements, seed, size)
        (folder / "packets").mkdir(parents=True, exist_ok=True)
        (folder / "decisions").mkdir(exist_ok=True)
        packets, kept = keep_unchanged_verdicts(packets, read_packets(folder), read_verdicts(folder))
        for old in glob.glob(str(folder / "decisions" / "*.jsonl")):
            Path(old).unlink()
        if kept:
            (folder / "decisions" / "kept.jsonl").write_text("".join(json.dumps(v) + "\n" for v in kept.values()))
        print(f"{name}: {len(kept)} verdicts kept from the previous export")
        for old in glob.glob(str(folder / "packets" / "slice-*.json")):
            Path(old).unlink()
        for i, p in enumerate(packets, 1):
            (folder / "packets" / f"slice-{i:02d}.json").write_text(json.dumps(p, indent=1))
        (folder / "rules.txt").write_text(rules_for(values))
        print(f"{name}: {sum(len(p['rows']) for p in packets)} uncertain rows in {len(packets)} packets -> {folder / 'packets'}")
    elif command == "merge":
        verdicts = read_verdicts(folder)
        merge(rows, tiers, verdicts)
        with open(source.out / "mapping.tsv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, list(rows[0]), delimiter="\t")
            w.writeheader()
            w.writerows(rows)
        from collections import Counter
        print(f"{name}: {len(verdicts)} verdicts merged; status {Counter(r['status'] for r in rows).most_common()}")


if __name__ == "__main__":
    main()
