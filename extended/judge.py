# ABOUTME: Judges the stage-1 (table) and stage-2 (column) packets of a pass with an API model (DeepSeek on OpenRouter),
# ABOUTME: writing decisions in the same jsonl shapes the Sonnet sub-agents wrote, so map_schema.assemble reads them unchanged.
# SPDX-License-Identifier: Apache-2.0
"""Usage (from nvidia-verum/):

    python3 judge.py <source> <a|b> <stage1|stage2> [--workers 8] [--chunk 40] [--seed 1]

Packets come from map_schema stage1-export / stage2-export. Decisions go to
out/<source>/pass-<p>/<stage>/decisions/judge.jsonl, keyed, so an interrupted run resumes.
Candidates are shuffled per call (recorded seed) and indices are mapped back before writing.
Columns that already have a decision are skipped. Second-chance pools in a packet (key -> candidates)
are used for columns judged NONE or below 0.5 on the first call.
"""
from __future__ import annotations

import argparse
import glob
import json
import random
import re
import sys
import threading
from pathlib import Path

from pydantic import ValidationError

from llm_client import Client, UsageLog
from map_standards import MappingDecision

STAGE2_FORMAT = """Answer with JSON only: {"decisions": [{"key": "<column key exactly as given>", "predicate": "skos:exactMatch|skos:broadMatch|skos:narrowMatch|skos:relatedMatch|NONE", "target": <candidate index or null>, "confidence": 0.0-1.0, "construct_class": "C1|C2|C3|C4|C5", "not_observed": true|false, "evidence": "comma list of: name, definition, format, shortlist", "justification": "one sentence specific to this column: why this target and not the runner-up, or why no target"}]}
One decision per column, in the order given. Never invent a candidate index. Write a column-specific justification also for NONE rows."""

STAGE1_FORMAT = """Answer with JSON only: {"bucket": "<one bucket or empty>", "matches": [{"target": <candidate index>, "predicate": "skos:exactMatch|skos:broadMatch|skos:narrowMatch|skos:relatedMatch", "confidence": 0.0-1.0}], "evidence": "comma list of: name, definition, columns, shortlist", "justification": "one sentence: why these terms, or why none"}
Up to 3 matches, best first; an empty list means no term fits."""

VALUES_FORMAT = """Answer with JSON only: {"role": "value-domain|instance|NONE", "predicate": "skos:exactMatch|skos:broadMatch|skos:narrowMatch|skos:relatedMatch|NONE", "target": <candidate index or null>, "confidence": 0.0-1.0, "evidence": "comma list of: name, definition, values, shortlist", "justification": "one sentence specific to this unit: why this target and role, or why none"}"""

SECOND_CHANCE_LOW = 0.5
LABEL = re.compile(r"^\[\d+\] ([^:(]+?)(?:\s*\(|:|$)")


def chunk_packet(packet: dict, size: int) -> list[dict]:
    cols = packet["columns"]
    return [{**packet, "columns": cols[i:i + size]} for i in range(0, len(cols), size)] or [packet]


def shuffle_candidates(candidates: list[str], seed: int) -> tuple[list[str], list[int]]:
    """Candidates in a random order, re-numbered from 0; *order[i]* is the original index of shown item i."""
    order = list(range(len(candidates)))
    random.Random(seed).shuffle(order)
    shown = [f"[{i}] " + re.sub(r"^\[\d+\] ", "", candidates[j]) for i, j in enumerate(order)]
    return shown, order


def original_index(order: list[int], shown: int) -> int:
    return order[shown]


def candidate_label(candidate: str) -> str:
    m = LABEL.match(candidate)
    return m.group(1).strip() if m else candidate


def pending_columns(packet: dict, done: set[str]) -> list[dict]:
    return [c for c in packet["columns"] if c["key"] not in done]


def stage2_rows(reply: dict, packet: dict, order: list[int]) -> tuple[list[dict], list[str]]:
    """Decision rows in assemble's shape; keys whose reply was invalid are returned separately."""
    rows, bad = [], []
    labels = [candidate_label(c) for c in packet["candidates"]]
    for d in reply.get("decisions", []):
        key = d.get("key")
        try:
            md = MappingDecision(**{k: d[k] for k in MappingDecision.model_fields if k in d})
        except (ValidationError, TypeError):
            bad.append(key)
            continue
        target = None
        if md.target is not None and md.predicate != "NONE":
            if not (0 <= md.target < len(order)):
                bad.append(key)
                continue
            target = original_index(order, md.target)
        rows.append({
            "key": key, "predicate": md.predicate if target is not None else "NONE", "target": target,
            "target_label": labels[target] if target is not None else None, "cardinality": md.cardinality,
            "confidence": md.confidence, "construct_class": md.construct_class, "not_observed": md.not_observed,
            "evidence": str(d.get("evidence", "")), "justification": md.justification,
            "shortlist_rank": (target + 1) if target is not None else None,
        })
    return rows, bad


def stage1_row(reply: dict, packet: dict, order: list[int]) -> dict:
    matches = []
    for m in reply.get("matches", []) or []:
        i = m.get("target")
        if isinstance(i, int) and 0 <= i < len(order) and m.get("predicate") in ("skos:exactMatch", "skos:broadMatch",
                                                                                    "skos:narrowMatch", "skos:relatedMatch"):
            j = original_index(order, i)
            matches.append({"target": j, "term": candidate_label(packet["candidates"][j]), "predicate": m["predicate"],
                            "confidence": float(m.get("confidence", 0) or 0)})
    return {"key": packet["key"], "bucket": str(reply.get("bucket", "") or ""), "matches": matches[:3],
            "evidence": str(reply.get("evidence", "")), "justification": str(reply.get("justification", ""))}


def value_row(reply: dict, packet: dict, order: list[int]) -> dict:
    """A value-unit decision in map_values.assemble's shape; an invalid index or predicate becomes NONE."""
    predicate = reply.get("predicate") if reply.get("predicate") in ("skos:exactMatch", "skos:broadMatch", "skos:narrowMatch",
                                                                       "skos:relatedMatch") else "NONE"
    role = reply.get("role") if reply.get("role") in ("value-domain", "instance") else "NONE"
    i = reply.get("target")
    target = original_index(order, i) if predicate != "NONE" and isinstance(i, int) and 0 <= i < len(order) else None
    if target is None:
        predicate, role = "NONE", "NONE"
    try:
        confidence = min(1.0, max(0.0, float(reply.get("confidence", 0) or 0)))
    except (TypeError, ValueError):
        confidence = 0.0
    return {"key": packet["key"], "role": role, "predicate": predicate, "target": target,
            "target_label": candidate_label(packet["candidates"][target]) if target is not None else None,
            "confidence": confidence, "evidence": str(reply.get("evidence", "")), "justification": str(reply.get("justification", ""))}


class Runner:
    def __init__(self, folder: Path, rules: str, client: Client, chunk: int, seed: int) -> None:
        self.folder, self.rules, self.client, self.chunk, self.seed = folder, rules, client, chunk, seed
        self.out = folder / "decisions" / "judge.jsonl"
        self.out.parent.mkdir(parents=True, exist_ok=True)
        self.done = set()
        if self.out.exists():
            for line in self.out.read_text().splitlines():
                if line.strip():
                    self.done.add(json.loads(line)["key"])
        self._lock = threading.Lock()
        self.failed: list[str] = []

    def write(self, rows: list[dict]) -> None:
        with self._lock:
            with open(self.out, "a", encoding="utf-8") as fh:
                for r in rows:
                    if r["key"] not in self.done:
                        fh.write(json.dumps(r) + "\n")
                        self.done.add(r["key"])

    def judge_stage1(self, packet: dict) -> None:
        if packet["key"] in self.done:
            return
        shown, order = shuffle_candidates(packet["candidates"], self.seed + hash(packet["key"]) % 10_000)
        user = f"TABLE\n{packet['element']}\n\nCANDIDATE TERMS\n" + "\n".join(shown)
        try:
            reply = self.client.json(self.rules + "\n\n" + STAGE1_FORMAT, user, purpose="stage1")
            self.write([stage1_row(reply, packet, order)])
        except Exception as exc:  # noqa: BLE001 - record and continue; the run is resumable
            self.failed.append(f"{packet['key']}: {exc}")

    def judge_value(self, packet: dict) -> None:
        if packet["key"] in self.done:
            return
        shown, order = shuffle_candidates(packet["candidates"], self.seed + hash(packet["key"]) % 10_000)
        user = f"UNIT ({packet.get('kind', '')})\n{packet['element']}\n\nCANDIDATES\n" + "\n".join(shown)
        try:
            reply = self.client.json(self.rules + "\n\n" + VALUES_FORMAT, user, purpose="values")
            self.write([value_row(reply, packet, order)])
        except Exception as exc:  # noqa: BLE001
            self.failed.append(f"{packet['key']}: {exc}")

    def _call_stage2(self, chunk: dict, candidates: list[str], done_keys: set[str]) -> tuple[list[dict], list[str]]:
        cols = [c for c in chunk["columns"] if c["key"] not in done_keys]
        if not cols:
            return [], []
        shown, order = shuffle_candidates(candidates, self.seed + hash(cols[0]["key"]) % 10_000)
        user = (f"TABLE\n{chunk['context']}\n\nCANDIDATE ATTRIBUTES\n" + "\n".join(shown)
                + "\n\nCOLUMNS\n" + "\n".join(f"key={c['key']}\n{c['element']}" for c in cols))
        try:
            reply = self.client.json(self.rules + "\n\n" + STAGE2_FORMAT, user, purpose="stage2")
        except RuntimeError as exc:
            if "truncated" in str(exc) and len(cols) > 1:   # halve the chunk and try each half
                half = len(cols) // 2
                r1, b1 = self._call_stage2({**chunk, "columns": cols[:half]}, candidates, done_keys)
                r2, b2 = self._call_stage2({**chunk, "columns": cols[half:]}, candidates, done_keys)
                return r1 + r2, b1 + b2
            raise
        rows, bad = stage2_rows(reply, {**chunk, "candidates": candidates}, order)
        wanted = {c["key"] for c in cols}
        rows = [r for r in rows if r["key"] in wanted]
        return rows, bad

    def judge_stage2(self, packet: dict) -> None:
        todo = pending_columns(packet, self.done)
        if not todo:
            return
        packet = {**packet, "columns": todo}
        for chunk in chunk_packet(packet, self.chunk):
            try:
                rows, bad = self._call_stage2(chunk, packet["candidates"], set())
                if bad:  # one retry for the invalid ones
                    retry = {**chunk, "columns": [c for c in chunk["columns"] if c["key"] in set(bad)]}
                    more, bad2 = self._call_stage2(retry, packet["candidates"], set())
                    rows += more
                    self.failed += [f"{k}: invalid decision" for k in bad2]
                second = packet.get("second_chance", {})
                weak = [r for r in rows if r["key"] in second and (r["predicate"] == "NONE" or r["confidence"] < SECOND_CHANCE_LOW)]
                for r in weak:
                    try:
                        better = self._second_chance(chunk, r, second[r["key"]])
                    except Exception as exc:  # noqa: BLE001
                        self.failed.append(f"{r['key']}: second chance {exc}")
                        continue
                    if better is not None:
                        rows[rows.index(r)] = better
                missing = {c["key"] for c in chunk["columns"]} - {r["key"] for r in rows}
                self.failed += [f"{k}: no decision in reply" for k in missing]
                self.write(rows)
            except Exception as exc:  # noqa: BLE001
                self.failed.append(f"{chunk['table']}: {exc}")

    def _second_chance(self, chunk: dict, row: dict, candidates: list[str]) -> dict | None:
        """One column against its own wider pool; keep the new answer only if it maps with more confidence."""
        col = next(c for c in chunk["columns"] if c["key"] == row["key"])
        one = {**chunk, "columns": [col], "candidates": candidates,
               "context": chunk["context"] + "\n(Second look: a wider candidate list for this one column.)"}
        rows, _ = self._call_stage2(one, candidates, set())
        if not rows or rows[0]["predicate"] == "NONE" or rows[0]["confidence"] <= row["confidence"]:
            return None
        rows[0]["evidence"] = (rows[0]["evidence"] + ",second-chance").strip(",")
        rows[0]["target"] = None   # the index points into the wider list, not the table pool; assemble uses target_label
        return rows[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("pass_", choices=["a", "b"])
    ap.add_argument("stage", choices=["stage1", "stage2", "values"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    folder = Path("out") / args.source / f"pass-{args.pass_}" / args.stage
    rules = (folder / "rules.txt").read_text()
    client = Client(usage=UsageLog(Path("out") / args.source / "llm-usage.jsonl"))
    runner = Runner(folder, rules, client, args.chunk, args.seed)
    packets = [p for f in sorted(glob.glob(str(folder / "packets" / "slice-*.json"))) for p in json.loads(Path(f).read_text())]
    fn = {"stage1": runner.judge_stage1, "stage2": runner.judge_stage2, "values": runner.judge_value}[args.stage]
    before = len(runner.done)
    client.map(fn, packets, workers=args.workers)
    print(f"{args.source} pass {args.pass_} {args.stage}: {len(runner.done) - before} new decisions, "
          f"{len(runner.done)} total, {len(runner.failed)} failures; usage {client.usage.totals()}")
    for f in runner.failed[:20]:
        print("  !", f)
    if runner.failed:
        (folder / "decisions" / "failures.txt").write_text("\n".join(runner.failed))


if __name__ == "__main__":
    sys.exit(main())
