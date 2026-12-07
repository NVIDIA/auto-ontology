# ABOUTME: Renders every judged row of a source as one Markdown table for the handover: element, target, predicate, confidence,
# ABOUTME: tier, status, what each pass chose, the second judge's verdict, checklist, convention, certified flag and the reasoning.
# SPDX-License-Identifier: Apache-2.0
"""Usage (from nvidia-verum/):

    python3 mapping_tables.py <dest-folder> [source ...]

Without sources, every source that has out/<source>/mapping.tsv is rendered to <dest-folder>/<source>.md.
"""
from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

SOURCES = ["policycenter", "omg-pc", "claimcenter", "billingcenter", "contactmanager", "explore", "insurancenow", "socotra",
           "britecore", "cdm", "oasis", "opin", "policycenter-values", "claimcenter-values", "eiopa"]
COLUMNS = [("subject_label", "Source element"), ("kind", "Kind"), ("predicate_id", "Predicate"), ("object_label", "Verum target"),
           ("confidence", "Confidence"), ("tier", "Tier"), ("status", "Status"), ("agreement", "Passes agree"),
           ("a_target", "Pass A chose"), ("b_target", "Pass B chose"), ("second_judge", "Second judge"), ("checklist_ok", "Checklist"),
           ("convention", "Convention"), ("certified", "Certified"), ("justification", "Why")]

LEGEND = """How to read this table. One row is one source element (a column, or a value unit). Predicate is the SKOS relation to
the Verum target: exactMatch = same concept; broadMatch = the Verum attribute is broader; narrowMatch = the Verum attribute is
narrower; relatedMatch = overlap only; NONE = no target (a gap). Confidence is the judge's belief (0 to 1) that the mapping
survives expert review. Tier: T1 both passes agree at 0.70 or more; T2 same target or same term; T3 one pass only or
different terms; T4 no pass found a target. Status: machine-agreed (T1), judge-confirmed (second judge accepted or changed),
flagged (second judge rejected), gap (no target). "Passes agree" is the agreement label of the two passes before any judge.
Checklist: yes = same extension, same granularity and same code list. Convention: a rule Serge decided that set the
predicate. Certified: yes = in the certified set on the :3011 clone and in extension/mappings.sssom.tsv. "Why" is the
judges' reasoning, latest judge first."""


def cell(text: str) -> str:
    return (text or "").replace("|", "\\|").replace("\n", " ").replace("\r", " ").strip()


def certified_keys(sssom: Path) -> set[str]:
    if not sssom.exists():
        return set()
    with open(sssom, encoding="utf-8") as fh:
        lines = [ln for ln in fh if not ln.startswith("#")]
    return {r["subject_id"] for r in csv.DictReader(lines, delimiter="\t")}


def render(source: str, rows: list[dict[str, str]], certified: set[str]) -> str:
    for r in rows:
        r["certified"] = "yes" if f"{r['standard']}:{r['subject_id']}" in certified else ""
    status = Counter(r.get("status", "") or "no status" for r in rows)
    preds = Counter(r["predicate_id"] for r in rows if r["predicate_id"] != "NONE")
    head = [f"# {source}: every judged element and its mapping onto Verum", "",
            f"Rows: {len(rows)}. Mapped: {sum(1 for r in rows if r['predicate_id'] != 'NONE')}. Certified: {sum(1 for r in rows if r['certified'])}.",
            "Status: " + ", ".join(f"{k} {v}" for k, v in status.most_common()) + ".",
            "Predicates: " + ", ".join(f"{k} {v}" for k, v in preds.most_common()) + ".", "", LEGEND, "",
            "| " + " | ".join(h for _, h in COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    body = ["| " + " | ".join(cell(r.get(k, "")) for k, _ in COLUMNS) + " |" for r in rows]
    return "\n".join(head + body) + "\n"


def main(dest: Path, names: list[str]) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    certified = certified_keys(Path("out/extension/mappings.sssom.tsv"))
    for name in names:
        path = Path("out") / name / "mapping.tsv"
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh, delimiter="\t"))
        (dest / f"{name}.md").write_text(render(name, rows, certified), encoding="utf-8")
        print(f"{name}: {len(rows)} rows -> {dest / f'{name}.md'}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:] or SOURCES)
