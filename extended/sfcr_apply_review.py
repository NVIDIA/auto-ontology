# ABOUTME: Round trip for the hand check of an SFCR page: exports one review item per figure (value, cells, PDF page,
# ABOUTME: draft binding, pipeline proposal, disputed flag) and applies a person's decisions to the gold set and bindings.
# SPDX-License-Identifier: Apache-2.0
"""Usage (from nvidia-verum/):

    python3 sfcr_apply_review.py export out/sfcr/<slug>                      -> out/sfcr/<slug>/review-items.json
    uv run --project .. --with pdfplumber --with playwright==1.58.0 \\
        python sfcr_apply_review.py apply out/sfcr/<slug> <decisions.json> [sfcr_bindings.yaml] \\
        [--items <review-items.json the person saw>] [--reviewer <name>] [--date <YYYY-MM-DD>]

Decisions JSON: {"reviewer": "...", "items": [...]} or {"<figure id>": {...}} as the review page saves it; per item
{"id": "<figure id>", "value_ok": true|false,
"corrected_value": "1,069,838" (or {"<cell code>": "..."} for a figure of several cells), "binding": "draft" | "pipeline"
| "other", "other_target": "Term.attribute", "note": "..."}]}. apply corrects gold.tsv, rewrites the binding's
attribute line and adds a "reviewed" line in the bindings file (comments are kept), appends every change to
review-log.jsonl, then re-runs the rules, the measurements and the page.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

CHOICES = {"draft", "pipeline", "other"}


def _printed_value(figure: dict) -> str:
    """As printed; a figure of several cells shows its parts, and n/a when one part has no value."""
    parts = [c["printed"] or "blank" for c in figure["cells"]]
    if not figure["derived"]:
        return figure["cells"][0]["printed"] or "n/a"
    joined = " + ".join(parts)
    return f"n/a ({joined})" if any(c["value"] is None for c in figure["cells"]) else joined


def review_items(report: dict, reasons: dict[str, str]) -> list[dict]:
    """One item per figure; disputed when the pipeline's proposal for a cell is another target than the draft."""
    items = []
    for f in report["figures"]:
        first = f["cells"][0]
        items.append({
            "id": f["id"], "figure": f["concept"],
            "printed_value": _printed_value(f),
            "cells": [{"template": c["template"], "row": c["row"], "col": c["col"], "page": c["page"], "printed": c["printed"]}
                      for c in f["cells"]],
            "pdf_page": first["page"], "pdf_url": first["link"], "draft_binding": f["attribute"],
            "pipeline_proposal": [{"cell": p["cell"], "target": p["target"], "predicate": p["predicate"], "tier": p["tier"],
                                   "status": p["status"], "reason": reasons.get(p["cell"], "")} for p in f["pipeline"]],
            "disputed": any(p["agreement"] == "other target" for p in f["pipeline"]),
        })
    return items


def _set_gold(gold_path: Path, item: dict, corrected) -> list[dict]:
    with open(gold_path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    fields = list(rows[0]) if rows else ["template", "row", "col", "value", "page"]
    values = corrected if isinstance(corrected, dict) else {
        f"{item['cells'][0]['template']}/{item['cells'][0]['row']}/{item['cells'][0]['col']}": corrected}
    if not isinstance(corrected, dict) and len(item["cells"]) > 1:
        raise ValueError(f"{item['id']}: give corrected_value per cell for a figure of several cells")
    log = []
    for code, value in values.items():
        template, row, col = code.split("/")
        hit = next((r for r in rows if (r["template"], r["row"], r["col"]) == (template, row, col)), None)
        page = next((c["page"] for c in item["cells"] if (c["template"], c["row"], c["col"]) == (template, row, col)), "")
        if hit is None:
            hit = {"template": template, "row": row, "col": col, "value": "", "page": str(page)}
            rows.append(hit)
        log.append({"id": item["id"], "change": "gold value", "cell": code, "before": hit["value"], "after": value})
        hit["value"] = value
    with open(gold_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fields, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return log


def _binding_block(lines: list[str], binding_id: str) -> tuple[int, int]:
    start = next((i for i, ln in enumerate(lines) if ln.rstrip() == f"  - id: {binding_id}"), None)
    if start is None:
        raise ValueError(f"binding {binding_id} not found in the bindings file")
    end = next((i for i in range(start + 1, len(lines)) if re.match(r"^  - id: |^\S", lines[i])), len(lines))
    while end > start + 1 and (lines[end - 1].strip().startswith("#") or not lines[end - 1].strip()):
        end -= 1
    return start, end


def _edit_binding(path: Path, binding_id: str, attribute: str | None, reviewed: dict) -> str:
    lines = path.read_text().splitlines(keepends=True)
    start, end = _binding_block(lines, binding_id)
    before = ""
    for i in range(start, end):
        if lines[i].startswith("    attribute: "):
            before = lines[i].split(": ", 1)[1].strip()
            if attribute:
                lines[i] = f"    attribute: {attribute}\n"
    lines = [ln for i, ln in enumerate(lines) if not (start <= i < end and ln.startswith("    reviewed: "))]
    start, end = _binding_block(lines, binding_id)
    lines.insert(end, f"    reviewed: {json.dumps(reviewed, ensure_ascii=False)}\n")
    path.write_text("".join(lines))
    return before


TERM_CONFIRMED = "term confirmed by person; attribute from draft"


def decision_list(decisions: dict) -> list[dict]:
    """Decisions as a list: either {"items": [...]} or {"<item id>": {...}, ...} as the review page saves them."""
    if isinstance(decisions.get("items"), list):
        return decisions["items"]
    return [{"id": k, **v} for k, v in decisions.items() if isinstance(v, dict)]


def value_checks(decisions: dict) -> dict[str, dict]:
    """What the person said about each value of this report; kept in the insurer folder, not in the shared bindings."""
    return {d["id"]: {"value_ok": d["value_ok"], "reviewer": decisions.get("reviewer", ""), "at": decisions.get("date", "")}
            for d in decision_list(decisions)}


def _pipeline_attribute(item: dict, has_attribute: Callable[[str], bool]) -> tuple[str | None, str]:
    """The attribute a 'pipeline' choice sets, and a note. A proposal that names only the term of the draft attribute
    confirms the term; the draft attribute stays, because rules read attributes."""
    targets = {p["target"] for p in item["pipeline_proposal"]}
    if len(targets) != 1:
        raise ValueError(f"{item['id']}: the pipeline proposals {sorted(targets)} are not one target")
    target = next(iter(targets))
    if target == item["draft_binding"].split(".")[0]:
        return None, TERM_CONFIRMED
    if not has_attribute(target):
        raise ValueError(f"{item['id']}: the pipeline proposal {target} is not an attribute of the model")
    return (None if target == item["draft_binding"] else target), ""


def apply(decisions: dict, items: list[dict], gold_path: Path, bindings_path: Path,
          has_attribute: Callable[[str], bool]) -> list[dict]:
    by_id = {i["id"]: i for i in items}
    chosen = decision_list(decisions)
    for d in chosen:   # validate everything before changing any file
        if d["id"] not in by_id:
            raise ValueError(f"unknown figure {d['id']}")
        if d["binding"] not in CHOICES:
            raise ValueError(f"{d['id']}: binding must be one of {sorted(CHOICES)}")
        if d["binding"] == "other" and not has_attribute(d.get("other_target", "")):
            raise ValueError(f"{d['id']}: {d.get('other_target')} is not an attribute of the model")
        if d["binding"] == "pipeline":
            _pipeline_attribute(by_id[d["id"]], has_attribute)
    log: list[dict] = []
    stamp = decisions.get("date") or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    for d in chosen:
        item = by_id[d["id"]]
        if not d["value_ok"]:
            log += _set_gold(gold_path, item, d["corrected_value"])
        note = d.get("note", "")
        if d["binding"] == "pipeline":
            attribute, extra = _pipeline_attribute(item, has_attribute)
            note = "; ".join(x for x in (note, extra) if x)
        else:
            attribute = d.get("other_target") if d["binding"] == "other" else None
        reviewed = {"value_ok": d["value_ok"], "binding": d["binding"], "note": note,
                    "reviewer": decisions.get("reviewer", ""), "at": stamp}
        before = _edit_binding(bindings_path, d["id"], attribute, reviewed)
        if attribute and attribute != before:
            log.append({"id": d["id"], "change": "binding", "before": before, "after": attribute})
        log.append({"id": d["id"], "change": "reviewed", "before": "", "after": reviewed})
    return log


def _reasons(folder_root: Path) -> dict[str, str]:
    units = json.loads((folder_root / "out" / "eiopa-aps" / "units.json").read_text())
    with open(folder_root / "out" / "eiopa-aps" / "mapping.tsv", encoding="utf-8") as fh:
        rows = {r["subject_id"]: r["justification"] for r in csv.DictReader(fh, delimiter="\t")}
    return {cell: rows.get(u["source_id"], "") for u in units for cell in u["cells"]}


def rerun(folder: Path, bindings: Path) -> None:
    import sfcr_measure
    import sfcr_report
    import sfcr_rules

    sfcr_rules.main([str(bindings), str(folder / "cells.json"), str(folder / "rules.json")])
    sfcr_measure.main([str(folder), "out/eiopa-aps/mapping.tsv"])
    sfcr_report.main([str(folder), str(bindings)])


def main(argv: list[str]) -> None:
    here = Path(__file__).resolve().parent
    command, folder = argv[0], Path(argv[1])
    report = json.loads((folder / "report.json").read_text())
    items = review_items(report, _reasons(here))
    if command == "export":
        (folder / "review-items.json").write_text(json.dumps(
            {"insurer": report["insurer"], "source": report["source"]["page_url"], "items": items}, indent=1, ensure_ascii=False))
        print(f"{len(items)} items, {sum(i['disputed'] for i in items)} disputed")
    elif command == "apply":
        from sfcr_rules import incubator_path, load_model
        import yaml

        def option(name: str) -> str | None:
            return argv[argv.index(name) + 1] if name in argv else None

        positional = [a for i, a in enumerate(argv) if not a.startswith("--") and not argv[i - 1].startswith("--")]
        bindings = Path(positional[3]) if len(positional) > 3 else here / "sfcr_bindings.yaml"
        if option("--items"):   # the review items the person saw, when they differ from a later export
            items = json.loads(Path(option("--items")).read_text())["items"]
        decisions = json.loads(Path(argv[2]).read_text())
        decisions = {"items": decision_list(decisions), "reviewer": option("--reviewer") or decisions.get("reviewer", ""),
                     "date": option("--date") or decisions.get("date", "")}
        model = load_model(incubator_path(yaml.safe_load(bindings.read_text())["model"]["path"]))
        log = apply(decisions, items, folder / "gold.tsv", bindings, model.has_attribute)
        (folder / "review").mkdir(exist_ok=True)
        (folder / "review" / "value-checks.json").write_text(json.dumps(value_checks(decisions), indent=1))
        with open(folder / "review-log.jsonl", "a", encoding="utf-8") as fh:
            for entry in log:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        for entry in log:
            print(entry)
        rerun(folder, bindings)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
