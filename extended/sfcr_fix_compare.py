# ABOUTME: Compares the reverse feed before and after the proposed ontology patch: per proposal and insurer, the outcome
# ABOUTME: of each rule it touches, the identities that prove it, and how many projected rows fill each attribute it adds.
# SPDX-License-Identifier: Apache-2.0
"""Usage (from nvidia-verum/):

    python3 sfcr_fix_compare.py <patch.yaml> <before dir> <after dir> <out.json> <slug>...

Both runs must use the same harness and cells (run-before.yaml, run-after.yaml).
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import yaml


def _outcome(result: dict) -> str:
    return result["result"] + (" (id not an attribute)" if result.get("ill_formed_id") else "")


def rule_outcomes(run: dict, rule_id: str) -> dict[str, int]:
    return dict(Counter(_outcome(r) for r in run["rules"] if r["rule"] == rule_id))


def identity_outcomes(run: dict, ids: list[str]) -> dict[str, str]:
    by_id = {i["id"]: i for i in run["identities"]}
    out = {}
    for i in ids:
        idt = by_id.get(i, {})
        shown = idt.get("result", "absent")
        if "reported" in idt:
            shown += f" (printed {idt['reported']}, computed {idt['computed']})"
        out[i] = shown
    return out


def attribute_fill(run: dict, entity: str, attribute: str) -> str:
    rows = [i for i in run["instances"] if i["entity"] == entity]
    filled = sum(1 for i in rows if attribute in i["values"])
    return f"{filled} of {len(rows)} rows"


def compare(patch: dict, before: dict[str, dict], after: dict[str, dict], onto_before: dict, onto_after: dict) -> dict:
    proposals = []
    for p in patch["proposals"]:
        rules = [e["rule"] if isinstance(e["rule"], str) else e["rule"]["id"]
                 for e in p["edits"] if e["op"] in {"rule_set", "rule_add"}]
        added = [(e["entity"], e["attribute"]["name"]) for e in p["edits"] if e["op"] == "attribute_add"]
        row = {"id": p["id"], "kind": p["kind"], "title": p["title"], "rules": {}, "identities": {}, "attributes": {}}
        for rule in rules:
            row["rules"][rule] = {slug: {"before": rule_outcomes(before[slug], rule), "after": rule_outcomes(after[slug], rule)}
                                  for slug in before}
        if p.get("identities"):
            row["identities"] = {slug: {"before": identity_outcomes(before[slug], p["identities"]["before"]),
                                        "after": identity_outcomes(after[slug], p["identities"]["after"])}
                                 for slug in before}
        for entity, attr in added:
            row["attributes"][f"{entity}.{attr}"] = {slug: attribute_fill(after[slug], entity, attr) for slug in after}
        proposals.append(row)
    shape = {k: {"before": len(onto_before[k]), "after": len(onto_after[k])} for k in ("ill_formed", "vacuous", "retired")}
    totals = {slug: {"before": dict(Counter(_outcome(r) for r in before[slug]["rules"])),
                     "after": dict(Counter(_outcome(r) for r in after[slug]["rules"]))} for slug in before}
    return {"patch": patch["ontology"], "rule_shape": shape, "totals": totals, "proposals": proposals}


def main(argv: list[str]) -> None:
    patch_path, before_dir, after_dir, out_path = (Path(a) for a in argv[:4])
    slugs = argv[4:]
    patch = yaml.safe_load(patch_path.read_text())
    load = lambda d, s: json.loads((d / s / "reverse.json").read_text())  # noqa: E731
    result = compare(patch, {s: load(before_dir, s) for s in slugs}, {s: load(after_dir, s) for s in slugs},
                     json.loads((before_dir / "reverse-ontology.json").read_text()),
                     json.loads((after_dir / "reverse-ontology.json").read_text()))
    out_path.write_text(json.dumps(result, indent=1, ensure_ascii=False))
    print("written", out_path, result["rule_shape"])


if __name__ == "__main__":
    main(sys.argv[1:])
