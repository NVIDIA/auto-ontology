# ABOUTME: Turns a source's mapping gaps into proposed Verum extensions: new terms for unmatched tables, new attributes for unmapped columns.
# ABOUTME: Names come from Auto-Ontology's own compile of the source; each proposal says which pass (or both) found the gap.
# SPDX-License-Identifier: Apache-2.0
"""Usage (from nvidia-verum/, after map_schema.py <source> reconcile):

    uv run --project .. --env-file .env python extension_candidates.py <source>

Writes out/<source>/extension-terms.tsv and extension-attributes.tsv. A gap found by both passes is the
strongest signal; a gap in one pass only may be a retrieval miss in that pass rather than a missing concept.
"""

from __future__ import annotations

import csv
import re
import sys
from collections import defaultdict

from map_schema import SOURCES, Table, attach_compiled, load_tables


def _gap(in_a: bool, in_b: bool) -> str:
    """*in_a* / *in_b*: that pass found the gap."""
    return "both" if in_a and in_b else "auto-ontology pass only" if in_a else "framework pass only"


def _compiled_attribute(compiled: str) -> str:
    m = re.match(r"attribute '([^']*)'", compiled)
    return m.group(1) if m else ""


def new_terms(tables: list[Table], a: dict[str, list[str]], b: dict[str, list[str]]) -> list[dict[str, str]]:
    """Tables at least one pass left without a Verum term, grouped under the term Auto-Ontology compiled for them."""
    groups: dict[str, list[Table]] = defaultdict(list)
    for t in tables:
        if a.get(t.name) and b.get(t.name):
            continue
        name = t.compiled_terms[0].split(" - ")[0] if t.compiled_terms else t.entity.replace("_", " ")
        groups[name].append(t)
    out = []
    for name, ts in groups.items():
        attrs = [_compiled_attribute(c.compiled) or c.field.split(".")[-1] for t in ts for c in t.columns]
        out.append({
            "term": name, "tables": ", ".join(t.name for t in ts),
            "gap_in": _gap(any(not a.get(t.name) for t in ts), any(not b.get(t.name) for t in ts)),
            "bucket": ts[0].bucket, "definition": ts[0].description,
            "compiled_as": ts[0].compiled_terms[0] if ts[0].compiled_terms else "",
            "attributes": "; ".join(dict.fromkeys(attrs)),
        })
    return out


def new_attributes(
    tables: list[Table], a: dict[str, list[str]], b: dict[str, list[str]],
    rows_a: dict[str, str], rows_b: dict[str, str],
) -> list[dict[str, str]]:
    """Columns of a matched table that a pass judged and left unmapped: a missing attribute on the matched term."""
    out = []
    for t in tables:
        for c in t.columns:
            gap_a = bool(a.get(t.name)) and c.key in rows_a and not rows_a[c.key]
            gap_b = bool(b.get(t.name)) and c.key in rows_b and not rows_b[c.key]
            mapped = rows_a.get(c.key) or rows_b.get(c.key)
            if mapped or not (gap_a or gap_b):
                continue
            out.append({
                "column": c.key, "on_term": (a.get(t.name) or b.get(t.name))[0],
                "attribute": _compiled_attribute(c.compiled) or c.field.split(".")[-1],
                "definition": c.description, "gap_in": _gap(gap_a, gap_b),
            })
    return out


def _read(path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t" if str(path).endswith(".tsv") else ","))


def _write(path, rows: list[dict[str, str]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)


def main(name: str) -> None:
    source = SOURCES[name]
    tables = load_tables(_read(source.out / "columns.csv"), source.codes())
    attach_compiled(tables, source.app_db)
    terms = {p: {r["table"]: [x for x in r["terms"].split(";") if x] for r in _read(source.out / f"pass-{p}" / "tables.tsv")}
             for p in ("a", "b")}
    rows = {p: {r["subject_label"]: r["object_label"] for r in _read(source.out / f"pass-{p}" / "mapping.tsv")}
            for p in ("a", "b")}
    judged_bucket = {r["table"]: r["bucket"] for r in _read(source.out / "pass-a" / "tables.tsv")}
    for t in tables:
        t.bucket = t.bucket or judged_bucket.get(t.name, "")
    kept = [t for t in tables if t.bucket != "platform-and-system"]
    nt = new_terms(kept, terms["a"], terms["b"])
    na = new_attributes(kept, terms["a"], terms["b"], rows["a"], rows["b"])
    _write(source.out / "extension-terms.tsv", nt)
    _write(source.out / "extension-attributes.tsv", na)
    for label, items in (("terms", nt), ("attributes", na)):
        counts = defaultdict(int)
        for i in items:
            counts[i["gap_in"]] += 1
        print(label, len(items), dict(counts))


if __name__ == "__main__":
    main(sys.argv[1])
