# ABOUTME: Predicate conventions decided by Serge on 24 Nov 2026, applied to reconciled rows after the second judge: Socotra
# ABOUTME: locators, timestamp against date, generic tables capped at narrowMatch, one verdict per field across OPIN line tables.
# SPDX-License-Identifier: Apache-2.0
"""Usage (from nvidia-verum/):

    python3 conventions.py <source> [<source> ...]

Rewrites out/<source>/mapping.tsv in place and records which rule touched a row in the column `convention`.
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

LOCATOR = re.compile(r"(^|_)locator$")
ID_TARGET = re.compile(r"(Id|ID)$")
NUMBER_TARGET = re.compile(r"(Number|Reference|Ref)$")
TIMESTAMP_TYPES = ("timestamp", "datetime", "instant", "date-time")
DATE_TARGET = re.compile(r"(Date|Dt)$")
# A table whose name is made only of these words holds any party, place, document or posting, not one insurance role.
GENERIC_TOKENS = {"contact", "address", "location", "user", "transaction", "document", "note", "phone", "email", "party",
                  "person", "physical", "international", "national", "postal", "info", "instance", "integration"}
SOURCE_PREFIXES = {"cc", "pc", "bc", "ab", "ex", "gwin", "sct", "brc", "cdm", "opin", "oed", "ord"}
OPIN_SHAPE_MIN_TABLES = 6   # a table-name suffix shared by this many OPIN product-line tables is one resource shape


def _live(r: dict[str, str]) -> bool:
    return r["predicate_id"] != "NONE" and bool(r["object_label"])


def apply_locator_rule(rows: list[dict[str, str]]) -> int:
    """A column named *locator* mapped to an id or foreign-key attribute is the same identifier: exactMatch. Mapped to a
    human-readable number it stays relatedMatch."""
    n = 0
    for r in rows:
        if not _live(r) or not LOCATOR.search(r["subject_label"].split(".")[-1]):
            continue
        attr = r["object_label"].split(".")[-1]
        if ID_TARGET.search(attr):
            r["predicate_id"], r["checklist_ok"], r["convention"] = "skos:exactMatch", "yes", "locator-id"
            n += 1
        elif NUMBER_TARGET.search(attr):
            r["predicate_id"], r["convention"] = "skos:relatedMatch", "locator-number"
            n += 1
    return n


def apply_timestamp_rule(rows: list[dict[str, str]]) -> int:
    """A timestamp column against a date attribute names the same event at another precision: relatedMatch, checklist no."""
    n = 0
    for r in rows:
        if not _live(r):
            continue
        typ = (r.get("type") or "").lower()
        attr = r["object_label"].split(".")[-1]
        if any(t in typ for t in TIMESTAMP_TYPES) and DATE_TARGET.search(attr) and r["predicate_id"] != "skos:relatedMatch":
            r["predicate_id"], r["checklist_ok"], r["convention"] = "skos:relatedMatch", "no", "timestamp-date"
            n += 1
    return n


def generic_table(table: str) -> bool:
    tokens = table.lower().split("_")
    if tokens[0] in SOURCE_PREFIXES:
        tokens = tokens[1:]
    return bool(tokens) and all(t in GENERIC_TOKENS for t in tokens)


def apply_generic_table_rule(rows: list[dict[str, str]]) -> int:
    """A column of a generic table (any contact, address, location, document, note or transaction) mapped to an attribute of
    a role-specific Verum term is at most narrowMatch: the Verum attribute covers one role, the column covers them all."""
    n = 0
    for r in rows:
        if not _live(r) or not generic_table(r["subject_label"].split(".")[0]):
            continue
        if r["predicate_id"] in ("skos:exactMatch", "skos:broadMatch"):
            r["predicate_id"], r["convention"] = "skos:narrowMatch", "generic-table"
            n += 1
    return n


def opin_shapes(tables: set[str]) -> dict[str, str]:
    """Table -> the longest name suffix it shares with OPIN_SHAPE_MIN_TABLES or more OPIN tables (its resource shape)."""
    count: dict[str, int] = {}
    stripped = {t: t.split("_")[1:] for t in tables if t.startswith("opin_")}
    for tokens in stripped.values():
        for k in range(1, len(tokens)):
            s = "_".join(tokens[-k:])
            count[s] = count.get(s, 0) + 1
    out = {}
    for t, tokens in stripped.items():
        shapes = ["_".join(tokens[-k:]) for k in range(1, len(tokens)) if count["_".join(tokens[-k:])] >= OPIN_SHAPE_MIN_TABLES]
        if shapes:
            out[t] = shapes[-1]
    return out


def apply_opin_group_rule(rows: list[dict[str, str]]) -> int:
    """The same field of the same resource shape across OPIN product-line tables gets one verdict: the one at least half of
    the judged rows (mapped or flagged) carry. Rows that differ take that verdict, its status and checklist answer."""
    shapes = opin_shapes({r["subject_label"].split(".")[0] for r in rows})
    groups: dict[tuple[str, str], list[dict[str, str]]] = {}
    for r in rows:
        shape = shapes.get(r["subject_label"].split(".")[0])
        if shape:
            groups.setdefault((shape, r["subject_label"].split(".")[-1]), []).append(r)
    n = 0
    for (shape, field), group in groups.items():
        judged = [r for r in group if r.get("status") != "gap"]
        if len(group) < 3 or not judged:
            continue
        votes: dict[tuple[str, str], int] = {}
        for r in judged:
            votes[(r["predicate_id"], r["object_label"])] = votes.get((r["predicate_id"], r["object_label"]), 0) + 1
        (pred, target), top = max(votes.items(), key=lambda kv: kv[1])
        if top * 2 < len(judged):
            continue
        rep = next(r for r in judged if (r["predicate_id"], r["object_label"]) == (pred, target))
        for r in group:
            if (r["predicate_id"], r["object_label"]) == (pred, target):
                continue
            r["predicate_id"], r["object_label"], r["convention"] = pred, target, "opin-group"
            r["status"], r["checklist_ok"], r["confidence"] = rep["status"], rep.get("checklist_ok", ""), rep.get("confidence", "")
            r["justification"] = (f"Group rule: field {field} of the {shape} shape in {len(group)} OPIN tables takes the verdict of "
                                  f"{rep['subject_label']}. {rep['justification']}")
            n += 1
    return n


def main(names: list[str]) -> None:
    for name in names:
        path = Path("out") / name / "mapping.tsv"
        with open(path, encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh, delimiter="\t"))
        with open(Path("out") / name / "columns.csv", encoding="utf-8") as fh:
            types = {f"{c['table']}.{c['column']}": c["type"] for c in csv.DictReader(fh)}
        for r in rows:
            r.setdefault("convention", "")
            r.setdefault("checklist_ok", "")
            r["type"] = types.get(r["subject_label"], "")
        a, b, c = apply_locator_rule(rows), apply_timestamp_rule(rows), apply_generic_table_rule(rows)
        d = apply_opin_group_rule(rows) if name == "opin" else 0
        for r in rows:
            del r["type"]   # the column type lives in columns.csv, not in the mapping
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, list(rows[0]), delimiter="\t")
            w.writeheader()
            w.writerows(rows)
        print(f"{name}: locator rule {a} rows, timestamp rule {b} rows, generic-table rule {c} rows, opin-group rule {d} rows")


if __name__ == "__main__":
    main(sys.argv[1:])
