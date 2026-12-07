# ABOUTME: Loads the PolicyCenter product model (coverage, exclusion and condition patterns, terms, options, lookups) as rows.
# ABOUTME: Rows go into PolicyCenter's own pattern and lookup tables in guidewire_pc, which the schema already has empty.
# SPDX-License-Identifier: Apache-2.0
"""Usage: python productmodel_to_rows.py <productmodel dir> <productmodel.display.properties> <columns.csv> <out.sql>

Each pattern file under policylinepatterns/**/coveragepatterns becomes one pc_etlclausepattern row, its cov term
patterns pc_etlcovtermpattern rows and their options pc_etlcovtermoption rows. *-lookups.xml elements (availability by
line, state and date) go to the lookup table their tag ends with. Display names come from the properties file.
XML attribute and child names are matched to table columns by lower-casing; anything without a column is dropped.
"""

from __future__ import annotations

import csv
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from policycenter_to_ddl import _quote

CLAUSE_TYPES = {"CoveragePattern": "Coverage", "ExclusionPattern": "Exclusion", "ConditionPattern": "Condition"}
LOOKUP_TABLES = (("CovTermOptLookup", "pc_covtermoptlookup"), ("CovTermPackLookup", "pc_covtermpacklookup"),
                 ("CovTermLookup", "pc_covtermlookup"), ("CovLookup", "pc_covlookup"), ("CoverageLookup", "pc_covlookup"),
                 ("ExclLookup", "pc_excllookup"), ("ExclusionLookup", "pc_excllookup"), ("CondLookup", "pc_condlookup"),
                 ("ConditionLookup", "pc_condlookup"))
NUMBER = re.compile(r"^-?\d+(\.\d+)?$")
# The XML carries no audit data; PolicyCenter's tables require it, so rows get one fixed load time and are not retired.
LOAD_TIME = "2026-11-18 00:00:00"
AUDIT = {"createtime": LOAD_TIME, "updatetime": LOAD_TIME, "retired": 0}


def display_names(path: Path) -> dict[str, str]:
    """Pattern, term and option code -> display name (Name wins over Description)."""
    names: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        key, sep, value = line.partition("=")
        m = re.search(r"(?:Pattern|CovTerm|CovTermOpt)_([^.]+)\.(Name|Description)\s*$", key.strip()) if sep else None
        if m and (m.group(2) == "Name" or m.group(1) not in names):
            names[m.group(1)] = value.strip()
    return names


def _row(attrs: dict[str, str | None], columns: list[str], row_id: int) -> dict[str, str | int | None]:
    lowered = {k.lower().replace("-", ""): (v or None) for k, v in attrs.items()}
    return {c: row_id if c == "id" else lowered.get(c, AUDIT.get(c)) for c in columns}


def load(model: Path, display: Path, columns: dict[str, list[str]]) -> dict[str, list[dict]]:
    names = display_names(display)
    rows: dict[str, list[dict]] = {t: [] for t in columns}

    def add(table: str, attrs: dict[str, str | None]) -> dict:
        row = _row(attrs, columns[table], len(rows[table]) + 1)
        rows[table].append(row)
        return row

    for path in sorted(model.glob("policylinepatterns/**/coveragepatterns/*.xml")):
        root = ET.parse(path).getroot()
        if root.tag in CLAUSE_TYPES:
            code = root.get("codeIdentifier", "")
            clause = add("pc_etlclausepattern", {**root.attrib, "clausetype": CLAUSE_TYPES[root.tag], "name": names.get(code),
                                                 "patternid": code, "subtype": root.tag})
            for term in root.iter():
                if not term.tag.endswith("CovTermPattern"):
                    continue
                tcode = term.get("codeIdentifier", "")
                t = add("pc_etlcovtermpattern", {**term.attrib, "clausepatternid": str(clause["id"]), "code": tcode,
                                                 "columnname": term.get("coverageColumn"), "name": names.get(tcode),
                                                 "covtermtype": term.tag.removesuffix("CovTermPattern"), "patternid": tcode,
                                                 "subtype": term.tag})
                for opt in term.iter("CovTermOpt"):
                    value = opt.get("value", "")
                    add("pc_etlcovtermoption", {**opt.attrib, "coveragetermpatternid": str(t["id"]),
                                                "patternid": opt.get("codeIdentifier"), "subtype": "CovTermOpt",
                                                "value": value if NUMBER.match(value) else None})
        elif root.tag == "import":
            for el in root:
                table = next((t for suffix, t in LOOKUP_TABLES if el.tag.endswith(suffix)), None)
                if table in columns:
                    add(table, {"publicid": el.get("public-id"), "subtype": el.tag, **{c.tag: c.text for c in el}})
    for table in ("pc_etlcovtermpattern", "pc_etlcovtermoption"):
        for r in rows.get(table, []):
            for c in ("clausepatternid", "coveragetermpatternid"):
                if r.get(c) is not None:
                    r[c] = int(r[c])
    return rows


def _literal(v: object) -> str:
    return "NULL" if v is None else str(v) if isinstance(v, int) else _quote(str(v))


def insert_sql(rows: dict[str, list[dict]]) -> str:
    parents_first = ("pc_etlclausepattern", "pc_etlcovtermpattern", "pc_etlcovtermoption")
    out = []
    for table, items in sorted(rows.items(), key=lambda kv: (kv[0] not in parents_first, parents_first.index(kv[0])
                                                           if kv[0] in parents_first else 0)):
        if not items:
            continue
        cols = list(items[0])
        values = ",\n".join("(" + ", ".join(_literal(r[c]) for c in cols) + ")" for r in items)
        out.append(f"insert into {table} ({', '.join(cols)}) values\n{values};\n")
    return "\n".join(out)


def main(model: Path, display: Path, lineage: Path, out_sql: Path) -> None:
    columns: dict[str, list[str]] = {}
    for r in csv.DictReader(open(lineage, encoding="utf-8")):
        if r["table"] in {t for _, t in LOOKUP_TABLES} | {"pc_etlclausepattern", "pc_etlcovtermpattern", "pc_etlcovtermoption"}:
            columns.setdefault(r["table"], []).append(r["column"])
    rows = load(model, display, columns)
    out_sql.write_text(insert_sql(rows))
    print({t: len(v) for t, v in rows.items()})


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
