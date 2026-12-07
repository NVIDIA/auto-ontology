# ABOUTME: Turns Guidewire typelists (.tti plus .ttx extensions) into code tables with their rows, keyed by typecode.
# ABOUTME: Typekey columns of the source schema get foreign keys to the code table of the typelist they use.
# SPDX-License-Identifier: Apache-2.0
"""Usage: python typelists_to_ddl.py <database> <prefix> <lineage columns.csv> <out dir> <config root...> [--used-only]

Roots are searched in order: the first root holding a typelist with codes provides it, later roots only fill gaps
(ClaimCenter has no configuration of its own here, so its typelists come from PolicyCenter and TrainingApp).
Typelists without codes (platform shells) are dropped. With --used-only, only typelists that a typekey column of
the lineage references are kept. Writes <database>-typelists.sql, typelists-columns.csv and typelists.json.
"""

from __future__ import annotations

import csv
import glob
import json
import sys
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path

from policycenter_to_ddl import _quote


@dataclass
class Code:
    code: str
    name: str
    description: str
    priority: int | None
    retired: bool


@dataclass
class Typelist:
    name: str
    description: str
    codes: list[Code] = field(default_factory=list)


def _read(root: Path) -> dict[str, Typelist]:
    lists: dict[str, Typelist] = {}
    files = sorted(glob.glob(str(root / "**/typelist/*.tti"), recursive=True)) + sorted(
        glob.glob(str(root / "**/typelist/*.ttx"), recursive=True))
    for path in files:
        try:
            el = ET.parse(path).getroot()
        except ET.ParseError:
            continue
        name = el.get("name") or Path(path).stem
        t = lists.setdefault(name, Typelist(name, ""))
        t.description = t.description or (el.get("desc") or "").strip()
        seen = {c.code for c in t.codes}
        for c in el:
            if c.tag.rsplit("}", 1)[-1] == "typecode" and c.get("code") and c.get("code") not in seen:
                p = c.get("priority", "")
                t.codes.append(Code(c.get("code"), c.get("name", ""), (c.get("desc") or "").strip(),
                                    int(p) if p.lstrip("-").isdigit() else None, c.get("retired") == "true"))
                seen.add(c.get("code"))
    return {n: t for n, t in lists.items() if t.codes}


def load(roots: list[Path]) -> dict[str, Typelist]:
    out: dict[str, Typelist] = {}
    for root in roots:
        for name, t in _read(root).items():
            out.setdefault(name, t)
    return out


def users(lineage: list[dict[str, str]]) -> dict[str, list[tuple[str, str]]]:
    """Typelist name -> (table, column) of every typekey column that uses it."""
    out: dict[str, list[tuple[str, str]]] = {}
    for r in lineage:
        if r["kind"] == "type key" and r["target"]:
            out.setdefault(r["target"], []).append((r["table"], r["column"]))
    return out


def table_name(prefix: str, typelist: str) -> str:
    return f"{prefix}_{typelist.lower()}"


def _literal(v: object) -> str:
    if v is None:
        return "NULL"
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v) if isinstance(v, int) else _quote(str(v))


def postgres_sql(lists: dict[str, Typelist], prefix: str, lineage: list[dict[str, str]]) -> str:
    creates, fks = [], []
    used = users(lineage)
    for t in lists.values():
        tn = table_name(prefix, t.name)
        sql = (f"create table {tn} (\n  typecode varchar(50) primary key,\n  name text,\n  description text,\n"
               f"  priority integer,\n  retired boolean\n);\n")
        sql += f"comment on table {tn} is {_quote(f'Typelist {t.name}: {t.description}'.strip())};\n"
        values = ",\n".join("(" + ", ".join(_literal(v) for v in (c.code, c.name, c.description, c.priority, c.retired)) + ")"
                            for c in t.codes)
        sql += f"insert into {tn} (typecode, name, description, priority, retired) values\n{values};\n"
        creates.append(sql)
        fks += [f"alter table {table} add foreign key ({column}) references {tn} (typecode);"
                for table, column in used.get(t.name, [])]
    return "\n".join(creates) + "\n" + "\n".join(fks) + "\n"


def lineage(lists: dict[str, Typelist], database: str, prefix: str, source: list[dict[str, str]]) -> list[dict[str, str]]:
    used = users(source)
    rows = []
    for t in lists.values():
        tn = table_name(prefix, t.name)
        using = ", ".join(f"{a}.{b}" for a, b in used.get(t.name, [])) or "no typekey column"
        for col, kind, desc in (("typecode", "key", "Code of the typelist value"), ("name", "attribute", "Display name"),
                                ("description", "attribute", "Description of the value"),
                                ("priority", "attribute", "Sort order"), ("retired", "attribute", "Value no longer used")):
            rows.append({"database": database, "table": tn, "column": col, "source_id": f"{t.name}.{col}",
                         "source_name": col, "entity": t.name, "type": "text", "kind": kind, "target": "",
                         "platform": "", "extension": "", "description": desc,
                         "entity_description": f"Typelist {t.name}: {t.description} Used by: {using}.",
                         "subject_area": "Typelists"})
    return rows


def main(database: str, prefix: str, lineage_csv: Path, out_dir: Path, roots: list[Path], used_only: bool) -> None:
    source = list(csv.DictReader(open(lineage_csv, encoding="utf-8")))
    lists = load(roots)
    if used_only:
        lists = {n: t for n, t in lists.items() if n in users(source)}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{database}-typelists.sql").write_text(postgres_sql(lists, prefix, source))
    rows = lineage(lists, database, prefix, source)
    with open(out_dir / "typelists-columns.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    used = users(source)
    (out_dir / "typelists.json").write_text(json.dumps(
        [{**asdict(t), "table": table_name(prefix, t.name), "used_by": [f"{a}.{b}" for a, b in used.get(t.name, [])]}
         for t in lists.values()], indent=1))
    referenced = set(used)
    print(f"{len(lists)} typelists with codes, {sum(len(t.codes) for t in lists.values())} codes; "
          f"{len(referenced & set(lists))} of {len(referenced)} referenced typelists have codes")


if __name__ == "__main__":
    flags = [a for a in sys.argv[1:] if a.startswith("--")]
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(args[0], args[1], Path(args[2]), Path(args[3]), [Path(a) for a in args[4:]], "--used-only" in flags)
