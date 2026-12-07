# ABOUTME: Turns the OMG P&C logical data model 1.0 (SQL Server DDL plus CWM XMI definitions) into a Postgres schema.
# ABOUTME: Also writes a lineage CSV: one row per column with entity, attribute, kind, FK target, definition and subject area.
# SPDX-License-Identifier: Apache-2.0
"""Usage: python omg_pc_to_ddl.py <E-OMG-PC-SQLServer.ddl> <E-OMG-PC-LogicalDataModel.xmi> <out dir>

The DDL gives tables, columns, types and keys; the XMI gives a definition for every entity and
attribute and the subject areas (A1 Party ... D1 Product Coverage Reference) each entity sits in.
Names are emitted unquoted, so Postgres and Auto-Ontology see them in lower case.
"""

from __future__ import annotations

import csv
import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

from policycenter_to_ddl import _quote

DATABASE = "omg_pc"
_XER = "{http://org.omg.java.cwmx.foundation/CWMXER}"


@dataclass
class Column:
    name: str
    type: str
    nullable: bool


@dataclass
class Table:
    name: str
    columns: list[Column] = field(default_factory=list)
    primary_key: list[str] = field(default_factory=list)
    foreign_keys: list[tuple[list[str], str, list[str]]] = field(default_factory=list)


@dataclass
class Entity:
    name: str
    description: str
    attributes: dict[str, tuple[str, str]]
    subject_areas: list[str]


def name_key(name: str) -> str:
    """Joins DDL names (Policy_Coverage_Part) to XMI names (POLICY COVERAGE PART)."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _names(text: str) -> list[str]:
    return [n.strip().removesuffix(" ASC").strip() for n in text.split(",")]


def parse_ddl(text: str) -> list[Table]:
    tables = []
    for name, body in re.findall(r"CREATE TABLE (\w+)\s*\((.*?)\)\s*\ngo", text, re.S):
        t = Table(name)
        for line in body.splitlines():
            if m := re.match(r"\s*PRIMARY KEY \(([^)]*)\)", line):
                t.primary_key = _names(m.group(1))
            elif m := re.match(r"\s*FOREIGN KEY \(([^)]*)\) REFERENCES (\w+)\(([^)]*)\)", line):
                t.foreign_keys.append((_names(m.group(1)), m.group(2), _names(m.group(3))))
            elif m := re.match(r"\s*(\w+)\s+(\w+(?:\([\d,\s]+\))?)\s+(NOT NULL|NULL)", line):
                t.columns.append(Column(m.group(1), m.group(2), m.group(3) == "NULL"))
        tables.append(t)
    return tables


def column_kind(t: Table, column: str) -> str:
    """Foreign keys are relationships; a surrogate *_Identifier key is "key"; natural key parts (codes, dates) are attributes."""
    if any(column in cols for cols, _, _ in t.foreign_keys):
        return "foreign key"
    return "key" if column in t.primary_key and column.endswith("_Identifier") else "attribute"


def fk_target(t: Table, column: str) -> str:
    return next((ref for cols, ref, _ in t.foreign_keys if column in cols), "")


def parse_xmi(text: str) -> dict[str, Entity]:
    root = ET.fromstring(text)
    areas: dict[str, list[str]] = {}
    for sa in root.iter(_XER + "SubjectArea"):
        for el in sa.iter():
            if el.get("xmi.idref"):
                areas.setdefault(el.get("xmi.idref"), []).append(sa.get("name"))
    out = {}
    for e in root.iter(_XER + "Entity"):
        attrs = {name_key(a.get("name")): (a.get("name"), (a.get("shortDescription") or "").strip())
                 for a in e.iter(_XER + "Attribute")}
        out[name_key(e.get("name"))] = Entity(
            e.get("name"), (e.get("shortDescription") or "").strip(), attrs, areas.get(e.get("xmi.id"), [])
        )
    return out


def postgres_type(sqlserver: str) -> str:
    return "timestamp" if sqlserver.lower() == "datetime" else sqlserver.lower()


def _cols(names: list[str]) -> str:
    return ", ".join(n.lower() for n in names)


def postgres_sql(tables: list[Table], entities: dict[str, Entity]) -> str:
    creates, fks = [], []
    for t in tables:
        e = entities.get(name_key(t.name))
        lines = [f"  {c.name.lower()} {postgres_type(c.type)}{'' if c.nullable else ' not null'}" for c in t.columns]
        if t.primary_key:
            lines.append(f"  primary key ({_cols(t.primary_key)})")
        sql = f"create table {t.name.lower()} (\n" + ",\n".join(lines) + "\n);\n"
        if e and e.description:
            sql += f"comment on table {t.name.lower()} is {_quote(e.description)};\n"
        for c in t.columns:
            _, desc = e.attributes.get(name_key(c.name), ("", "")) if e else ("", "")
            if desc:
                sql += f"comment on column {t.name.lower()}.{c.name.lower()} is {_quote(desc)};\n"
        creates.append(sql)
        fks += [f"alter table {t.name.lower()} add foreign key ({_cols(cols)}) references {ref.lower()} ({_cols(refcols)});"
                for cols, ref, refcols in t.foreign_keys]
    return "\n".join(creates) + "\n" + "\n".join(fks) + "\n"


def lineage(tables: list[Table], entities: dict[str, Entity]) -> list[dict[str, str]]:
    rows = []
    for t in tables:
        e = entities.get(name_key(t.name))
        for c in t.columns:
            attr, desc = e.attributes.get(name_key(c.name), (c.name, "")) if e else (c.name, "")
            rows.append({
                "database": DATABASE, "table": t.name.lower(), "column": c.name.lower(),
                "source_id": f"{t.name}.{attr}", "source_name": attr, "entity": t.name,
                "type": c.type, "kind": column_kind(t, c.name), "target": fk_target(t, c.name),
                "platform": "", "extension": "", "description": desc,
                "entity_description": e.description if e else "",
                "subject_area": e.subject_areas[0] if e and e.subject_areas else "unassigned",
            })
    return rows


def main(ddl: Path, xmi: Path, out_dir: Path) -> None:
    tables = parse_ddl(ddl.read_text(encoding="utf-8"))
    entities = parse_xmi(xmi.read_text(encoding="utf-8"))
    rows = lineage(tables, entities)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{DATABASE}.sql").write_text(postgres_sql(tables, entities))
    with open(out_dir / "columns.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    described = sum(bool(r["description"]) for r in rows)
    print(f"{len(tables)} tables, {len(rows)} columns ({described} with a definition), "
          f"{sum(len(t.foreign_keys) for t in tables)} foreign keys; "
          f"tables without an XMI entity: {[t.name for t in tables if name_key(t.name) not in entities]}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
