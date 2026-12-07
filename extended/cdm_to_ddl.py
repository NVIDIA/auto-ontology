# ABOUTME: Turns the Microsoft CDM Property and Casualty entity files into a Postgres schema, option-set code tables and lineage.
# ABOUTME: Option sets (listLookup with default values) become code tables; polymorphic references stay plain uuid columns.
# SPDX-License-Identifier: Apache-2.0
"""Usage: python cdm_to_ddl.py <database> <out dir> <CDM entity folder>

The folder holds the unversioned <Entity>.cdm.json files and the *.manifest.cdm.json that lists them. Each entity
becomes cdm_<entity>, each attribute a column named in snake case. Attributes with purpose identifiedBy are primary
keys, simple entity references foreign keys, polymorphic references (several possible targets) plain uuid columns
whose comment lists the targets. A listLookup attribute with default values is an option set: it gets a code table
cdm_<entity>_<attribute>_codes and a "type key" lineage row pointing at it. statecode and statuscode keep their option
values out of the schema and stay smallint system columns, like the other Dynamics bookkeeping columns and the
*_Base currency twins. Writes <database>.sql, columns.csv and typelists.json.
"""

from __future__ import annotations

import csv
import glob
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from eti_to_ddl import ident
from openapi_to_ddl import _clean, _snake
from policycenter_to_ddl import _quote

PREFIX = "cdm"
MAX_IDENT = 63
SCALAR_TYPES = {"integer": "integer", "decimal": "numeric", "currency": "numeric(19,4)", "date": "date",
                "dateTime": "timestamptz", "boolean": "boolean", "entityId": "uuid"}
SYSTEM_COLUMNS = ("createdOn", "modifiedOn", "statecode", "statuscode", "importSequenceNumber", "overriddenCreatedOn",
                  "timeZoneRuleVersionNumber", "UTCConversionTimeZoneCode")
STATE_COLUMNS = ("statecode", "statuscode")
VALUES_SHOWN = 25
# First matching rule wins; entities matching none are party entities.
SUBJECT_AREAS = (
    (re.compile(r"Claim|^Payment"), "Claim"),
    (re.compile(r"Asset"), "Asset"),
    (re.compile(r"Coverage|ExclusionInclusion|CauseOfLoss|^TermDocument"), "Coverage"),
    (re.compile(r"^(Country|StateProvince|DetailType)$"), "Reference"),
    (re.compile(r"^Policy|LOB|^Document"), "Policy"),
)


@dataclass
class Entity:
    name: str
    description: str
    members: list[dict]


@dataclass
class Col:
    name: str
    source: str
    display: str
    type: str
    kind: str
    target: str
    description: str
    codes: list[tuple[int, str, int]]


def parse(doc: dict) -> Entity:
    e = doc["definitions"][0]
    members = [m for ha in e["hasAttributes"] for m in ha["attributeGroupReference"]["members"]]
    return Entity(e["entityName"], _clean(e.get("description", "")), members)


def load(folder: Path) -> dict[str, Entity]:
    """The entities the folder's manifest lists, in manifest order."""
    (manifest,) = glob.glob(str(folder / "*.manifest.cdm.json"))
    out = {}
    for ref in json.loads(Path(manifest).read_text())["entities"]:
        e = parse(json.loads((folder / ref["entityPath"].split("/")[0]).read_text()))
        out[e.name] = e
    return out


def subject_area(entity: str) -> str:
    return next((area for rule, area in SUBJECT_AREAS if rule.search(entity)), "Party")


def pg_type(m: dict) -> str:
    t = m["dataType"]
    t = t["dataTypeReference"] if isinstance(t, dict) else t
    if t == "string":
        return f"varchar({m.get('maximumLength', 255)})"
    if t == "listLookup":
        return "integer"
    if t not in SCALAR_TYPES:
        raise ValueError(f"{m['name']}: no Postgres type for CDM data type {t}")
    return SCALAR_TYPES[t]


def option_values(m: dict) -> list[tuple[int, str, int]]:
    """(code, label, display order) of a listLookup attribute's default values; empty for any other attribute."""
    t = m["dataType"]
    if not isinstance(t, dict):
        return []
    return [(int(v[2]), v[1], int(v[3])) for trait in t.get("appliedTraits", []) if trait["traitReference"] == "does.haveDefault"
            for arg in trait["arguments"] for v in arg["entityReference"]["constantValues"]]


def _column_name(attribute: str) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", _snake(attribute)).strip("_")[:MAX_IDENT]


def table_name(entity: str) -> str:
    return f"{PREFIX}_{_snake(entity)}"[:MAX_IDENT]


def codes_table_name(entity: str, attribute: str) -> str:
    return f"{PREFIX}_{_snake(entity)}_{_column_name(attribute)}_codes"


def _values_text(codes: list[tuple[int, str, int]]) -> str:
    shown = "; ".join(f"{code} = {label}" for code, label, _ in codes[:VALUES_SHOWN])
    return f"Values: {shown}{' ...' if len(codes) > VALUES_SHOWN else ''}."


def comment(c: Col) -> str:
    """The column description, followed by its option values when it is an option set."""
    return f"{c.description} {_values_text(c.codes)}".strip() if c.codes else c.description


def columns(e: Entity, es: dict[str, Entity]) -> list[Col]:
    cols = []
    for m in e.members:
        name, desc = m["name"], _clean(m.get("description", ""))
        pg, kind, target, codes = pg_type(m), "attribute", "", []
        source = m.get("entity", {}).get("source")
        if name in STATE_COLUMNS:
            pg = "smallint"
        elif m.get("purpose") == "identifiedBy":
            kind = "key"
        elif option_values(m):
            kind, codes = "type key", option_values(m)
            target = codes_table_name(e.name, name)
        elif isinstance(source, str) and source in es:
            kind, target = "foreign key", source
        elif isinstance(source, dict):
            options = [a["entity"]["source"] for a in source["entityReference"]["hasAttributes"]]
            desc = f"{desc} Polymorphic reference to one of: {', '.join(options)}.".strip()
        if name in SYSTEM_COLUMNS or name.endswith("_Base"):
            kind = "system"
        cols.append(Col(_column_name(name), name, m.get("displayName", name), pg, kind, target, desc, codes))
    return cols


def _key_column(e: Entity) -> str:
    return ident(next(_column_name(m["name"]) for m in e.members if m.get("purpose") == "identifiedBy"))


def _insert(table: str, codes: list[tuple[int, str, int]]) -> str:
    rows = ",\n".join(f"({code}, {_quote(label)})" for code, label, _ in codes)
    return f"insert into {table} (code, label) values\n{rows};\n"


def postgres_sql(es: dict[str, Entity]) -> str:
    code_tables, creates, fks = [], [], []
    for e in es.values():
        t, cols = table_name(e.name), columns(e, es)
        lines = [f"  {ident(c.name)} {c.type}{' primary key' if c.kind == 'key' else ''}" for c in cols]
        sql = f"create table {t} (\n" + ",\n".join(lines) + "\n);\n"
        if e.description:
            sql += f"comment on table {t} is {_quote(e.description)};\n"
        sql += "".join(f"comment on column {t}.{ident(c.name)} is {_quote(comment(c))};\n" for c in cols if comment(c))
        creates.append(sql)
        for c in cols:
            if c.kind == "foreign key":
                fks.append(f"alter table {t} add foreign key ({ident(c.name)}) references {table_name(c.target)} "
                           f"({_key_column(es[c.target])});")
            elif c.kind == "type key":
                ct = c.target
                code_tables.append(
                    f"create table {ct} (\n  code integer primary key,\n  label text\n);\n"
                    f"comment on table {ct} is {_quote(f'Option set of {e.name}.{c.source}: {c.description}'.strip())};\n"
                    + _insert(ct, c.codes))
                fks.append(f"alter table {t} add foreign key ({ident(c.name)}) references {ct} (code);")
    return "\n".join(code_tables + creates) + "\n" + "\n".join(fks) + "\n"


def lineage(es: dict[str, Entity], database: str) -> list[dict[str, str]]:
    return [
        {"database": database, "table": table_name(e.name), "column": c.name, "source_id": f"{e.name}.{c.source}",
         "source_name": c.display, "entity": e.name, "type": c.type, "kind": c.kind, "target": c.target,
         "platform": "yes" if c.kind == "system" else "", "extension": "", "description": comment(c),
         "entity_description": e.description, "subject_area": subject_area(e.name)}
        for e in es.values() for c in columns(e, es)
    ]


def typelists(es: dict[str, Entity]) -> list[dict]:
    return [
        {"name": f"{e.name}_{c.source}", "description": c.description,
         "codes": [{"code": str(code), "name": label, "description": label, "priority": order, "retired": False}
                   for code, label, order in c.codes],
         "table": c.target, "used_by": [f"{table_name(e.name)}.{c.name}"]}
        for e in es.values() for c in columns(e, es) if c.kind == "type key"
    ]


def main(database: str, out_dir: Path, folder: Path) -> None:
    es = load(folder)
    names = [table_name(e) for e in es] + [t["table"] for t in typelists(es)]
    assert len(names) == len(set(names)), "table name collision"
    assert all(len(n) <= MAX_IDENT for n in names), "table name too long"
    rows = lineage(es, database)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{database}.sql").write_text(postgres_sql(es))
    with open(out_dir / "columns.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lists = typelists(es)
    (out_dir / "typelists.json").write_text(json.dumps(lists, indent=1))
    kinds: dict[str, int] = {}
    for r in rows:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    print(f"{len(es)} entities -> {len(es)} tables, {len(rows)} columns {kinds}; "
          f"{len(lists)} code tables, {sum(len(t['codes']) for t in lists)} codes")


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
