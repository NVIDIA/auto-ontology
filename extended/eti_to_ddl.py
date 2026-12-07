# ABOUTME: Turns Guidewire entity metadata (.eti entities and subtypes, .etx extensions) into a Postgres schema plus lineage.
# ABOUTME: Used for ContactManager 10 (TrainingApp); subtypes and extensions fold into their supertype's table.
# SPDX-License-Identifier: Apache-2.0
"""Usage: python eti_to_ddl.py <configuration module dir> <database> <out dir>

Reads <dir>/config/**/entity/*.eti and *.etx. Persistent entities (with a table) become tables;
subtypes live in their nearest table-owning supertype, as in Guidewire's own physical model;
non-persistent entities (search criteria and the like) are skipped. Columns, typekeys and
foreign keys become columns; arrays and one-to-ones are relationships held by the other side.
Typelist codes (from the .tti/.ttx files) go into the typekey column comments.
"""

from __future__ import annotations

import csv
import glob
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

from policycenter_to_ddl import TYPELIST_CODES_SHOWN, _quote, typelist_codes

PG_TYPES = {
    "datetime": "timestamp", "dateonly": "date", "integer": "integer", "positiveinteger": "integer",
    "nonnegativeinteger": "integer", "longint": "bigint", "bit": "boolean", "decimal": "numeric",
    "money": "numeric(18,2)", "nonnegativemoney": "numeric(18,2)", "currencyamount": "numeric(18,2)",
    "percentage": "numeric", "blob": "bytea", "year": "integer",
}


# Guidewire platform tables (statistics, upgrade, bulk load, leases, queues, messaging, admin plumbing):
# no business meaning, so they are left out of the business schema and counted instead.
PLATFORM_PATTERNS = (
    "datadist", "sizecntdd", "upgrade", "load", "lease", "workitem", "workqueue", "workerc", "archive", "batch",
    "dbstats", "dbms", "dbperf", "dbconsist", "databaseupdate", "tableupdatestats", "message", "instrumented",
    "sequence", "maxkey", "tmp", "profiler", "cachestats", "scheduledjob", "systemparameter", "encrypted",
    "frozenset", "transactionid", "typecode", "clustermember", "destination", "rolling", "datachange", "datagen",
    "customdd", "domaingraph", "purgedroot", "pddestruct", "userbackup", "usersettings", "useruipreferences",
    "ilconfig", "ilelement", "inboundhistory", "workflow", "processhistory", "broadcast", "privilege", "parameter",
    "trackedchange", "credential", "fingerprint", "datebinned", "analysisdatadist", "viewedcontact", "workitemset",
    "dynamic_assign", "_assign", "zone_link", "region_zone", "holiday_", "businessweek_", "flagentry",
    "pendingcontactchange", "duplicatecontact", "mergedcontactpair", "contactdestructionreq", "usergroupstats",
)


# Postgres reserved key words (they cannot be bare table or column names); source schemas use several of them.
RESERVED = {
    "all", "analyse", "analyze", "and", "any", "array", "as", "asc", "asymmetric", "authorization", "binary", "both",
    "case", "cast", "check", "collate", "collation", "column", "concurrently", "constraint", "create", "cross",
    "current_catalog", "current_date", "current_role", "current_schema", "current_time", "current_timestamp",
    "current_user", "default", "deferrable", "desc", "distinct", "do", "else", "end", "except", "false", "fetch", "for",
    "foreign", "freeze", "from", "full", "grant", "group", "having", "ilike", "in", "initially", "inner", "intersect",
    "into", "is", "isnull", "join", "lateral", "leading", "left", "like", "limit", "localtime", "localtimestamp",
    "natural", "not", "notnull", "null", "offset", "on", "only", "or", "order", "outer", "overlaps", "placing",
    "primary", "references", "returning", "right", "select", "session_user", "similar", "some", "symmetric",
    "system_user", "table", "tablesample", "then", "to", "trailing", "true", "union", "unique", "user", "using",
    "variadic", "verbose", "when", "where", "window", "with",
}


def ident(name: str) -> str:
    return f'"{name}"' if name in RESERVED else name


def platform_table(name: str) -> bool:
    return any(p in name for p in PLATFORM_PATTERNS)


@dataclass
class Field:
    name: str
    column: str
    kind: str
    pg_type: str
    target: str
    description: str
    owner: str
    extension: bool = False
    target_table: str = ""


@dataclass
class Table:
    name: str
    entity: str
    description: str
    fields: list[Field] = field(default_factory=list)


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _fields(root: ET.Element, owner: str, extension: bool) -> list[Field]:
    out = []
    for el in root:
        tag, name, desc = _local(el.tag), el.get("name", ""), (el.get("desc") or "").strip()
        if tag == "column":
            out.append(Field(name, (el.get("columnName") or name).lower(), "attribute",
                             PG_TYPES.get(el.get("type", ""), "text"), "", desc, owner, extension))
        elif tag == "typekey":
            out.append(Field(name, (el.get("columnName") or name).lower(), "type key", "varchar(50)",
                             el.get("typelist", ""), desc, owner, extension))
        elif tag in ("foreignkey", "edgeForeignKey"):
            out.append(Field(name, (el.get("columnName") or f"{name}ID").lower(), "foreign key", "bigint",
                             el.get("fkentity", ""), desc, owner, extension))
    return out


def load(module: Path) -> dict[str, Table]:
    """Table name -> table, with subtype and extension fields folded in."""
    docs = []
    for path in sorted(glob.glob(str(module / "config/**/entity/*.et[ix]"), recursive=True)):
        try:
            docs.append((Path(path), ET.parse(path).getroot()))
        except ET.ParseError:
            continue
    tables: dict[str, Table] = {}
    entity_table: dict[str, str] = {}
    supertype: dict[str, str] = {}
    for path, root in docs:
        kind, entity = _local(root.tag), root.get("entity", "")
        if kind == "entity" and root.get("table"):
            t = tables.setdefault(root.get("table").lower(), Table(root.get("table").lower(), entity, (root.get("desc") or "").strip()))
            entity_table[entity] = t.name
            t.fields += _fields(root, entity, path.suffix == ".etx" or "extensions" in path.parts)
        elif kind == "subtype":
            supertype[entity] = root.get("supertype", "")

    def home(entity: str) -> str | None:
        seen = set()
        while entity not in entity_table and entity in supertype and entity not in seen:
            seen.add(entity)
            entity = supertype[entity]
        return entity_table.get(entity)

    for path, root in docs:
        kind, entity = _local(root.tag), root.get("entity") or root.get("entityName", "")
        ext = path.suffix == ".etx" or "extensions" in path.parts
        if kind == "subtype" and home(entity):
            tables[home(entity)].fields += _fields(root, entity, ext)
        elif kind == "extension" and home(entity):
            tables[home(entity)].fields += _fields(root, entity, True)
    for t in tables.values():
        seen: set[str] = set()
        t.fields = [f for f in t.fields if not (f.column in seen or seen.add(f.column))]
        for f in t.fields:
            if f.kind == "foreign key":
                f.target_table = home(f.target) or ""
    return tables


def postgres_sql(tables: dict[str, Table]) -> str:
    creates, fks = [], []
    for t in tables.values():
        tn = ident(t.name)
        lines = ["  id bigint primary key"] + [f"  {ident(f.column)} {f.pg_type}" for f in t.fields if f.column != "id"]
        sql = f"create table {tn} (\n" + ",\n".join(lines) + "\n);\n"
        if t.description:
            sql += f"comment on table {tn} is {_quote(t.description)};\n"
        sql += "".join(f"comment on column {tn}.{ident(f.column)} is {_quote(f.description)};\n"
                       for f in t.fields if f.description and f.column != "id")
        creates.append(sql)
        fks += [f"alter table {tn} add foreign key ({ident(f.column)}) references {ident(f.target_table)} (id);"
                for f in t.fields if f.kind == "foreign key" and f.target_table]
    return "\n".join(creates) + "\n" + "\n".join(fks) + "\n"


def _with_codes(f: Field, codes: dict[str, list[str]]) -> str:
    if f.kind != "type key" or not codes.get(f.target):
        return f.description
    values = codes[f.target]
    more = f" (+{len(values) - TYPELIST_CODES_SHOWN} more)" if len(values) > TYPELIST_CODES_SHOWN else ""
    return f"Typelist {f.target}: {', '.join(values[:TYPELIST_CODES_SHOWN])}{more}. {f.description}".strip()


def lineage(tables: dict[str, Table], database: str, codes: dict[str, list[str]]) -> list[dict[str, str]]:
    rows = []
    for t in tables.values():
        rows.append({"database": database, "table": t.name, "column": "id", "source_id": f"{t.entity}.ID",
                     "source_name": "ID", "entity": t.entity, "type": "bigint", "kind": "key", "target": "",
                     "platform": "", "extension": "", "description": "Internally managed primary key",
                     "entity_description": t.description, "subject_area": t.entity})
        for f in t.fields:
            if f.column == "id":
                continue
            rows.append({"database": database, "table": t.name, "column": f.column, "source_id": f"{f.owner}.{f.name}",
                         "source_name": f.name, "entity": t.entity, "type": f.pg_type, "kind": f.kind,
                         "target": f.target, "platform": "", "extension": "yes" if f.extension else "",
                         "description": _with_codes(f, codes), "entity_description": t.description,
                         "subject_area": t.entity})
    return rows


def main(module: Path, database: str, out_dir: Path) -> None:
    every = load(module)
    tables = {n: t for n, t in every.items() if not platform_table(n)}
    for t in tables.values():
        for f in t.fields:
            if f.target_table and f.target_table not in tables:
                f.target_table = ""
    print(f"left out {len(every) - len(tables)} platform tables: {sorted(set(every) - set(tables))}")
    codes = typelist_codes(module)
    rows = lineage(tables, database, codes)
    out_dir.mkdir(parents=True, exist_ok=True)
    sql = postgres_sql(tables)
    (out_dir / f"{database}.sql").write_text(sql)
    with open(out_dir / "columns.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    kinds: dict[str, int] = {}
    for r in rows:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    print(f"{len(tables)} tables, {len(rows)} columns {kinds}, {sql.count('add foreign key')} foreign keys, {len(codes)} typelists")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
