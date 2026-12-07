# ABOUTME: Turns the PolicyCenter 10 generated data dictionary into a Postgres schema (empty tables, real keys, comments).
# ABOUTME: Also writes a lineage CSV: one row per column with entity, field, kind, FK target, typelist and platform flag.
# SPDX-License-Identifier: Apache-2.0
"""Usage: python policycenter_to_ddl.py <Policycenter clone dir> <out dir>

Reads build/dictionary/data/data/db/*.html (one page per entity and table) and the typelist
definitions (*.tti, *.ttx) for code values. Writes guidewire_pc.sql and columns.csv.
"""

from __future__ import annotations

import csv
import glob
import html
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from standards_to_ddl import unique_names

TYPELIST_CODES_SHOWN = 12

POSTGRES_TYPES = {
    "key": "bigint",
    "foreign key": "bigint",
    "softentityreference": "bigint",
    "longint": "bigint",
    "integer": "integer",
    "positiveinteger": "integer",
    "nonnegativeinteger": "integer",
    "lockingcolumn": "integer",
    "year": "integer",
    "bit": "boolean",
    "datetime": "timestamp",
    "dateonly": "date",
    "decimal": "numeric",
    "money": "numeric(18,2)",
    "nonnegativemoney": "numeric(18,2)",
    "ratinglinebasisamount": "numeric",
    "rate": "numeric",
    "percentage": "numeric",
    "percentagedec": "numeric",
    "longpercentage": "numeric",
    "type key": "varchar(50)",
    "blob": "bytea",
}


@dataclass
class Field:
    name: str
    kind: str
    column: str
    size: int | None
    target: str | None
    nullable: bool
    description: str
    extension: bool = False


@dataclass
class Entity:
    name: str
    table: str
    description: str
    columns: list[Field] = field(default_factory=list)


def _text(fragment: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", fragment))).strip()


def parse_page(page: str) -> Entity:
    """One generated dictionary page: entity name, physical table, description and its Fields section."""
    title = re.search(r'class="pagetitle">(.*?)</div>', page, re.S).group(1)
    name = _text(title.split("<span")[0])
    table = re.search(r'class="entityname">\(([A-Za-z0-9_]+)\)', title).group(1)
    box = re.search(r'class="refbox_inner"[^>]*>(.*?)</div>', page, re.S)
    entity = Entity(name, table, _text(box.group(1)) if box else "")
    section = page.split('<div class="arraysbox">Fields</div>', 1)[-1]
    section = section.split('<div class="arraysbox">', 1)[0]
    for block in section.split('<p class="column">')[1:]:
        title_match = re.search(r'class="(coltitle|exttitle)">(.*?)</span>', block, re.S)
        col = _text(title_match.group(2))
        desc_html = re.search(r'class="titleDesc">(.*?)</span>&nbsp;', block, re.S).group(1)
        type_text = _text(desc_html)
        target = re.search(r"\bto\s+(\w+)\s*$", type_text)
        kind = re.sub(r"\s+to\s+\w+\s*$", "", type_text)
        size = re.search(r"\((\d+)\)", kind)
        kind = re.sub(r"\s*\(.*$", "", kind).strip()
        flags = _text(re.search(r'class = "spaceandsize">(.*?)</span>\s*<br>', block, re.S).group(1))
        physical = re.search(r"database column: (\w+)", flags)
        description = re.search(r'class="desc">(.*?)</span>', block, re.S)
        entity.columns.append(
            Field(
                name=col,
                kind=kind,
                column=physical.group(1) if physical else col,
                size=int(size.group(1)) if size else None,
                target=target.group(1) if target else None,
                nullable="non-null" not in flags and kind != "key",
                description=_text(description.group(1)) if description else "",
                extension=title_match.group(1) == "exttitle",
            )
        )
    return entity


def postgres_type(f: Field) -> str:
    if f.kind in POSTGRES_TYPES:
        return POSTGRES_TYPES[f.kind]
    return f"varchar({f.size})" if f.size and f.size <= 10485760 else "text"


def _quote(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


def resolve_table(entity: str, tables: dict[str, str], supertypes: dict[str, str]) -> str | None:
    """Physical table of *entity*; a subtype lives in its nearest supertype's table."""
    seen = set()
    while entity not in tables and entity in supertypes and entity not in seen:
        seen.add(entity)
        entity = supertypes[entity]
    return tables.get(entity)


def supertype_map(root: Path) -> dict[str, str]:
    """Subtype entity -> supertype entity, from the .eti/.etx metadata."""
    out = {}
    for path in glob.glob(str(root / "**/config/**/*.et[ix]"), recursive=True):
        try:
            el = ET.parse(path).getroot()
        except ET.ParseError:
            continue
        if el.tag.endswith("subtype") and el.get("entity") and el.get("supertype"):
            out[el.get("entity")] = el.get("supertype")
    return out


def table_ddl(
    e: Entity,
    tables: dict[str, str],
    codes: dict[str, list[str]],
    supertypes: dict[str, str] | None = None,
) -> tuple[str, list[str]]:
    """CREATE TABLE with comments, and the FOREIGN KEY statements to run once every table exists."""
    table = e.table.lower()
    names = unique_names([f.column.lower() for f in e.columns])
    lines, comments, fks = [], [], []
    for f, col in zip(e.columns, names):
        if f.kind == "key":
            lines.append(f"  {col} bigint primary key")
            continue
        lines.append(f"  {col} {postgres_type(f)}{'' if f.nullable else ' not null'}")
        note = f.description
        if f.kind == "type key" and f.target:
            values = codes.get(f.target, [])
            shown = ", ".join(values[:TYPELIST_CODES_SHOWN])
            more = f" (+{len(values) - TYPELIST_CODES_SHOWN} more)" if len(values) > TYPELIST_CODES_SHOWN else ""
            note = f"Typelist {f.target}: {shown}{more}. {note}".strip()
        if f.kind == "foreign key" and f.target:
            target = resolve_table(f.target, tables, supertypes or {})
            if target:
                fks.append(f"alter table {table} add foreign key ({col}) references {target.lower()} (id);")
            note = f"Foreign key to {f.target}. {note}".strip()
        if note:
            comments.append(f"comment on column {table}.{col} is {_quote(note)};")
    sql = f"create table {table} (\n" + ",\n".join(lines) + "\n);\n"
    if e.description:
        sql += f"comment on table {table} is {_quote(e.description)};\n"
    return sql + "\n".join(comments) + "\n", fks


def platform_columns(names: list[list[str]], share: float = 0.5) -> set[str]:
    """Field names present in at least *share* of tables: Guidewire's own bookkeeping columns."""
    counts = Counter(n for cols in names for n in set(cols))
    return {n for n, c in counts.items() if c >= share * len(names)}


def typelist_codes(root: Path) -> dict[str, list[str]]:
    codes: dict[str, list[str]] = {}
    files = glob.glob(str(root / "**/config/**/typelist/*.tti"), recursive=True) + glob.glob(
        str(root / "**/config/**/typelist/*.ttx"), recursive=True
    )
    for path in sorted(files):
        try:
            tree = ET.parse(path)
        except ET.ParseError:
            continue
        name = Path(path).stem
        values = codes.setdefault(name, [])
        for el in tree.iter():
            if el.tag.endswith("typecode") and el.get("code") and el.get("code") not in values:
                values.append(el.get("code"))
    return codes


def main(clone: Path, out_dir: Path) -> None:
    pages = sorted(glob.glob(str(clone / "build/dictionary/data/data/db/*.html")))
    entities = [parse_page(Path(p).read_text(encoding="utf-8", errors="replace")) for p in pages]
    tables = {e.name: e.table for e in entities}
    codes = typelist_codes(clone / "modules/configuration")
    supertypes = supertype_map(clone / "modules/configuration")
    platform = platform_columns([[f.name for f in e.columns] for e in entities], share=0.25)
    creates, fks = [], []
    for e in entities:
        sql, keys = table_ddl(e, tables, codes, supertypes)
        creates.append(sql)
        fks.extend(keys)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "guidewire_pc.sql").write_text("\n".join(creates) + "\n" + "\n".join(fks) + "\n")
    with open(out_dir / "columns.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            ["database", "table", "column", "source_id", "source_name", "entity", "type", "kind",
             "target", "platform", "extension", "description", "entity_description"]
        )
        for e in entities:
            for f, col in zip(e.columns, unique_names([f.column.lower() for f in e.columns])):
                w.writerow(
                    ["guidewire_pc", e.table.lower(), col, f"{e.name}.{f.name}", f.name, e.name,
                     postgres_type(f), f.kind, f.target or "", "yes" if f.name in platform else "", "yes" if f.extension else "",
                     f.description, e.description]
                )
    print(
        f"{len(entities)} tables, {sum(len(e.columns) for e in entities)} columns, {len(fks)} foreign keys, "
        f"{len(codes)} typelists; platform columns: {sorted(platform)}"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
