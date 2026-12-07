# ABOUTME: Turns Guidewire Cloud API OpenAPI specs (ClaimCenter, BillingCenter) into a Postgres schema plus a lineage CSV.
# ABOUTME: One table per business entity; references become FK columns, typekeys coded columns, money amount+currency.
# SPDX-License-Identifier: Apache-2.0
"""Usage: python openapi_to_ddl.py <database> <prefix> <out dir> <spec.json> [spec.json ...]

Follows the GW catalog recipe: drop packaging schemas (*Data, *Response, *Request..., list wrappers),
drop value types (references, typekeys, money, links), fold country and group variants
(Address_US, Address_Group1) and discriminator subtypes (ClaimContact_Person) into their base.
Arrays of entities are relationships held by the child and get no column. The API a schema
first appears in (Claim, Admin, Common ...) is kept as its subject area.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from policycenter_to_ddl import _quote

PACKAGING_SUFFIXES = ("Data", "Response", "Request", "RequestData", "RequestAttributes", "Inclusions")
PACKAGING_FIELDS = {"attributes", "checksum", "id", "links", "method", "refid", "related", "type", "uri", "data",
                    "included", "count", "total", "prev", "next", "self"}
VALUE_TYPES = {"TypeKeyReference", "SimpleReference", "MonetaryAmount", "Links", "Link", "TypeList", "TypeKey"}
_REF = "#/components/schemas/"


@dataclass
class Entity:
    name: str
    api: str
    description: str
    properties: dict[str, dict] = field(default_factory=dict)


@dataclass
class Col:
    name: str
    prop: str
    type: str
    kind: str
    target: str
    description: str


def _ref(spec: dict) -> str:
    """The schema a property points at, directly, through allOf, or (for arrays) through items."""
    for s in [spec, *spec.get("allOf", [])]:
        if "$ref" in s:
            return s["$ref"].removeprefix(_REF)
    return ""


def _base_of(name: str, bases: set[str]) -> str | None:
    head, _, tail = name.partition("_")
    return head if tail and head in bases else None


def business_entities(apis: dict[str, dict[str, dict]], schemas: dict[str, dict]) -> dict[str, Entity]:
    """*apis*: API name -> its schemas (first API wins for a shared schema). *schemas*: all schemas merged."""
    api_of: dict[str, str] = {}
    for api, ss in apis.items():
        for name in ss:
            api_of.setdefault(name, api)

    def packaging(name: str, s: dict) -> bool:
        props = set(s.get("properties") or {})
        return name.endswith(PACKAGING_SUFFIXES) or (bool(props) and props <= PACKAGING_FIELDS)

    candidates = {n: s for n, s in schemas.items()
                  if n not in VALUE_TYPES and not packaging(n, s) and (s.get("properties") or s.get("discriminator"))}
    bases = {n for n in candidates if "_" not in n}
    out: dict[str, Entity] = {}
    for n in sorted(bases):
        s = candidates[n]
        out[n] = Entity(n, api_of.get(n, ""), _clean(s.get("description", "")), dict(s.get("properties") or {}))
    for n in sorted(set(candidates) - bases):
        base = _base_of(n, bases)
        if base:
            for p, spec in (candidates[n].get("properties") or {}).items():
                out[base].properties.setdefault(p, spec)
    return out


def _clean(text: str) -> str:
    return re.sub(r"\s*\(Since [\d.]+\)", "", text or "").replace("`", "").strip()


def _snake(name: str) -> str:
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).lower()


def _scalar_type(spec: dict) -> str:
    t, f = spec.get("type"), spec.get("format", "")
    if t == "boolean":
        return "boolean"
    if t == "integer":
        return "bigint"
    if t == "number" or f == "gw-bigdecimal":
        return "numeric"
    if f == "date-time":
        return "timestamp"
    if f == "date":
        return "date"
    return "text"


def columns(e: Entity, entities: dict[str, Entity]) -> list[Col]:
    cols = [Col("id", "id", "varchar(64)", "key", "", "The unique identifier of the element")]
    for prop, spec in e.properties.items():
        if prop == "id":
            continue
        name = _snake(prop)
        title = spec.get("title", "")
        desc = _clean(spec.get("description", ""))
        desc = f"{title}. {desc}" if title and desc and not desc.lower().startswith(title.lower()) else desc or title
        ref = _ref(spec)
        if spec.get("type") == "array":
            item = _ref(spec.get("items", {}))
            if item in entities or item == "SimpleReference":
                continue
            cols.append(Col(name, prop, "text[]", "array", spec.get("items", {}).get("x-gw-typelist", ""), desc))
        elif ref == "TypeKeyReference" or spec.get("x-gw-typelist"):
            cols.append(Col(name, prop, "varchar(50)", "type key", spec.get("x-gw-typelist", ""), desc))
        elif ref == "SimpleReference":
            cols.append(Col(f"{name}_id", prop, "varchar(64)", "foreign key", spec.get("x-gw-reference-schema", ""), desc))
        elif ref == "MonetaryAmount":
            cols.append(Col(f"{name}_amount", prop, "numeric", "money", "", desc))
            cols.append(Col(f"{name}_currency", prop, "varchar(3)", "money currency", "", f"Currency of {desc[:1].lower() + desc[1:]}"))
        elif ref in entities:
            cols.append(Col(f"{name}_id", prop, "varchar(64)", "foreign key", ref, desc))
        elif ref:
            cols.append(Col(name, prop, "jsonb", "attribute", ref, desc))
        else:
            cols.append(Col(name, prop, _scalar_type(spec), "attribute", "", desc))
    seen: set[str] = set()
    unique = []
    for c in cols:
        if c.name not in seen:
            seen.add(c.name)
            unique.append(c)
    return unique


def table_name(entity: str, prefix: str) -> str:
    return f"{prefix}_{entity.lower()}"


def postgres_sql(entities: dict[str, Entity], prefix: str) -> str:
    creates, fks = [], []
    for e in entities.values():
        t = table_name(e.name, prefix)
        cols = columns(e, entities)
        lines = [f"  {c.name} {c.type}{' primary key' if c.kind == 'key' else ''}" for c in cols]
        sql = f"create table {t} (\n" + ",\n".join(lines) + "\n);\n"
        if e.description:
            sql += f"comment on table {t} is {_quote(e.description)};\n"
        sql += "".join(f"comment on column {t}.{c.name} is {_quote(c.description)};\n" for c in cols if c.description)
        creates.append(sql)
        fks += [f"alter table {t} add foreign key ({c.name}) references {table_name(c.target, prefix)} (id);"
                for c in cols if c.kind == "foreign key" and c.target in entities]
    return "\n".join(creates) + "\n" + "\n".join(fks) + "\n"


def lineage(entities: dict[str, Entity], database: str, prefix: str) -> list[dict[str, str]]:
    return [
        {"database": database, "table": table_name(e.name, prefix), "column": c.name, "source_id": f"{e.name}.{c.prop}",
         "source_name": c.prop, "entity": e.name, "type": c.type, "kind": c.kind, "target": c.target, "platform": "",
         "extension": "", "description": c.description, "entity_description": e.description,
         "subject_area": f"{e.api} API"}
        for e in entities.values() for c in columns(e, entities)
    ]


def main(database: str, prefix: str, out_dir: Path, specs: list[Path]) -> None:
    apis: dict[str, dict[str, dict]] = {}
    for p in specs:
        api = re.search(r"\d{6}-(.+)-API", p.name).group(1)
        apis[api] = json.loads(p.read_text())["components"]["schemas"]
    merged: dict[str, dict] = {}
    for ss in apis.values():
        for n, s in ss.items():
            merged.setdefault(n, s)
    entities = business_entities(apis, merged)
    rows = lineage(entities, database, prefix)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{database}.sql").write_text(postgres_sql(entities, prefix))
    with open(out_dir / "columns.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    kinds: dict[str, int] = {}
    for r in rows:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    print(f"{len(entities)} tables, {len(rows)} columns {kinds}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], Path(sys.argv[3]), [Path(a) for a in sys.argv[4:]])
