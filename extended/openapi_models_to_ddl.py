# ABOUTME: Turns plain OpenAPI/Swagger model schemas (InsuranceNow, Socotra, BriteCore) into a Postgres schema plus lineage.
# ABOUTME: Request/Response/Data/Ref/-def/_N variants fold into one entity; list, error, search and operation payloads drop.
# SPDX-License-Identifier: Apache-2.0
"""Usage: python openapi_models_to_ddl.py <database> <prefix> <out dir> <api name>=<spec.json> ...

Unlike Guidewire's Cloud API (openapi_to_ddl.py), these specs have no packaging convention, so an entity is the
schema name with its variant suffix removed, and its columns are the union of all variants' properties.
A schema that is an array of objects stands for its items. Scalars become typed columns, enums keep their values in
the comment (enums() lists each distinct value set with the columns using it), inline objects flatten one level
(<prop>_<sub>), references to another entity become <prop>_id foreign keys, references to a scalar or enum schema
take that schema's type, arrays of scalars become text[], and arrays of entities are left to the other side.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from eti_to_ddl import ident
from openapi_to_ddl import _clean, _scalar_type, _snake
from policycenter_to_ddl import _quote

VARIANT = re.compile(r"(_\d+|-def|Response|Request|Req|Data|Payload|Ref|Reference|Serializer|ListItem|List|Mini|Full|"
                     r"Create|Update|Patch|Put|Replace)$")
# InsuranceNow names contextual copies Parent_Child (Application_Line, AccountInquiry_PartyInfo): the entity is Child.
CONTEXT_COPY = re.compile(r"^[A-Za-z0-9]+_([A-Z]\w*)$")
PLUMBING = re.compile(r"^(request|response)-|^ListPage|ListResponse$|^List[A-Z]|Errors?$|Criteria$|Events$|Definitions$|"
                      r"Migration|^(jsonapi|links|next_link)$|^Response|^Links$|^Meta$|XV|XFapi|^\d{3}|Error")
MAX_IDENT = 63


@dataclass
class Entity:
    name: str
    api: str
    description: str
    props: list[tuple[str, dict]] = field(default_factory=list)


@dataclass
class Col:
    name: str
    prop: str
    type: str
    kind: str
    target: str
    description: str
    enum: tuple[str, ...] = ()


def schemas_of(spec: dict) -> dict[str, dict]:
    return spec.get("components", {}).get("schemas") or spec.get("definitions") or {}


def base_name(name: str) -> str:
    """Entity name without its variant suffixes (repeatedly: PolicyDataResponse -> Policy)."""
    name = re.sub(r"^(API|DTO)(?=[A-Z][a-z])", "", name)
    m = CONTEXT_COPY.match(name)
    name = m.group(1) if m else name
    while True:
        stripped = VARIANT.sub("", name)
        if stripped == name or not stripped:
            return name[:1].upper() + name[1:]
        name = stripped


def _ref_name(spec: dict) -> str:
    ref = spec.get("$ref") or next((s.get("$ref") for s in spec.get("allOf", []) + spec.get("oneOf", []) if s.get("$ref")), "")
    return ref.rsplit("/", 1)[-1] if ref else ""


def entities(apis: dict[str, dict[str, dict]]) -> dict[str, Entity]:
    out: dict[str, Entity] = {}
    for api, schemas in apis.items():
        for name, s in schemas.items():
            s = s["items"] if s.get("type") == "array" and s.get("items", {}).get("properties") else s
            base = base_name(name)
            if PLUMBING.search(name) or PLUMBING.search(base) or not s.get("properties"):
                continue
            e = out.setdefault(base, Entity(base, api, _clean(s.get("description", ""))))
            e.description = e.description or _clean(s.get("description", ""))
            known = {p for p, _ in e.props}
            e.props += [(p, spec) for p, spec in s["properties"].items() if p not in known]
    return out


def _target(ref: str, es: dict[str, Entity]) -> str:
    return base_name(ref) if ref and base_name(ref) in es else ""


def _key_type(e: Entity) -> str:
    own = dict(e.props).get("id")
    return _scalar_type(own) if own and own.get("type") in ("integer", "string") else "bigint"


def _values(spec: dict) -> str:
    return f"Values: {', '.join(str(v) for v in spec['enum'][:25])}{' ...' if len(spec['enum']) > 25 else ''}." if spec.get("enum") else ""


def _enum(spec: dict) -> tuple[str, ...]:
    return tuple(str(v) for v in spec.get("enum", ()))


def _desc(*parts: str) -> str:
    return " ".join(p for p in parts if p).strip()


def columns(e: Entity, es: dict[str, Entity], apis: dict[str, dict[str, dict]]) -> list[Col]:
    lookup = {n: s for schemas in apis.values() for n, s in schemas.items()}
    cols = [Col("id", "id", _key_type(e), "key", "", _clean(dict(e.props).get("id", {}).get("description", "")) or "Identifier")]
    for prop, spec in e.props:
        if prop == "id":
            continue
        name, desc = re.sub(r"[^a-z0-9_]+", "_", _snake(prop)).strip("_")[:MAX_IDENT], _clean(spec.get("description", ""))
        if not name:
            continue
        ref = _ref_name(spec)
        if spec.get("type") == "array":
            item = spec.get("items", {})
            if not _ref_name(item) and item.get("type") not in ("object", None):
                cols.append(Col(name, prop, "text[]", "attribute", "", _desc(desc, _values(item)), _enum(item)))
            continue
        target = _target(ref, es)
        if target:
            cols.append(Col(f"{name}_id"[:MAX_IDENT], prop, _key_type(es[target]), "foreign key", target, desc))
        elif ref:
            r = lookup.get(ref, {})
            if r.get("properties"):
                continue
            cols.append(Col(name, prop, _scalar_type(r), "attribute", "", _desc(desc or _clean(r.get("description", "")), _values(r)), _enum(r)))
        elif spec.get("type") == "object" and spec.get("properties"):
            for sub, sspec in spec["properties"].items():
                if sspec.get("type") not in ("object", "array") and not _ref_name(sspec):
                    cols.append(Col(f"{name}_{_snake(sub)}"[:MAX_IDENT], f"{prop}.{sub}", _scalar_type(sspec), "attribute", "",
                                    _desc(_clean(sspec.get("description", "")) or f"{sub} of {prop}", _values(sspec)),
                                    _enum(sspec)))
        else:
            cols.append(Col(name, prop, _scalar_type(spec), "attribute", "", _desc(desc, _values(spec)), _enum(spec)))
    seen: set[str] = set()
    return [c for c in cols if not (c.name in seen or seen.add(c.name))]


def table_name(entity: str, prefix: str) -> str:
    return f"{prefix}_{_snake(entity).replace('-', '_').replace('__', '_')}"[:MAX_IDENT]


def postgres_sql(es: dict[str, Entity], apis: dict[str, dict[str, dict]], prefix: str) -> str:
    creates, fks = [], []
    for e in es.values():
        t, cols = table_name(e.name, prefix), columns(e, es, apis)
        lines = [f"  {ident(c.name)} {c.type}{' primary key' if c.kind == 'key' else ''}" for c in cols]
        sql = f"create table {t} (\n" + ",\n".join(lines) + "\n);\n"
        if e.description:
            sql += f"comment on table {t} is {_quote(e.description)};\n"
        sql += "".join(f"comment on column {t}.{ident(c.name)} is {_quote(c.description)};\n" for c in cols if c.description)
        creates.append(sql)
        fks += [f"alter table {t} add foreign key ({ident(c.name)}) references {table_name(c.target, prefix)} (id);"
                for c in cols if c.kind == "foreign key"]
    return "\n".join(creates) + "\n" + "\n".join(fks) + "\n"


def enums(es: dict[str, Entity], apis: dict[str, dict[str, dict]], prefix: str) -> dict[tuple[str, ...], list[tuple[str, str]]]:
    """Every distinct set of enum values (sorted) -> the (table, column) pairs that use it."""
    out: dict[tuple[str, ...], list[tuple[str, str]]] = {}
    for e in es.values():
        for c in columns(e, es, apis):
            if c.enum:
                out.setdefault(tuple(sorted(set(c.enum))), []).append((table_name(e.name, prefix), c.name))
    return out


def lineage(es: dict[str, Entity], apis: dict[str, dict[str, dict]], database: str, prefix: str) -> list[dict[str, str]]:
    return [
        {"database": database, "table": table_name(e.name, prefix), "column": c.name, "source_id": f"{e.name}.{c.prop}",
         "source_name": c.prop, "entity": e.name, "type": c.type, "kind": c.kind, "target": c.target, "platform": "",
         "extension": "", "description": c.description, "entity_description": e.description, "subject_area": e.api}
        for e in es.values() for c in columns(e, es, apis)
    ]


def main(database: str, prefix: str, out_dir: Path, specs: list[str]) -> None:
    apis = {}
    for arg in specs:
        api, path = arg.split("=", 1)
        apis[api.replace("_", " ")] = schemas_of(json.loads(Path(path).read_text()))
    es = entities(apis)
    names = [table_name(e, prefix) for e in es]
    assert len(names) == len(set(names)), "table name collision"
    rows = lineage(es, apis, database, prefix)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{database}.sql").write_text(postgres_sql(es, apis, prefix))
    with open(out_dir / "columns.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    kinds: dict[str, int] = {}
    for r in rows:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    print(f"{sum(len(s) for s in apis.values())} schemas -> {len(es)} tables, {len(rows)} columns {kinds}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], Path(sys.argv[3]), sys.argv[4:])
