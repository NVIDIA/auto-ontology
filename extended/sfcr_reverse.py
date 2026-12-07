# ABOUTME: Reverse feed for a published SFCR: projects the Solvency II slice of a pinned Verum ontology onto the report's
# ABOUTME: QRT cells, runs every rule of the projected entities, checks cross-template identities and relationship shape.
# SPDX-License-Identifier: Apache-2.0
"""Usage (from nvidia-verum/):

    uv run --project <nvidia project> python sfcr_reverse.py sfcr_projection.yaml <slug> [<slug> ...]

The ontology is read from the incubator checkout at the commit the projection file pins (git show), so no copy of it
is kept here. For each insurer folder out/sfcr/<slug>/ (cells.json from sfcr_extract.py, optional reverse-metadata.json
with report facts read from the narrative), it writes out/sfcr/<slug>/reverse.json. The ontology-level findings (slice,
rule shape, relationship shape) go to out/sfcr/reverse-ontology.json.

Rule outcomes:
  pass / fail                the rule's own SQL, in DuckDB, on one row built from the projected instance
  fail (rounding only)       fails as printed, but passes when one input moves within its printed rounding
  fail (partial inputs)      reported as "fail" with partial=true: the rule fails on the inputs given whatever the
                             missing ones are (SQL three-valued logic; only for rules with no NULL test)
  not evaluable              an input the report does not give, a read of another table, or SQL DuckDB cannot run
  not applicable             the rule's dataSource names only non-public data (internal, supervisory, other regime)
  ill-formed                 the rule names a column that no entity it applies to has; when the only such column is
                             an id column (the row label), the logic still runs and the result carries ill_formed_id
"""

from __future__ import annotations

import itertools
from collections import Counter
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

import duckdb
import yaml

MONOLITH = "data/ontology/monoliths/ontology-primary-insurance.json"
SCALE = {"thousands": Decimal(1000), "millions": Decimal(1_000_000), "units": Decimal(1)}
TEMPLATE = re.compile(r"S\.\d\d\.\d\d")
ARTICLE = re.compile(r"(?<![\d.])Art(?:icle)?s?\.?\s*(\d{2,3})")
SFCR = re.compile(r"SFCR|Art\.?\s*5[1-6]\b|public disclosure", re.I)
CORE_ARTICLES = set(range(35, 57)) | set(range(74, 136))
PLACEHOLDER = re.compile(r"\{([A-Za-z_]\w*)\}")
IDENT = re.compile(r"(?<![\w.'])(?:(\w+)\.)?([A-Za-z_]\w*)\b(\s*\()?")
TABLE_REF = re.compile(r"\b(?:FROM|JOIN)\s+(\w+)\.(\w+)(?:\s+(?:AS\s+)?(?!WHERE\b|GROUP\b|JOIN\b|ON\b|LEFT\b|INNER\b)(\w+))?", re.I)
NULL_SENSITIVE = re.compile(r"\bIS\s+(NOT\s+)?NULL\b|\bCOALESCE\b|\bNULLIF\b|\bIFNULL\b|\bNVL\b|\bEXISTS\b|\bCOUNT\b", re.I)
ID_LIKE = re.compile(r"(?:\w*_)?id|\w*Id")
ALIAS = re.compile(r"\bAS\s+(\w+)", re.I)


@dataclass
class Entity:
    id: str
    name: str
    domain: str
    attributes: dict[str, dict]
    sii: str
    identity_key: str | None


@dataclass
class RuleCheck:
    rule_id: str
    table: str | None
    refs: dict[str, str]           # token as written in the SQL -> attribute name
    unknown: list[str]             # tokens that are no attribute of any entity the rule reads
    other_tables: list[str]        # tables the rule reads besides the entity's own


@dataclass
class Instance:
    entity: str
    label: str
    values: dict[str, object] = field(default_factory=dict)      # EUR, ratios as fractions, or report facts
    half: dict[str, Decimal] = field(default_factory=dict)       # half the last printed digit, summed over cells
    sources: dict[str, list[str]] = field(default_factory=dict)  # attribute -> cell codes or a page reference
    missing: dict[str, list[str]] = field(default_factory=dict)  # attribute -> cells the report does not give


def load_ontology(incubator: Path, sha: str, path: str = MONOLITH) -> dict:
    """The ontology monolith as committed at sha, read with git show from the incubator checkout."""
    text = subprocess.run(["git", "-C", str(incubator), "show", f"{sha}:{path}"],
                          capture_output=True, check=True, text=True).stdout
    return json.loads(text)["ontology"]


def load_ontology_file(path: Path) -> dict:
    """An ontology monolith from a file, for example a copy with a proposed patch applied (never data/ontology/)."""
    return json.loads(Path(path).read_text())["ontology"]


def merge_projection(spec: dict, overlay: dict) -> dict:
    """The projection with an overlay: extra attributes for instances named by label, and extra instances. The base
    projection stays unchanged, so a run with the overlay and a run without it use the same cells."""
    merged = json.loads(json.dumps(spec))
    by_label = {i["label"]: i for i in merged["instances"]}
    for add in overlay.get("attributes", []):
        by_label[add["label"]]["attributes"].update(add["attributes"])
    merged["instances"] += overlay.get("instances", [])
    merged["identities"] = merged.get("identities", []) + overlay.get("identities", [])
    return merged


def entity_index(onto: dict) -> dict[str, Entity]:
    """Every entity by name, with its core attributes and its object-property attributes merged."""
    index: dict[str, Entity] = {}
    props = onto.get("objectProperties", {})
    for domain in onto.get("entityDomains", []):
        for e in domain.get("entities", []):
            attrs = {a["name"]: dict(a) for a in e.get("coreAttributes", []) if isinstance(a, dict)}
            for p in props.get(e["id"], {}).get("properties", []):
                attrs.setdefault(p["name"], dict(p))
            index[e["name"]] = Entity(e["id"], e["name"], domain.get("id", ""), attrs,
                                      (e.get("standardsAlignment") or {}).get("solvencyII", ""), e.get("identityKey"))
    return index


def solvency_slice(index: dict[str, Entity]) -> list[str]:
    """Entities whose Solvency II alignment names a QRT template, the SFCR, or a Directive article on governance,
    supervisory reporting, valuation, technical provisions, own funds or capital requirements (Art.35-56, 74-135)."""
    out = []
    for name, e in index.items():
        if not e.sii:
            continue
        articles = {int(a) for a in ARTICLE.findall(e.sii)}
        if TEMPLATE.search(e.sii) or SFCR.search(e.sii) or articles & CORE_ARTICLES:
            out.append(name)
    return sorted(out)


def _plain(name: str) -> str:
    return name.replace("_", "").lower()


def _table_of_id(entity_id: str) -> str:
    return entity_id.removeprefix("ent-").replace("-", "_")


def _optional(tok: str, sql: str) -> bool:
    """True when every use of the column in the SQL is the first argument of COALESCE: the rule itself states what
    an absent value means, so a missing input does not stop the rule."""
    uses = len(re.findall(rf"(?<![\w]){re.escape(tok)}(?![\w])", sql))
    defaulted = len(re.findall(rf"COALESCE\(\s*(?:\w+\.)?\{{?{re.escape(tok)}\}}?\s*,", sql, re.I))
    return uses > 0 and uses == defaulted


def _by_id(index: dict[str, Entity]) -> dict[str, Entity]:
    return {e.id: e for e in index.values()}


def check_rule(rule: dict, index: dict[str, Entity]) -> RuleCheck:
    """The columns a rule reads, resolved to attributes of the entities it applies to (and of any other table it
    reads, matched to an entity by table name). Upper-case words are SQL; names followed by "(" are functions."""
    ids = _by_id(index)
    own = [ids[i] for i in rule.get("appliesTo", []) if i in ids]
    sql = re.sub(r"'[^']*'", "''", rule.get("sqlExpression", ""))
    tables = TABLE_REF.findall(sql)
    schemas = {s for s, _, _ in tables}
    aliases = {a for _, _, a in tables if a} | set(ALIAS.findall(sql))
    table_names = [t for _, t, _ in tables]
    # a physical table is named after the entity name or after its id (ent-pri-cat-model-validation -> pri_cat_model_validation)
    by_table = {_plain(n): e for e in index.values() for n in (e.name, _table_of_id(e.id))}
    own_tables = {_plain(n) for e in own for n in (e.name, _table_of_id(e.id))}
    other = [t for t in dict.fromkeys(table_names) if _plain(t) not in own_tables]
    readable = own + [by_table[_plain(t)] for t in other if _plain(t) in by_table]
    attrs = {_plain(a): a for e in readable for a in e.attributes}
    refs: dict[str, str] = {}
    unknown: list[str] = []
    tokens = [(t, False) for t in PLACEHOLDER.findall(sql)]
    tokens += [(m.group(2), bool(m.group(1)) and m.group(1) not in schemas)
               for m in IDENT.finditer(PLACEHOLDER.sub(" ", sql)) if not m.group(3)]
    for tok, qualified in tokens:
        if qualified and _plain(tok) in attrs:
            refs[tok] = attrs[_plain(tok)]
            continue
        if (tok.isupper() or tok in schemas or tok in table_names or tok in aliases or tok.isdigit()
                or tok.lower() in {"true", "false", "null", "and", "or", "not", "is", "in"}):
            continue
        if _plain(tok) in attrs:
            refs[tok] = attrs[_plain(tok)]
        elif tok not in unknown:
            unknown.append(tok)
    table = table_names[0] if table_names else None
    return RuleCheck(rule["id"], table, refs, unknown, other)


def _cell_value(cell: dict) -> tuple[Decimal, Decimal]:
    """(value in EUR or as a fraction, value as printed in its unit)."""
    printed = Decimal(cell["value"])
    if cell["unit"] == "percent":
        return printed / 100, printed / 100
    scale = SCALE.get(cell["unit"].partition(" ")[2] or "units", Decimal(1))
    return printed * scale, printed


def _half_unit(code: str, cells: dict[str, dict]) -> Decimal:
    """Half the last printed digit of a cell, in EUR or as a fraction: the most its rounding can hide."""
    c = cells[code]
    if c["unit"] == "percent" and c.get("ratio_without_sign"):
        # stored as a percent, printed as 1.81 or 174: the rounding is the printed one
        printed = next((p for p in (c.get("readers") or {}).values() if p), c["value"])
        digits = re.sub(r"[^\d.,]", "", printed)
        last = re.search(r"[.,](\d+)$", digits)          # the last separator is the decimal mark
        whole = re.sub(r"[.,]", "", digits[: last.start()] if last else digits) or "0"
        number = Decimal(f"{whole}.{last.group(1)}") if last else Decimal(whole)
        half = Decimal("0.5").scaleb(-(len(last.group(1)) if last else 0))
        return half if abs(Decimal(c["value"])) / 100 == number else half / 100
    if c["unit"] == "percent":
        decimals = len(c["value"].partition(".")[2])
        return Decimal("0.5").scaleb(-decimals) / 100
    return Decimal("0.5") * SCALE.get(c["unit"].partition(" ")[2] or "units", Decimal(1))


def _sum(codes: list[str], cells: dict[str, dict]) -> tuple[Decimal, Decimal] | list[str]:
    missing = [c for c in codes if cells.get(c, {}).get("value") is None]
    if missing:
        return missing
    total, printed = Decimal(0), Decimal(0)
    for c in codes:
        v, p = _cell_value(cells[c])
        total, printed = total + v, printed + p
    return total, printed


def _template_columns(template: str, rows: list[str], cells: dict[str, dict]) -> list[str]:
    cols = {code.split("/")[2] for code in cells if code.startswith(template + "/") and code.split("/")[1] in rows}
    return sorted(cols)


def project(spec: dict, cells: list[dict], index: dict[str, Entity],
            labels: dict[str, str] | None = None) -> list[Instance]:
    """Instances of ontology entities built from the report's cells, as the projection file says. An attribute
    whose cells the report does not give is left out and listed in `missing`, never set to zero. `labels` maps
    "template/column" to the DPM column label (used for a line of business)."""
    by_code = {c["code"]: c for c in cells}
    out: list[Instance] = []
    printed = {code.split("/")[0] for code in by_code}
    for inst in spec["instances"]:
        if inst.get("requires_template") and inst["requires_template"] not in printed:
            continue    # a row of a template the report does not print (a standard-formula report has no S.25.05)
        per = inst.get("per_column")
        if per:
            rows = per.get("columns_from_rows") or sorted({r for a in inst["attributes"].values() for r in a.get("rows", [])})
            columns = per.get("columns") or _template_columns(per["template"], rows, by_code)
            columns = [c for c in columns if c not in per.get("exclude", [])]
            for col in columns:
                built = _build(inst, by_code, per["template"], col, labels or {})
                amounts = [v for v in built.values.values() if isinstance(v, Decimal)]
                if per.get("skip_all_zero") and not any(amounts):
                    continue
                out.append(built)
        else:
            out.append(_build(inst, by_code, None, None, labels or {}))
    return out


def _build(inst: dict, cells: dict[str, dict], template: str | None, col: str | None,
           labels: dict[str, str]) -> Instance:
    built = Instance(inst["entity"], inst["label"].format(col=col) if col else inst["label"])
    for attr, how in inst["attributes"].items():
        if how.get("column_label"):
            built.values[attr] = labels.get(f"{template}/{col}", col)
            built.sources[attr] = [f"DPM column label of {template}/{col}"]
            continue
        if how.get("templates_printed"):
            built.values[attr] = sorted({code.split("/")[0] for code in cells})
            built.sources[attr] = ["templates printed in the QRT annex"]
            continue
        if how.get("report_currency"):
            units = Counter(c["unit"].partition(" ")[0] for c in cells.values()
                            if c.get("unit") and c["unit"] != "percent" and c.get("value") is not None)
            if units:
                built.values[attr] = units.most_common(1)[0][0]
                built.sources[attr] = ["the unit the report prints its amounts in"]
            continue
        if "value" in how:
            built.values[attr] = how["value"]
            built.sources[attr] = [how.get("source", "projection file")]
            continue
        if "template_present" in how:
            built.values[attr] = any(code.startswith(how["template_present"] + "/") for code in cells)
            built.sources[attr] = [f"template {how['template_present']} printed"]
            continue
        if "alternatives" in how:
            codes = next((alt for alt in how["alternatives"] if not isinstance(_sum(alt, cells), list)),
                         how["alternatives"][0])
        else:
            codes = how.get("cells") or [f"{template}/{r}/{col}" for r in how["rows"]]
        subs = (how.get("sub_columns") or {}).get(col)
        if subs:   # the DPM prints this figure of the line only in its sub-columns (S.12.01 unit-linked best estimate)
            codes = [f"{template}/{r}/{sub}" for r in how["rows"] for sub in subs if f"{template}/{r}/{sub}" in cells] or codes
        if how.get("sum_present"):
            codes = [c for c in codes if c in cells] or codes
        got = _sum(codes, cells)
        if isinstance(got, list):
            built.missing[attr] = got
            continue
        built.values[attr] = got[0]
        built.half[attr] = sum(_half_unit(c, cells) for c in codes)
        built.sources[attr] = codes
    return built


def _id_values(entity: Entity, label: str) -> dict[str, str]:
    """The instance label fills the entity's own id column (its first UUID attribute) and the id fields of its identity
    key, so the id columns that rules select are filled; a composite natural key (undertaking, date, level) keeps the
    entity's own id column."""
    own = next((a for a, m in entity.attributes.items() if m.get("dataType") == "UUID"), None)
    key = entity.identity_key or own
    keys = [own] if own else []
    keys += [k for k in (key if isinstance(key, list) else [key] if key else []) if k not in keys]
    return {k: label for k in keys if k in entity.attributes
            and (entity.attributes[k].get("dataType") == "UUID" or k.endswith("Id"))}


def _column_type(value: object, meta: dict) -> str:
    if value is None:
        kind = (meta.get("dataType") or "").upper()
        return ("decimal(38, 6)" if kind in {"DECIMAL", "INTEGER", "FLOAT", "DOUBLE"} else "boolean" if kind == "BOOLEAN"
                else "date" if kind == "DATE" else "timestamp" if kind == "TIMESTAMP" else "varchar")
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, Decimal):
        return "decimal(38, 6)"
    if isinstance(value, (int, float)):
        return "decimal(38, 6)"
    if isinstance(value, list):
        return "varchar[]"
    if meta.get("dataType") == "DATE":
        return "date"
    if meta.get("dataType") == "TIMESTAMP":
        return "timestamp"
    return "varchar"


def duckdb_dialect(sql: str) -> str:
    """The rules are written for Dremio; three Dremio forms have a DuckDB spelling with the same meaning."""
    sql = re.sub(r"(\{\w+\}|[\w.]+)\s+RLIKE\s+('[^']*')", r"regexp_matches(\1, \2)", sql, flags=re.I)
    sql = re.sub(r"\bCARDINALITY\s*\(", "len(", sql, flags=re.I)
    return re.sub(r"\bFLATTEN\s*\(", "unnest(", sql, flags=re.I)


def _run(rule: dict, chk: RuleCheck, entity: Entity, values: dict[str, object]) -> bool | None:
    """True (no violation), False (a violation), or None (a predicate that is unknown because an input is NULL)."""
    db = duckdb.connect()
    sql = duckdb_dialect(rule["sqlExpression"])
    columns = {tok: values[attr] for tok, attr in chk.refs.items()}
    types = {tok: _column_type(columns[tok], entity.attributes.get(attr, {})) for tok, attr in chk.refs.items()}
    if rule.get("evaluationStyle") == "violation-select":
        schema, table = re.search(r"\bFROM\s+(\w+)\.(\w+)", sql, re.I).groups()
        db.execute(f"create schema if not exists {schema}")
        target = f"{schema}.{table}"
    else:
        sql = PLACEHOLDER.sub(lambda m: f'"{m.group(1)}"', sql)
        target = "t"
    cols = list(dict.fromkeys(columns))
    db.execute(f"create table {target} ({', '.join(f'{chr(34)}{c}{chr(34)} {types[c]}' for c in cols)})")
    db.execute(f"insert into {target} values ({', '.join('?' * len(cols))})", [columns[c] for c in cols])
    if rule.get("evaluationStyle") == "violation-select":
        return not db.execute(sql).fetchall()
    result = db.execute(f"select ({sql}) from t").fetchone()[0]
    return None if result is None else bool(result)


def _passes_whatever(rule: dict, chk: RuleCheck, entity: Entity, values: dict[str, object], missing: list[str]) -> bool:
    """True when the rule passes with the missing inputs empty, zero, very large and very negative (a value of the wrong
    type is skipped): the inputs the report gives already decide it, so the row is outside the rule's scope. At least one
    non-empty value must run, so a rule that only an empty value lets pass is never called not applicable."""
    ran_value = False
    for v in (None, Decimal(0), Decimal(10) ** 15, -Decimal(10) ** 15):
        try:
            if _run(rule, chk, entity, {**values, **{a: v for a in missing}}) is not True:
                return False
            ran_value = ran_value or v is not None
        except duckdb.Error:
            continue
    return ran_value


def _passes_within_rounding(rule: dict, chk: RuleCheck, entity: Entity, values: dict[str, object],
                            half: dict[str, Decimal], steps: int = 200) -> bool:
    """True when the printed inputs, each moved within its rounding (plus or minus half its last digit), can make
    the rule pass: the failure is then a rounding artefact of the printed figures, not a finding. Tries every
    combination of the ends and the middle of each range (sums of rounded figures), then a fine sweep of one input
    at a time (a rounded ratio against rounded amounts)."""
    movable = sorted(a for a in set(chk.refs.values()) if half.get(a) and isinstance(values.get(a), Decimal))
    for corner in itertools.product((-1, 0, 1), repeat=min(len(movable), 6)):
        moved = {a: values[a] + d * half[a] for a, d in zip(movable, corner)}
        if any(corner) and _run(rule, chk, entity, {**values, **moved}) is True:
            return True
    for attr in movable:
        h = half[attr]
        for k in range(steps + 1):
            moved = values[attr] - h + 2 * h * k / steps
            if _run(rule, chk, entity, {**values, attr: moved}) is True:
                return True
    return False


def _joined_tables(rule: dict, index: dict[str, Entity], instance: Instance, others: list[Instance]
                   ) -> tuple[dict[str, tuple[Entity, list[Instance]]], dict[str, dict[str, str]]] | None:
    """For a rule over several tables: alias -> (entity, its rows in this report) and alias -> {column: attribute}.
    The rule's own table holds this instance; another table holds every projected row of its entity in the same
    report. None when a table matches no entity or the report has no row of it."""
    sql = re.sub(r"'[^']*'", "''", rule["sqlExpression"])
    by_table = {_plain(n): e for e in index.values() for n in (e.name, _table_of_id(e.id))}
    own = index[instance.entity]
    tables, columns = {}, {}
    for _, table, alias in TABLE_REF.findall(sql):
        entity = by_table.get(_plain(table))
        if entity is None:
            return None
        rows = [instance] if entity is own else [i for i in others if i.entity == entity.name]
        if not rows:
            return None
        key = alias or table
        tables[key] = (entity, rows)
        attrs = {_plain(a): a for a in entity.attributes}
        columns[key] = {col: attrs[_plain(col)] for col in re.findall(rf"\b{re.escape(key)}\.(\w+)", sql) if _plain(col) in attrs}
    return tables, columns


def _run_joined(rule: dict, tables: dict, columns: dict, moved: dict | None = None) -> bool:
    """True when the violation-select over the joined one-report tables returns no row. moved: (alias, row, attribute)
    -> a value that replaces the printed one (the rounding test)."""
    db = duckdb.connect()
    sql = duckdb_dialect(rule["sqlExpression"])
    for schema, table, alias in TABLE_REF.findall(sql):
        key = alias or table
        entity, rows = tables[key]
        db.execute(f"create schema if not exists {schema}")
        if db.execute(f"select count(*) from information_schema.tables where table_schema='{schema}' and table_name='{table}'").fetchone()[0]:
            continue
        cols = dict(columns[key])
        records = []
        for n, inst in enumerate(rows):
            values = {**_id_values(entity, inst.label), **inst.values}
            for col, attr in cols.items():
                if (key, n, attr) in (moved or {}):
                    values[attr] = moved[(key, n, attr)]
            records.append([values.get(a) for a in cols.values()])
        types = {c: _column_type(next((r[i] for r in records if r[i] is not None), None), entity.attributes.get(a, {}))
                 for i, (c, a) in enumerate(cols.items())}
        db.execute(f"create table {schema}.{table} ({', '.join(f'{chr(34)}{c}{chr(34)} {types[c]}' for c in cols)})")
        for r in records:
            db.execute(f"insert into {schema}.{table} values ({', '.join('?' * len(cols))})", r)
    return not db.execute(sql).fetchall()


def _evaluate_joined(rule: dict, index: dict[str, Entity], instance: Instance, others: list[Instance], base: dict) -> dict:
    """A rule over linked entities (a JOIN on their ids), run on the rows of one report. A required column that no row
    gives makes it not evaluable; a fail that moving the printed figures within their rounding removes is rounding only."""
    found = _joined_tables(rule, index, instance, others)
    if found is None:
        return {**base, "result": "not evaluable", "missing": [], "reason": "reads a table that this report gives no row for"}
    tables, columns = found
    sql = rule["sqlExpression"]
    missing = sorted({a for key, cols in columns.items() for col, a in cols.items()
                      if not _optional(col, sql) and not any(
                          {**_id_values(tables[key][0], i.label), **i.values}.get(a) is not None for i in tables[key][1])})
    if missing:
        return {**base, "result": "not evaluable", "missing": missing, "reason": "the report does not give these inputs"}
    inputs = {f"{tables[k][0].name}.{a}": str(v) for k, cols in columns.items() for a in cols.values()
              for i in tables[k][1][:1] for v in [i.values.get(a)] if v is not None}
    try:
        if _run_joined(rule, tables, columns):
            return {**base, "result": "pass", "inputs": inputs}
        movable = [(k, n, a, i.half[a], i.values[a]) for k, (e, rows) in tables.items() for n, i in enumerate(rows)
                   for a in columns[k].values() if i.half.get(a) and isinstance(i.values.get(a), Decimal)][:6]
        for corner in itertools.product((-1, 0, 1), repeat=len(movable)):
            if any(corner) and _run_joined(rule, tables, columns, {(k, n, a): v + d * h for (k, n, a, h, v), d in zip(movable, corner)}):
                return {**base, "result": "fail (rounding only)", "inputs": inputs}
    except duckdb.Error as exc:
        return {**base, "result": "not evaluable", "missing": [], "reason": f"SQL dialect: {str(exc).splitlines()[0][:160]}"}
    return {**base, "result": "fail", "inputs": inputs}


def evaluate_rule(rule: dict, index: dict[str, Entity], instance: Instance, others: list[Instance] | None = None) -> dict:
    """One rule on one projected instance; others are the report's other projected instances, which a rule over linked
    entities reads. A failure that disappears on the printed amounts is rounding only."""
    chk = check_rule(rule, index)
    entity = index[instance.entity]
    base = {"rule": rule["id"], "entity": instance.entity, "label": instance.label}
    scope = rule.get("dataSource")
    if scope and "public-disclosure" not in scope:   # the rule names data that no public SFCR carries
        return {**base, "result": "not applicable", "reason": f"needs {', '.join(scope)} data; a public SFCR does not carry it"}
    if not chk.refs and not chk.unknown:
        if _retired(rule):
            return {**base, "result": "retired", "reason": "the rule is retired and kept in a form that never fires"}
        return {**base, "result": "vacuous", "reason": "the rule reads no column, so it cannot find a violation"}
    selected = re.match(r"\s*SELECT\s+(.*?)\s+FROM\b", rule.get("sqlExpression", ""), re.I | re.S)
    selected_ids = set(re.findall(r"\w+", selected.group(1))) if selected else set()
    id_only = [t for t in chk.unknown if ID_LIKE.fullmatch(t) and t in selected_ids]
    if len(id_only) < len(chk.unknown):
        return {**base, "result": "ill-formed", "unknown": chk.unknown}
    if id_only:
        base["ill_formed_id"] = id_only
        chk.refs.update({t: t for t in id_only})
    if chk.other_tables:
        if others is not None and rule.get("evaluationStyle") == "violation-select":
            return _evaluate_joined(rule, index, instance, others, base)
        return {**base, "result": "not evaluable", "missing": [], "reason": f"reads other tables: {', '.join(chk.other_tables)}"}
    values = {**_id_values(entity, instance.label), **{t: instance.label for t in id_only}, **instance.values}
    sql_text = rule.get("sqlExpression", "")
    optional = {a for tok, a in chk.refs.items() if a not in values and _optional(tok, sql_text)}
    values.update({a: None for a in optional})
    missing = sorted({a for a in chk.refs.values() if a not in values})
    if missing:
        if not NULL_SENSITIVE.search(rule.get("sqlExpression", "")):
            given = {**values, **{a: None for a in missing}}
            try:
                if _run(rule, chk, entity, given) is False:
                    return {**base, "result": "fail", "missing": missing, "partial": True,
                            "inputs": {a: str(values[a]) for a in sorted(set(chk.refs.values())) if a in values},
                            "reason": "fails on the inputs the report gives, whatever the missing inputs are"}
            except duckdb.Error:
                pass
        if _passes_whatever(rule, chk, entity, values, missing):
            return {**base, "result": "not applicable", "missing": missing,
                    "reason": "passes whatever the missing inputs are (empty, zero, very large, very negative): the row is outside the rule"}
        return {**base, "result": "not evaluable", "missing": missing, "reason": "the report does not give these inputs"}
    inputs = {a: str(values[a]) for a in sorted(set(chk.refs.values()))}
    try:
        ok = bool(_run(rule, chk, entity, values))
        rounding = not ok and _passes_within_rounding(rule, chk, entity, values, instance.half)
    except duckdb.Error as exc:
        return {**base, "result": "not evaluable", "missing": [], "reason": f"SQL dialect: {str(exc).splitlines()[0][:160]}"}
    result = "pass" if ok else "fail (rounding only)" if rounding else "fail"
    return {**base, "result": result, "inputs": inputs}


def drop_identities(spec: dict, ids: list[str]) -> dict:
    """The projection without the named identities: an after run drops the identities that test a definition the
    patched model replaces (the identities that test the new definition stay)."""
    if not ids:
        return spec
    return {**spec, "identities": [i for i in spec.get("identities", []) if i["id"] not in set(ids)]}


def check_identities(spec: dict, cells: list[dict]) -> list[dict]:
    """Cross-template identities that ontology relationships imply, compared within the rounding of the printed cells."""
    by_code = {c["code"]: c for c in cells}
    out = []
    printed = {code.split("/")[0] for code in by_code}
    for idt in spec.get("identities", []):
        if idt.get("requires_template") and idt["requires_template"] not in printed:
            out.append({k: idt[k] for k in ("id", "relationship", "kind")} | {"plain": idt.get("plain", ""),
                       "ontology": idt.get("ontology", ""), "result": "not applicable",
                       "reason": f"template {idt['requires_template']} not printed"})
            continue
        if idt.get("unless_template") and idt["unless_template"] in printed:
            out.append({k: idt[k] for k in ("id", "relationship", "kind")} | {"plain": idt.get("plain", ""),
                       "ontology": idt.get("ontology", ""), "result": "not applicable",
                       "reason": f"template {idt['unless_template']} printed (internal model)"})
            continue
        if idt["kind"] == "mcr":
            out.append(_mcr_identity(idt, by_code))
            continue
        codes = idt["lhs"] + idt.get("rhs", []) + idt.get("minus", []) + idt.get("numerator", []) + idt.get("denominator", [])
        missing = [c for c in codes if by_code.get(c, {}).get("value") is None]
        base = {k: idt[k] for k in ("id", "relationship", "kind") if k in idt} | {"plain": idt.get("plain", ""),
                                                                                 "ontology": idt.get("ontology", "")}
        if missing:
            out.append({**base, "result": "not evaluable", "missing": missing})
            continue
        sides = [idt["lhs"], idt.get("rhs", []) + idt.get("minus", []), idt.get("numerator", []), idt.get("denominator", [])]
        if any(side and all(by_code[c].get("status") == "blank-as-zero" for c in side) for side in sides):
            # a side the report prints blank throughout is not printed, not 0 (a blank is 0 only inside a sum)
            out.append({**base, "result": "not evaluable", "missing": [], "reason": "the report leaves one side blank"})
            continue
        lhs = _sum(idt["lhs"], by_code)[0]
        if idt["kind"] == "ratio":
            num, den = _sum(idt["numerator"], by_code)[0], _sum(idt["denominator"], by_code)[0]
            hn = sum(_half_unit(c, by_code) for c in idt["numerator"])
            hd = sum(_half_unit(c, by_code) for c in idt["denominator"])
            if den <= hd:   # 0, or a blank read as 0: no ratio to compare
                out.append({**base, "result": "not evaluable", "reason": f"denominator {den} is zero within its rounding"})
                continue
            low, high = (num - hn) / (den + hd), (num + hn) / (den - hd)
            hl = _half_unit(idt["lhs"][0], by_code)
            ok = lhs + hl >= low and lhs - hl <= high
            out.append({**base, "result": "pass" if ok else "fail", "reported": str(lhs),
                        "computed": str((num / den).quantize(Decimal("0.0001")))})
            continue
        rhs = _sum(idt.get("rhs", []), by_code)[0] - (_sum(idt["minus"], by_code)[0] if idt.get("minus") else 0)
        tol = sum(_half_unit(c, by_code) for c in codes)
        ok = abs(lhs - rhs) <= tol
        out.append({**base, "result": "pass" if ok else "fail", "lhs": str(lhs), "rhs": str(rhs),
                    "difference": str(lhs - rhs), "tolerance": str(tol)})
    return out


def _mcr_identity(idt: dict, cells: dict[str, dict]) -> dict:
    """MCR = max(min(max(linear, floor 25% SCR), cap 45% SCR), absolute floor), on the MCR template printed."""
    base = {k: idt[k] for k in ("id", "relationship", "kind")} | {"plain": idt.get("plain", ""),
                                                                  "ontology": idt.get("ontology", "")}
    for spec in idt["templates"]:
        template, col = spec.split("/")
        code = {row: f"{template}/{row}/{col}" for row in ("R0300", "R0310", "R0320", "R0330", "R0340", "R0350", "R0400")}
        if any(cells.get(c, {}).get("value") is None for c in code.values()):
            continue
        v = {row: _cell_value(cells[c])[0] for row, c in code.items()}
        combined = min(max(v["R0300"], v["R0330"]), v["R0320"])
        mcr = max(combined, v["R0350"])
        tol = 3 * _half_unit(code["R0400"], cells)
        ok = abs(mcr - v["R0400"]) <= tol and abs(combined - v["R0340"]) <= tol
        binding = ("absolute floor" if v["R0350"] >= combined else "cap 45% SCR" if combined == v["R0320"]
                   else "floor 25% SCR" if combined == v["R0330"] else "linear MCR")
        return {**base, "result": "pass" if ok else "fail", "template": template, "binding": binding,
                "mcr_over_scr": str((v["R0400"] / v["R0310"]).quantize(Decimal("0.0001"))) if v["R0310"] else None,
                "computed": str(mcr), "reported": str(v["R0400"])}
    return {**base, "result": "not evaluable", "missing": idt["templates"]}


def _relationships(onto: dict) -> list[dict]:
    rels = list(onto.get("relationships", []))
    for d in onto.get("entityDomains", []):
        rels += d.get("relationships", [])
    return rels


def _flip(card: str) -> str:
    a, _, b = card.partition(":")
    return f"{b}:{a}"


def relationship_findings(onto: dict, names: list[str]) -> dict:
    """Directed cycles (up to four entities) and parallel edges between the same two entities of the slice, with a
    flag when the parallel edges state different cardinalities once read in the same direction."""
    index = entity_index(onto)
    ids = {index[n].id: n for n in names if n in index}
    edges = [{"id": r.get("id"), "name": r["name"], "from": ids[r["from"]], "to": ids[r["to"]],
              "cardinality": r.get("cardinality", "")}
             for r in _relationships(onto) if r.get("from") in ids and r.get("to") in ids and r["from"] != r["to"]]
    pairs: dict[tuple[str, str], list[dict]] = {}
    for e in edges:
        pairs.setdefault(tuple(sorted((e["from"], e["to"]))), []).append(e)
    parallel = []
    for (a, b), es in sorted(pairs.items()):
        if len(es) < 2:
            continue
        cards = {e["cardinality"] if e["from"] == a else _flip(e["cardinality"]) for e in es}
        parallel.append({"pair": [a, b], "edges": es, "cardinality_conflict": len(cards) > 1})
    out_edges: dict[str, list[dict]] = {}
    for e in edges:
        out_edges.setdefault(e["from"], []).append(e)
    cycles, seen = [], set()

    def walk(start: str, node: str, path: list[dict]) -> None:
        for e in out_edges.get(node, []):
            if e["to"] == start:
                key = frozenset(x["id"] or x["name"] for x in path + [e])
                if key not in seen:
                    seen.add(key)
                    cycles.append({"entities": [x["from"] for x in path + [e]], "edges": path + [e]})
            elif len(path) < 3 and e["to"] not in [x["from"] for x in path] and e["to"] > start:
                walk(start, e["to"], path + [e])

    for n in sorted(out_edges):
        walk(n, n, [])
    return {"cycles": cycles, "parallel": parallel}


def ontology_findings(onto: dict, sha: str) -> dict:
    """Slice, rule shape for every rule of a slice entity, and relationship shape: the same for every insurer."""
    index = entity_index(onto)
    names = solvency_slice(index)
    ids = {index[n].id for n in names}
    rules = [r for r in onto["dqRulesCatalog"]["rules"] if ids & set(r.get("appliesTo", []))]
    checks = [check_rule(r, index) for r in rules]
    by_id = {r["id"]: r for r in rules}
    return {"ontology": {"sha": sha, "version": onto.get("version"), "path": MONOLITH},
            "slice": [{"entity": n, "domain": index[n].domain, "attributes": len(index[n].attributes)} for n in names],
            "rules": len(rules),
            "ill_formed": [{"rule": c.rule_id, "unknown": c.unknown,
                            "applies_to": [x for x in next(r for r in rules if r["id"] == c.rule_id)["appliesTo"]],
                            "sql": next(r for r in rules if r["id"] == c.rule_id)["sqlExpression"]}
                           for c in checks if c.unknown],
            "vacuous": [{"rule": c.rule_id, "sql": by_id[c.rule_id]["sqlExpression"]}
                        for c in checks if not c.refs and not c.unknown and not _retired(by_id[c.rule_id])],
            "retired": [c.rule_id for c in checks if not c.refs and not c.unknown and _retired(by_id[c.rule_id])],
            "relationships": relationship_findings(onto, names)}


def _retired(rule: dict) -> bool:
    return rule.get("description", "").lower().startswith("retired")


def apply_metadata(instances: list[Instance], metadata: dict) -> None:
    """Report facts read from the narrative (reverse-metadata.json): {entity: {attribute: {value, page}}}. A
    non-numeric fact fills every projected instance of its entity where nothing else gave that attribute; a numeric
    fact fills only an entity that has no instance from the cells, which gets one, "from the narrative"."""
    for entity, facts in metadata.items():
        targets = [i for i in instances if i.entity == entity]
        from_cells = bool(targets)
        if not targets and all(f.get("fill_only") for f in facts.values()):
            continue    # facts that only fill rows the cells made (a currency from the country), never a new row
        if not targets:
            targets = [Instance(entity, "from the narrative")]
            instances.append(targets[0])
        for inst in targets:
            for attr, fact in facts.items():
                if attr in inst.values:
                    continue    # a QRT cell or the projection file already gives it; narrative figures do not override
                if from_cells and isinstance(fact["value"], (int, float)) and not isinstance(fact["value"], bool):
                    continue    # a narrative amount (printed unit, undertaking grain) never fills a cell-built row
                inst.values[attr] = Decimal(str(fact["value"])) if isinstance(fact["value"], (int, float)) and not isinstance(fact["value"], bool) else fact["value"]
                inst.sources[attr] = [f"narrative p.{fact.get('page', '?')}"]
                if isinstance(inst.values[attr], Decimal):
                    # the rounding of the figure as the text gives it: half its last digit
                    inst.half[attr] = Decimal("0.5").scaleb(inst.values[attr].as_tuple().exponent)
                inst.missing.pop(attr, None)


SYSTEM_FIELD = re.compile(r"^(createdAt|updatedAt|createdBy|sourceSystem|interfacePublishedAt|calculatedAt|recordedAt|"
                          r"produced\w*|contribution\w*|\w*By(UserId|Issuer))$|Id$|Ids$")
OTHER_REGIME = re.compile(r"ifrs|ics|iaig|csm|finma|pra|fca|lossComponent|contractualServiceMargin|currentEstimate|"
                          r"marginOverCurrentEstimate|lloyds", re.I)


def attribute_coverage(index: dict[str, Entity], names: list[str], instances: list[Instance],
                       pipeline: dict[str, list[str]], narrative: dict[str, dict]) -> list[dict]:
    """For every attribute of every slice entity, where a public SFCR can fill it from: a QRT cell, a report fact,
    the narrative, a cell the mapping pipeline relates to it, or nowhere (with system fields and other regimes apart)."""
    filled = {}
    for inst in instances:
        for attr, src in inst.sources.items():
            kind = "QRT cell" if src and re.match(r"S\.\d\d", src[0]) else "report fact"
            filled.setdefault((inst.entity, attr), kind)
    rows = []
    for name in names:
        for attr, meta in index[name].attributes.items():
            if (name, attr) in filled:
                where = filled[(name, attr)]
            elif attr in narrative.get(name, {}):
                where = "narrative"
            elif f"{name}.{attr}" in pipeline:
                where = "related QRT cell (pipeline)"
            elif SYSTEM_FIELD.search(attr):
                where = "system or link field"
            elif OTHER_REGIME.search(attr):
                where = "other regime (IFRS 17, ICS, UK, CH)"
            else:
                where = "not in a public SFCR"
            rows.append({"entity": name, "attribute": attr, "mandatory": bool(meta.get("mandatory")), "where": where})
    return rows


def unhomed_cells(cells: list[dict], labels: dict[str, dict], pipeline_rows: dict[str, dict], used: set[str],
                  extension_metrics: set[str]) -> list[dict]:
    """Every non-zero printed cell with the ontology home it has: an attribute this projection fills, the target the
    mapping pipeline gave it (attribute or term only), or none; and whether a PROVISIONAL ReportingMeasure instance
    of the extension covers its DPM metric."""
    out = []
    for c in cells:
        if c.get("value") in (None, "0") or c["code"] in used:
            continue
        row = pipeline_rows.get(c["code"], {})
        target = row.get("object_label", "")
        home = ("attribute (pipeline)" if "." in target else "term only (pipeline)" if target else "none")
        meta = labels.get(c["code"], {})
        out.append({"code": c["code"], "template": c["template"], "row_label": meta.get("row_label", ""),
                    "col_label": meta.get("col_label", ""), "home": home, "target": target,
                    "predicate": row.get("predicate_id", ""),
                    "extension": "ReportingMeasure instance" if meta.get("metric") in extension_metrics else ""})
    return out


def column_labels(path: Path) -> dict[str, str]:
    """"template/column" -> the last part of the DPM column label (a line of business for S.05/S.12/S.17)."""
    if not path.exists():
        return {}
    out = {}
    for c in json.loads(path.read_text()):
        out.setdefault(f"{c['template']}/{c['col']}", c.get("col_label", "").split(" / ")[-1])
    return out


MAPPINGS = Path(__file__).resolve().parents[2] / "mappings"


def pipeline_index() -> tuple[dict[str, list[str]], dict[str, dict], set[str]]:
    """From the committed mappings: attribute -> cells the eiopa-aps run related to it; cell -> its mapping row; and
    the DPM metrics the metric-level eiopa run mapped (loaded on the clone as PROVISIONAL ReportingMeasure instances)."""
    import csv
    aps = list(csv.DictReader((MAPPINGS / "eiopa-aps" / "mapping.tsv").open(), delimiter="\t"))
    by_attr: dict[str, list[str]] = {}
    for r in aps:
        if r["status"] != "gap" and "." in r["object_label"]:
            by_attr.setdefault(r["object_label"], []).append(r["subject_id"])
    by_cell = {r["subject_id"]: r for r in aps if r["status"] != "gap"}
    metric = list(csv.DictReader((MAPPINGS / "eiopa" / "mapping.tsv").open(), delimiter="\t"))
    loaded = {r["subject_id"].rpartition(".")[2] for r in metric if r["kind"] == "metric" and r["status"] != "gap"}
    return by_attr, by_cell, loaded


def merge_facts(metadata: dict, extra: dict) -> dict:
    """Report facts from the narrative reading plus extra facts (for attributes a patch adds), each with its page.
    A fact the narrative reading already gives is kept; an extra fact only fills a gap."""
    merged = json.loads(json.dumps(metadata))
    for entity, facts in extra.items():
        for attr, fact in facts.items():
            merged.setdefault(entity, {}).setdefault(attr, fact)
    return merged


def reverse_insurer(spec: dict, onto: dict, folder: Path, extra_facts: dict | None = None) -> dict:
    index = entity_index(onto)
    cells = json.loads((folder / "cells.json").read_text())
    instances = project(spec, cells, index, column_labels(folder.parent / "cells-2.8.2.json"))
    meta_path = folder / "reverse-metadata.json"
    metadata = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if metadata or extra_facts:
        apply_metadata(instances, merge_facts(metadata, extra_facts or {}))
    rules = onto["dqRulesCatalog"]["rules"]
    results = []
    for inst in instances:
        eid = index[inst.entity].id
        for r in rules:
            if eid in r.get("appliesTo", []):
                results.append(evaluate_rule(r, index, inst, instances))
    by_attr, by_cell, loaded = pipeline_index()
    narrative_path = folder / "reverse-narrative.json"
    narrative = json.loads(narrative_path.read_text()) if narrative_path.exists() else {}
    dpm = {c["code"]: c for c in json.loads((folder.parent / "cells-2.8.2.json").read_text())}
    used = {code for i in instances for src in i.sources.values() for code in src}
    return {"coverage": attribute_coverage(index, solvency_slice(index), instances, by_attr, narrative),
            "unhomed": unhomed_cells(cells, dpm, by_cell, used, loaded),
            "instances": [{"entity": i.entity, "label": i.label,
                           "values": {k: (str(v) if isinstance(v, Decimal) else v) for k, v in i.values.items()},
                           "sources": i.sources, "missing": i.missing} for i in instances],
            "rules": results, "identities": check_identities(spec, cells)}


NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
DATE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")


def typed_fact(value: object, meta: dict) -> object | None:
    """A narrative value as the attribute's data type, or None when it cannot be read as that type."""
    if value is None or (isinstance(value, str) and value.strip().lower() in {"null", "none", "n/a", ""}):
        return None
    kind = (meta.get("dataType") or "STRING").upper()
    text = value if isinstance(value, str) else json.dumps(value) if not isinstance(value, (int, float, bool)) else value
    if kind == "BOOLEAN":
        if isinstance(value, bool):
            return value
        low = str(text).strip().lower()
        return True if low in {"true", "yes"} else False if low in {"false", "no"} else None
    if kind in {"DECIMAL", "INTEGER", "FLOAT", "DOUBLE"}:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return value
        m = NUMBER.search(str(text))
        return float(m.group().replace(",", "")) if m else None
    if kind in {"DATE", "TIMESTAMP"}:
        m = DATE.search(str(text))
        return m.group(1) if m else None
    if kind == "ENUM":
        allowed = meta.get("allowedValues") or []
        return text if text in allowed else None
    if kind.endswith("[]"):
        return value if isinstance(value, list) else [text]
    return str(text)


def import_narrative(narrative: dict, index: dict[str, Entity]) -> tuple[dict, dict]:
    """From a narrative reading ({"populated": [{entity, attribute, value, page, evidence, confidence}]}): the facts
    typed for the rules (high and medium confidence, attributes the entity has, values of the right type) and every
    populated attribute with its evidence, for coverage."""
    facts: dict[str, dict] = {}
    seen: dict[str, dict] = {}
    for p in narrative.get("populated", []):
        entity, attr = p.get("entity"), p.get("attribute")
        if entity not in index or attr not in index[entity].attributes:
            continue
        seen.setdefault(entity, {})[attr] = {k: p.get(k) for k in ("value", "page", "evidence", "confidence")}
        if p.get("confidence") not in {"high", "medium"}:
            continue
        typed = typed_fact(p.get("value"), index[entity].attributes[attr])
        if typed is not None and attr not in facts.get(entity, {}):
            facts.setdefault(entity, {})[attr] = {"value": typed, "page": p.get("page")}
    return facts, seen


def incubator_root() -> Path:
    """The git checkout of the Verum ontology, from $VERUM_INCUBATOR (the ontology is not part of this repository)."""
    root = os.environ.get("VERUM_INCUBATOR")
    if not root:
        raise EnvironmentError("VERUM_INCUBATOR is not set: point it at a git checkout of the Verum ontology")
    return Path(root)


def main(argv: list[str]) -> None:
    if argv[0] == "--narrative":
        # sfcr_reverse.py --narrative <sha> <narrative.json> <slug>: typed facts and coverage evidence from a reading
        onto = load_ontology(incubator_root(), argv[1])
        facts, seen = import_narrative(json.loads(Path(argv[2]).read_text()), entity_index(onto))
        folder = Path("out/sfcr") / argv[3]
        (folder / "reverse-metadata.json").write_text(json.dumps(facts, indent=1))
        (folder / "reverse-narrative.json").write_text(json.dumps(seen, indent=1))
        print(argv[3], sum(len(v) for v in facts.values()), "typed facts;", sum(len(v) for v in seen.values()), "populated")
        return
    spec = yaml.safe_load(Path(argv[0]).read_text())
    if "base" in spec:
        # a run file: the base projection with its model settings overridden (patched copy, overlay, output folder)
        base = yaml.safe_load(Path(spec["base"]).read_text())
        spec = {**base, "model": {**base["model"], **spec["model"]}}
    model = spec["model"]
    sha = model["sha"]
    # model.file: a patched copy of the monolith; model.out: where this run writes (the inputs stay in out/sfcr)
    onto = load_ontology_file(Path(model["file"])) if model.get("file") else load_ontology(incubator_root(), sha)
    if model.get("overlay"):
        spec = merge_projection(spec, yaml.safe_load(Path(model["overlay"]).read_text()))
    spec = drop_identities(spec, model.get("skip_identities", []))
    inputs, out = Path("out/sfcr"), Path(model.get("out", "out/sfcr"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "reverse-ontology.json").write_text(json.dumps(ontology_findings(onto, model.get("label", sha)), indent=1))
    for slug in argv[1:]:
        facts = Path(model["facts"]) / f"{slug}.json" if model.get("facts") else None
        extra = json.loads(facts.read_text()) if facts and facts.exists() else {}
        result = reverse_insurer(spec, onto, inputs / slug, extra)
        (out / slug).mkdir(exist_ok=True)
        (out / slug / "reverse.json").write_text(json.dumps(result, indent=1))
        counts: dict[str, int] = {}
        for r in result["rules"]:
            counts[r["result"]] = counts.get(r["result"], 0) + 1
        print(slug, counts, {r["id"]: r["result"] for r in result["identities"]})


if __name__ == "__main__":
    main(sys.argv[1:])
