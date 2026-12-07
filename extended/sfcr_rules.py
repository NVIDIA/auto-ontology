# ABOUTME: Runs Verum data-quality rules on figures read from a public SFCR: each rule's own SQL from the pinned model,
# ABOUTME: in DuckDB, on one-row tables built from reviewed bindings. A missing input means "not evaluated", never "pass".
# SPDX-License-Identifier: Apache-2.0
"""Usage (from nvidia-verum/):

    uv run --project .. python sfcr_rules.py sfcr_bindings.yaml out/sfcr/<slug>/cells.json \\
        out/sfcr/<slug>/rules.json

A violation-select rule (SELECT ... FROM analytics.<table> WHERE <violation>) passes when it returns no row; a
predicate rule (a boolean expression on camelCase attributes) passes when the expression is true. Each configured
row of a rule becomes one table row whose columns are the rule's inputs; the inputs come from bindings, whose values
are the printed cell values scaled to currency units (EUR thousands x 1,000) or ratios (percent / 100).
"""

from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

import duckdb
import yaml

def incubator_path(relative: str) -> Path:
    """A path in the Verum ontology checkout ($VERUM_INCUBATOR; the ontology is not part of this repository)."""
    root = os.environ.get("VERUM_INCUBATOR")
    if not root:
        raise EnvironmentError("VERUM_INCUBATOR is not set: point it at a git checkout of the Verum ontology")
    return Path(root) / relative


SCALE = {"thousands": Decimal(1000), "millions": Decimal(1_000_000), "units": Decimal(1)}
TABLE = re.compile(r"\bFROM\s+analytics\.(\w+)", re.I)
SELECTED = re.compile(r"^\s*SELECT\s+(.*?)\s+FROM\b", re.I | re.S)


@dataclass
class Model:
    version: str
    rules: dict[str, dict]
    attributes: dict[str, str] = field(default_factory=dict)   # "Term.attribute" -> definition
    entities: dict[str, str] = field(default_factory=dict)     # entity id ("ent-own-funds") -> term name ("OwnFunds")

    def has_attribute(self, name: str) -> bool:
        return name in self.attributes

    def description(self, name: str) -> str:
        return self.attributes.get(name, "")


def load_model(path: Path) -> Model:
    onto = json.loads(Path(path).read_text())["ontology"]
    attributes: dict[str, str] = {}
    entities: dict[str, str] = {k: v["entityName"] for k, v in onto.get("objectProperties", {}).items() if "entityName" in v}
    for domain in onto.get("entityDomains", []):
        for entity in domain.get("entities", []):
            entities[entity["id"]] = entity["name"]
            for a in entity.get("coreAttributes", []):
                name = a["name"] if isinstance(a, dict) else a
                attributes.setdefault(f"{entity['name']}.{name}", "")
    for props in onto.get("objectProperties", {}).values():
        for p in props.get("properties", []):
            key = f"{props['entityName']}.{p['name']}"
            attributes[key] = p.get("businessDescription") or p.get("description") or attributes.get(key, "")
    rules = {r["id"]: r for r in onto.get("dqRulesCatalog", {}).get("rules", [])}
    return Model(onto["version"], rules, attributes, entities)


def _plain(name: str) -> str:
    return name.replace("_", "").lower()


def reads_attribute(rule: dict, column: str, attribute: str, model: Model) -> bool:
    """True when the rule input column is the given Term.attribute: the term is one the rule applies to, and the column
    is the attribute's name in snake_case or camelCase. A column "table.column" (a rule over joined tables) also names
    the table, which must be the term's table."""
    term, _, name = attribute.partition(".")
    terms = {model.entities.get(e, e) for e in rule.get("appliesTo", [])}
    table, _, col = column.rpartition(".")
    return term in terms and _plain(name) == _plain(col) and (not table or _plain(table) == _plain(term))


def binding_value(binding: dict, cells: dict[str, dict]) -> dict:
    """The binding's value in currency units or as a ratio: the sum of its cells, when every cell has an agreed value.
    "alternatives" are other cell lists for the same figure (S.28.01 or S.28.02: a report prints one of them); the
    first list that the report prints fully gives the value. "stated" keeps each cell's unit and value as the report
    states them, for tolerances that follow printed precision."""
    for codes in [binding["cells"], *binding.get("alternatives", [])]:
        if all(cells.get(c, {}).get("value") is not None for c in codes):
            return _cells_value(binding["id"], codes, cells)
    missing = [c for c in binding["cells"] if cells.get(c, {}).get("value") is None]
    return {"value": None, "missing": missing, "unit": "", "stated": []}


def _cells_value(binding_id: str, codes: list[str], cells: dict[str, dict]) -> dict:
    total, units = Decimal(0), set()
    for code in codes:
        c = cells[code]
        if c["unit"] == "percent":
            total += Decimal(c["value"]) / 100
            units.add("ratio")
        else:
            currency, _, scale = c["unit"].partition(" ")
            total += Decimal(c["value"]) * SCALE.get(scale or "units", Decimal(1))
            units.add(currency)
    if len(units) != 1:
        raise ValueError(f"binding {binding_id} mixes units {sorted(units)}")
    return {"value": total, "missing": [], "unit": units.pop(),
            "stated": [{"unit": cells[c]["unit"], "printed": cells[c]["value"]} for c in codes]}


def stated_tolerance(tolerance: dict | None, stated: list[dict]) -> dict[str, Decimal]:
    """Tolerance parameters of a rule whose tolerance follows the precision the figures were stated with: a ratio
    printed as a percent with d decimals is exact to half its last digit; an identity of n rounded amounts in unit u
    can be off by n x u / 2."""
    if not tolerance or tolerance.get("basis") != "stated-precision":
        return {}
    if tolerance["kind"] == "ratio":
        decimals = max((len(s["printed"].partition(".")[2]) for s in stated if s["unit"] == "percent"), default=0)
        return {"ratio_tolerance": Decimal("0.5").scaleb(-decimals) / 100}
    scale = max((SCALE.get(s["unit"].partition(" ")[2] or "units", Decimal(1)) for s in stated if s["unit"] != "percent"),
                default=Decimal(1))
    return {"amount_tolerance": Decimal("0.5") * scale * tolerance.get("figures", 1)}


def half_units(stated: list[dict]) -> Decimal:
    """The most that the rounding of the printed cells behind one input can hide: half the last printed digit of each
    cell, added up, in currency units (a ratio: as a fraction)."""
    total = Decimal(0)
    for s in stated:
        if s["unit"] == "percent":
            decimals = len(s["printed"].partition(".")[2])
            total += Decimal("0.5").scaleb(-decimals) / 100
        else:
            total += Decimal("0.5") * SCALE.get(s["unit"].partition(" ")[2] or "units", Decimal(1))
    return total


def _passes_within_rounding(rule: dict, sql: str, inputs: dict[str, Decimal], half: dict[str, Decimal], label: str) -> bool:
    """True when some combination of the inputs moved by -half, 0 or +half passes: the fail is then a rounding artefact of
    the printed figures (the rule's own tolerance is right for full-precision data)."""
    import itertools

    movable = [n for n in inputs if half.get(n)][:6]
    for corner in itertools.product((-1, 0, 1), repeat=len(movable)):
        if not any(corner):
            continue
        moved = {**inputs, **{n: inputs[n] + d * half[n] for n, d in zip(movable, corner)}}
        ok = (_run_violation_select(sql, moved, label) if rule["evaluationStyle"] == "violation-select"
              else _run_predicate(sql, moved))
        if ok:
            return True
    return False


def _check_inputs(rule: dict, inputs: dict) -> None:
    for name in inputs:
        if not re.search(rf"\b{re.escape(name.rpartition('.')[2])}\b", rule["sqlExpression"]):
            raise ValueError(f"input {name} is not named in rule {rule['id']}")


ID_COLUMN = re.compile(r"\b(\w+_id|\w+Id)\b")
BINDER_COLUMN = re.compile(r'column (?:named )?"(\w+)"')


def model_attribute(model: Model, rule: dict, column: str) -> str | None:
    """The attribute of the rule's entities that a SQL column names (snake_case or camelCase, any letter case)."""
    key = column.replace("_", "").lower()
    names = {model.entities.get(e, e) for e in rule.get("appliesTo", [])}
    return next((a.partition(".")[2] for a in model.attributes
                 if a.partition(".")[0] in names and a.partition(".")[2].lower() == key), None)


def _run_violation_select(sql: str, inputs: dict[str, Decimal], label: str) -> bool:
    """One one-row table per table the rule reads: inputs named "table.column" go to that table, plain inputs to the
    rule's FROM table. Every id column the SQL names holds the row label, so joins on ids match."""
    tables: dict[str, dict[str, Decimal]] = {}
    for name, value in inputs.items():
        table, _, col = name.rpartition(".")
        tables.setdefault(table or TABLE.search(sql).group(1), {})[col] = value
    ids = sorted(set(ID_COLUMN.findall(sql)))
    db = duckdb.connect()
    db.execute("create schema analytics")
    for table, cols in tables.items():
        id_cols = [i for i in ids if i not in cols]
        columns = [f'"{i}" varchar' for i in id_cols] + [f'"{n}" decimal(38, 6)' for n in cols]
        db.execute(f"create table analytics.{table} ({', '.join(columns)})")
        names = id_cols + list(cols)
        values = [label] * len(id_cols) + list(cols.values())
        db.execute(f"insert into analytics.{table} ({', '.join(chr(34) + n + chr(34) for n in names)}) "
                   f"values ({', '.join('?' * len(values))})", values)
    return not db.execute(sql).fetchall()


def _run_predicate(sql: str, inputs: dict[str, Decimal]) -> bool:
    db = duckdb.connect()
    db.execute(f"create table t ({', '.join(f'{n} decimal(38, 6)' for n in inputs)})")
    db.execute(f"insert into t values ({', '.join('?' * len(inputs))})", list(inputs.values()))
    return bool(db.execute(f"select ({sql}) from t").fetchone()[0])


def run_rule(rule: dict, rows: list[dict]) -> list[dict]:
    """One result per row: pass, fail, or not evaluated (with the inputs that had no value)."""
    out = []
    for row in rows:
        inputs = row["inputs"]
        _check_inputs(rule, inputs)
        missing = [n for n, v in inputs.items() if v is None and n not in row.get("nullable", ())]
        shown = {n: (str(v) if v is not None else None) for n, v in inputs.items()}
        if missing:
            out.append({"label": row["label"], "result": "not evaluated", "missing": missing, "inputs": shown})
            continue
        sql = rule["sqlExpression"]
        for name, value in row.get("parameters", {}).items():
            sql = sql.replace("{" + name + "}", str(value))
        try:
            if rule["evaluationStyle"] == "violation-select":
                ok = _run_violation_select(sql, inputs, row["label"])
            elif rule["evaluationStyle"] == "predicate":
                ok = _run_predicate(sql, inputs)
            else:
                raise ValueError(f"rule {rule['id']}: unknown evaluation style {rule['evaluationStyle']}")
        except duckdb.BinderException as exc:  # the SQL names a column that no binding and no id column gives
            column = BINDER_COLUMN.search(str(exc))
            out.append({"label": row["label"], "result": "ill-formed", "missing": [], "inputs": shown,
                        "why": str(exc).splitlines()[0][:200], "column": column.group(1) if column else None})
            continue
        result = "pass" if ok else "fail"
        if not ok and row.get("half") and _passes_within_rounding(rule, sql, inputs, row["half"], row["label"]):
            result = "fail (rounding only)"
        out.append({"label": row["label"], "result": result, "missing": [], "inputs": shown})
    return out


def rule_result(rows: list[dict]) -> str:
    results = {r["result"] for r in rows}
    if "fail" in results:
        return "fail"
    if "fail (rounding only)" in results:
        return "fail (rounding only)"
    if "ill-formed" in results:
        return "ill-formed"
    return "not evaluated" if "not evaluated" in results or not rows else "pass"


def with_read_inputs(row: dict, rule: dict) -> dict:
    """A rule row with the inputs that only some versions of the rule read: "if_read" and "optional" inputs join the
    row only when the rule's SQL names the column (a patched rule reads more than the pinned one). An empty "optional"
    input goes to the rule as NULL (the rule handles it, for example with COALESCE); an empty "if_read" input leaves
    the row not evaluated, like any other input."""
    def read(col: str) -> bool:
        return bool(re.search(rf"\b{re.escape(col.rpartition('.')[2])}\b", rule["sqlExpression"]))
    extra = {**row.get("if_read", {}), **row.get("optional", {})}
    return {**row, "inputs": {**row["inputs"], **{c: b for c, b in extra.items() if read(c)}},
            "nullable": [c for c in row.get("optional", {}) if read(c)]}


def evaluate(config: dict, model: Model, cells: list[dict]) -> list[dict]:
    by_code = {c["code"]: c for c in cells}
    values = {b["id"]: binding_value(b, by_code) for b in config["bindings"]}
    results = []
    attribute_of = {b["id"]: b["attribute"] for b in config["bindings"]}
    for rc in config["rules"]:
        rule = model.rules[rc["id"]]
        rows = []
        for configured in rc["rows"]:
            row = with_read_inputs(configured, rule)
            mismatched = {col: f"binding {b} names {attribute_of[b]}; the rule reads {col} of "
                               f"{', '.join(model.entities.get(e, e) for e in rule.get('appliesTo', []))}"
                          for col, b in row["inputs"].items() if b and not reads_attribute(rule, col, attribute_of[b], model)}
            stated = [s for col, b in row["inputs"].items() if b and col not in mismatched for s in values[b]["stated"]]
            rows.append({"label": row["label"], "bindings": row["inputs"], "mismatched": mismatched,
                         "parameters": stated_tolerance(rule.get("tolerance"), stated),
                         "half": {col: half_units(values[b]["stated"]) for col, b in row["inputs"].items()
                                  if b and col not in mismatched and values[b]["stated"]},
                         "inputs": {col: (values[b]["value"] if b and col not in mismatched else None)
                                    for col, b in row["inputs"].items()},
                         "nullable": row["nullable"]})
        try:
            ran = run_rule(rule, rows)
        except ValueError as exc:  # the bindings give a column the rule's SQL does not read
            ran = [{"label": row["label"], "result": "ill-formed", "missing": [], "why": str(exc),
                    "inputs": {n: (str(v) if v is not None else None) for n, v in row["inputs"].items()}} for row in rows]
        for r in ran:  # a column of the model that no binding gives is a missing input, not an ill-formed rule
            attribute = model_attribute(model, rule, r["column"]) if r.get("column") else None
            if r["result"] == "ill-formed" and attribute:
                r.update(result="not evaluated", missing=[attribute])
        for r, row in zip(ran, rows):
            r["bindings"] = row["bindings"]
            r["mismatched"] = row["mismatched"]
            r["parameters"] = {k: str(v) for k, v in row["parameters"].items()}
        results.append({"id": rule["id"], "name": rule.get("name", ""), "severity": rule.get("severity", ""),
                        "description": rule.get("description", ""), "sql": rule["sqlExpression"],
                        "evaluation_style": rule["evaluationStyle"], "applies_to": rule.get("appliesTo", []),
                        "fit": rc.get("fit", ""), "plain": rc.get("plain", ""), "check": rc.get("check"),
                        "result": rule_result(ran), "rows": ran})
    return results


def load_proposals(path: Path) -> dict[str, dict]:
    """Proposed rules (shaped like dqRulesCatalog rules) from a proposal file, by id."""
    return {r["id"]: r for r in yaml.safe_load(Path(path).read_text())["rules"]}


def evaluate_proposed(config: dict, model: Model, cells: list[dict]) -> list[dict]:
    """Runs the proposed rules named in config["proposals"] with the same bindings, apart from the model's rules."""
    proposals = config.get("proposals")
    if not proposals:
        return []
    rules = load_proposals(incubator_path(proposals["path"]))
    results = evaluate({"bindings": config["bindings"], "rules": proposals["rules"]},
                       Model(model.version, rules, model.attributes, model.entities), cells)
    for r in results:
        r["proposal"] = rules[r["id"]].get("proposal", {})
    return results


def main(argv: list[str]) -> None:
    config = yaml.safe_load(Path(argv[0]).read_text())
    model = load_model(incubator_path(config["model"]["path"]))
    if model.version != config["model"]["version"]:
        raise SystemExit(f"model is {model.version}, bindings pin {config['model']['version']}")
    cells = json.loads(Path(argv[1]).read_text())
    results = evaluate(config, model, cells)
    Path(argv[2]).write_text(json.dumps(results, indent=1))
    proposed = evaluate_proposed(config, model, cells)
    Path(argv[2]).with_name("proposed-rules.json").write_text(json.dumps(proposed, indent=1))
    for r in results:
        print(f"{r['result']:14} {r['id']}")


if __name__ == "__main__":
    main(sys.argv[1:])
