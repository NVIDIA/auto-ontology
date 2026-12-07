# ABOUTME: Turns Guidewire Explore model data dictionaries (one CSV per analytics model) into a Postgres schema plus lineage.
# ABOUTME: Columns group by source table across models; formula and parameter rows are dropped, swapped table/column fixed.
# SPDX-License-Identifier: Apache-2.0
"""Usage: python explore_to_ddl.py <database> <out dir> <dictionary csv...>

Each dictionary row is one model column: business label, description, attribute or measure, data type, source table
and source column. Formula rows have no physical source and parameter rows are report settings, so both are left out.
Some Billing dictionaries put the table in the column field; a field that looks like an Explore table name wins.
"""

from __future__ import annotations

import csv
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from policycenter_to_ddl import _quote

PG_TYPES = {"text": "text", "varchar": "text", "number": "numeric", "integer": "integer", "int32": "integer",
            "int64": "bigint", "date": "date", "date_time": "timestamp", "boolean": "boolean"}
TABLE_NAME = re.compile(r"^(efr_|gw_|bim_)", re.I)
BANNER = re.compile(r"\nModel:\s*(?:GW - )?([^\n]+)")
PRODUCTS = {"ExploreForBilling": "Explore for Billing", "ExploreForClaims": "Explore for Claims",
            "ExploreForPolicy": "Explore for Policy", "ExplorePredictBIM": "Explore Predict BIM"}


@dataclass
class Column:
    name: str
    label: str
    description: str
    pg_type: str
    measure: bool


@dataclass
class Table:
    name: str
    product: str
    models: list[str] = field(default_factory=list)
    columns: list[Column] = field(default_factory=list)


def _source(table: str, column: str) -> tuple[str, str]:
    table, column = table.strip(), column.strip()
    if TABLE_NAME.match(column) and not TABLE_NAME.match(table):
        table, column = column, table
    return re.sub(r"\s*\(alias:.*\)$", "", table).lower(), column.lower()


def load(paths: list[Path]) -> dict[str, Table]:
    tables: dict[str, Table] = {}
    for path in paths:
        rows = list(csv.reader(open(path, encoding="utf-8-sig")))
        product = PRODUCTS[re.search(r"-(Explore\w+?)-ModelDataDictionary", path.name).group(1)]
        model_name = f"{product}: {BANNER.search(rows[0][0]).group(1).strip()}"
        for r in rows[1:]:
            if len(r) < 7 or not r[1].strip() or r[3].strip().lower() == "parameter" or "Formula" in (r[5], r[6]):
                continue
            name, column = _source(r[5], r[6])
            t = tables.setdefault(name, Table(name, product))
            if model_name not in t.models:
                t.models.append(model_name)
            if any(c.name == column for c in t.columns):
                continue
            t.columns.append(Column(column, r[1].strip(), " ".join(r[2].split()), PG_TYPES.get(r[4].strip().lower(), "text"),
                                    r[3].strip().lower() == "measure"))
    return tables


def _comment(c: Column) -> str:
    return f'{"Measure" if c.measure else "Attribute"} "{c.label}": {c.description}'.strip()


def postgres_sql(tables: dict[str, Table]) -> str:
    out = []
    for t in tables.values():
        sql = f"create table {t.name} (\n" + ",\n".join(f"  {c.name} {c.pg_type}" for c in t.columns) + "\n);\n"
        sql += f"comment on table {t.name} is {_quote('Explore source table used by: ' + ', '.join(t.models) + '.')};\n"
        sql += "".join(f"comment on column {t.name}.{c.name} is {_quote(_comment(c))};\n" for c in t.columns)
        out.append(sql)
    return "\n".join(out)


def lineage(tables: dict[str, Table], database: str) -> list[dict[str, str]]:
    return [
        {"database": database, "table": t.name, "column": c.name, "source_id": f"{t.name}.{c.name}", "source_name": c.label,
         "entity": t.name, "type": c.pg_type, "kind": "attribute", "target": "", "platform": "", "extension": "",
         "description": _comment(c), "entity_description": "Used by: " + ", ".join(t.models), "subject_area": t.product}
        for t in tables.values() for c in t.columns
    ]


def main(database: str, out_dir: Path, paths: list[Path]) -> None:
    tables = load(paths)
    rows = lineage(tables, database)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{database}.sql").write_text(postgres_sql(tables))
    with open(out_dir / "columns.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(paths)} dictionaries, {len(tables)} tables, {len(rows)} columns, "
          f"{sum(c.measure for t in tables.values() for c in t.columns)} measures")


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]), [Path(a) for a in sys.argv[3:]])
