# ABOUTME: Turns Oasis LMF Open Exposure Data (input fields, code lists) and Open Results Data (result tables) into Postgres plus lineage.
# ABOUTME: One table per OED file and ORD result table, one code table per list; fields link to their code table by name rule.
# SPDX-License-Identifier: Apache-2.0
"""Usage: python oed_to_ddl.py <OpenExposureData dir> <OpenResultsData Schema dir> <out dir>

OED: OEDInputFields.csv names the files each field belongs to ("Acc; Loc"); each file (Acc, Loc, ReinsInfo, ReinsScope)
becomes a table. Code lists come from the value CSVs (occupancy, construction, peril, coverage, financial terms, country,
currency, every OtherValues category). ORD: ORD_Data_Types.csv is a grid with one Field/Data Type pair per result table;
descriptions come from ORD_List_of_Fields.csv. The ORD enumerations (perspective, EP type, EP calculation, sample type)
are code tables too. Writes oasis.sql, columns.csv and typelists.json.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from eti_to_ddl import ident
from policycenter_to_ddl import _quote

DATABASE = "oasis"
LINEAGE_COLUMNS = ["database", "table", "column", "source_id", "source_name", "entity", "type", "kind", "target", "platform",
                   "extension", "description", "entity_description", "subject_area"]
OED_FILES = {
    "Acc": ("Account and policy financial terms: limits, deductibles, layers and currency per portfolio and account.",
            "OED exposure"),
    "Loc": ("Location and exposure characteristics: address, values, occupancy, construction and vulnerability modifiers.",
            "OED exposure"),
    "ReinsInfo": ("Reinsurance treaty terms: treaty type, percentages, limits, attachments and premium.", "OED reinsurance"),
    "ReinsScope": ("Reinsurance scope: which accounts, policies and locations each reinsurance treaty applies to.",
                   "OED reinsurance"),
}
PG_TYPES = {"tinyint": "smallint", "smallint": "smallint", "int": "integer", "32-bit integer": "integer",
            "float": "double precision", "decimal": "numeric", "date": "date", "smalldatetime": "timestamp"}
KEY_FIELDS = {"PortNumber", "AccNumber", "PolNumber", "LocNumber", "ReinsNumber"}
FINANCIAL_FIELDS = (("DedCode", re.compile(r"DedCode\d")), ("DedType", re.compile(r"DedType\d")),
                    ("LimitCode", re.compile(r"LimitCode\d")), ("LimitType", re.compile(r"LimitType\d")),
                    ("PayOutType", re.compile(r"^PayOutType$")), ("TriggerType", re.compile(r"^TriggerType$")),
                    ("CondClass", re.compile(r"^CondClass$")))
ORD_FIELD_LISTS = {"EPType": "ord_codes_ep_type", "EPCalc": "ord_codes_ep_calc", "SampleType": "ord_codes_sample_type"}


@dataclass
class Field:
    name: str
    source_type: str
    description: str
    status: str = ""


@dataclass
class Code:
    code: str
    name: str
    description: str


@dataclass
class CodeTable:
    name: str
    table: str
    description: str
    codes: list[Code]


def read_csv(path: Path) -> list[list[str]]:
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.reader(fh))


def read_table(path: Path, first_header_cell: str) -> list[dict[str, str]]:
    """Rows under the header row whose first cell is *first_header_cell*; anything above it is preamble."""
    rows = read_csv(path)
    start = next(i for i, r in enumerate(rows) if r and r[0].strip() == first_header_cell)
    header = [h.strip() for h in rows[start]]
    return [dict(zip(header, r)) for r in rows[start + 1:] if any(c.strip() for c in r)]


def snake(name: str) -> str:
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", "_", name)
    return re.sub(r"[^a-z0-9]+", "_", spaced.lower()).strip("_")


def pg_type(source_type: str) -> str:
    t = source_type.strip().lower()
    if t.startswith("nvarchar"):   # SQL Server unicode text keeps its length
        return "varchar" + t[len("nvarchar"):]
    return PG_TYPES.get(t, t)


def load_oed_fields(oed_dir: Path) -> dict[str, list[Field]]:
    tables: dict[str, list[Field]] = {f: [] for f in OED_FILES}
    for r in read_table(oed_dir / "OEDInputFields.csv", "File Name"):
        for file in (f.strip() for f in r["File Name"].split(";")):
            if file in tables and not any(f.name == r["Input Field Name"] for f in tables[file]):
                tables[file].append(Field(r["Input Field Name"], r["Data Type"].strip(), " ".join(r["Type & Description"].split()),
                                          r["Property field status"].strip()))
    return tables


def _ord_descriptions(ord_dir: Path) -> dict[str, list[tuple[set[str], str]]]:
    out: dict[str, list[tuple[set[str], str]]] = {}
    for r in read_table(ord_dir / "ORD_List_of_Fields.csv", "Category"):
        tables = {t.strip() for t in r["Table/File"].split(",")}
        out.setdefault(r["Proposed Field Name"].strip(), []).append((tables, " ".join(r["Field Name Description"].split())))
    return out


def load_ord_fields(ord_dir: Path) -> dict[str, list[Field]]:
    descriptions = _ord_descriptions(ord_dir)
    grid = read_csv(ord_dir / "ORD_Data_Types.csv")
    tables: dict[str, list[Field]] = {}
    for col, table in ((i, c.strip()) for i, c in enumerate(grid[0]) if c.strip()):
        fields = []
        for r in grid[2:]:
            if len(r) > col + 1 and r[col].strip():
                rows = descriptions.get(r[col].strip(), [])
                text = next((d for t, d in rows if table in t), rows[0][1] if rows else "")
                fields.append(Field(r[col].strip(), r[col + 1].strip(), text))
        tables[table] = fields
    return tables


def _codes(rows: list[dict[str, str]], code: str, name: str, description) -> list[Code]:
    seen: dict[str, Code] = {}
    for r in rows:
        seen.setdefault(r[code].strip(), Code(r[code].strip(), r[name].strip(), description(r)))
    return list(seen.values())


def _note(text: str) -> str:
    return "" if text.strip().upper() == "N/A" else " ".join(text.split())


def load_code_tables(oed_dir: Path, ord_dir: Path) -> dict[str, CodeTable]:
    tables: dict[str, CodeTable] = {}

    def add(name: str, table: str, description: str, codes: list[Code]) -> None:
        tables[table] = CodeTable(name, table, description, codes)

    def values(file: str, first_cell: str) -> list[dict[str, str]]:
        return read_table(oed_dir / f"{file}.csv", first_cell)

    for name, file in (("Occupancy", "OccupancyValues"), ("Construction", "ConstructionValues")):
        add(name, f"oed_codes_{name.lower()}", f"OED {name.lower()} codes ({name}Code)",
            _codes(values(file, "Category"), "OED Code", "Name", lambda r: " ".join(r["Description"].split())))
    add("Peril", "oed_codes_peril", "OED peril codes: each code is a bit, perils combine by adding codes",
        _codes(values("PerilValues", "DB table PerilCode"), "DB table PerilCode", "Peril Description",
               lambda r: f"Input format abbreviation {r['Input format abbreviation']}".strip()))
    add("Coverage", "oed_codes_coverage", "OED coverage codes",
        _codes(values("CoverageValues", "CoverageID"), "CoverageCode", "Description",
               lambda r: "; ".join(x for x in (r["Type"], "" if r["1st/3rd party"] == "n/a" else f"{r['1st/3rd party']} party")
                                   if x)))
    financial = values("FinancialCodeValues", "Financial Term")
    for term in dict.fromkeys(r["Financial Term"] for r in financial):
        add(term, f"oed_codes_financial_{snake(term)}", f"OED financial term code list {term}",
            _codes([r for r in financial if r["Financial Term"] == term], "Code", "Definition", lambda r: _note(r["Notes"])))
    add("Country", "oed_codes_country", "OED country codes (CountryCode)",
        _codes(values("CountryValues", "Category"), "Code", "Name",
               lambda r: f"Offshore region: {r['Offshore']}" if r["Offshore"].strip() else ""))
    add("Currency", "oed_codes_currency", "OED currency codes", _codes(values("CurrencyValues", "Category"), "Code", "Name",
                                                                         lambda r: _note(r["Notes"])))
    other = values("OtherValues", "Category")
    for category in dict.fromkeys(r["Category"] for r in other):
        add(category, f"oed_codes_{snake(category)}", f"OED code list {category}",
            _codes([r for r in other if r["Category"] == category], "Code", "CodeDescription", lambda r: _note(r["Notes"])))
    perspectives = [r for r in read_csv(ord_dir / "ORD_Perspectives.csv") if r and r[0].strip().isdigit()]
    add("Perspective", "ord_codes_perspective", "ORD results perspective: the loss view a result table row reports",
        [Code(r[0].strip(), r[1].strip(), "") for r in perspectives])
    add("EPType", "ord_codes_ep_type", "ORD exceedance probability curve type (EPType)",
        [Code("1", "OEP", "Occurrence exceedance probability: maximum event loss in a period"),
         Code("2", "OEP TVaR", "Tail value at risk of the occurrence loss"),
         Code("3", "AEP", "Aggregate exceedance probability: sum of event losses in a period"),
         Code("4", "AEP TVaR", "Tail value at risk of the aggregate loss")])
    add("EPCalc", "ord_codes_ep_calc", "ORD exceedance probability calculation method (EPCalc)",
        [Code("1", "MeanDR", ""), Code("2", "Full", ""), Code("3", "PerSampleMean", ""), Code("4", "MeanSample", "")])
    add("SampleType", "ord_codes_sample_type", "ORD sample type: how the mean loss was obtained (SampleType)",
        [Code("1", "Analytical", "Mean loss is analytical"), Code("2", "Sampled", "Mean loss is sampled")])
    return tables


def code_table_for(field: str, tables: set[str]) -> str:
    """Code table a field draws its values from, or empty when the field is free-form."""
    if f"oed_codes_{snake(field)}" in tables:
        return f"oed_codes_{snake(field)}"
    target = ""
    if field == "OccupancyCode":
        target = "oed_codes_occupancy"
    elif field == "ConstructionCode":
        target = "oed_codes_construction"
    elif "Peril" in field:
        target = "oed_codes_peril"
    elif field == "CountryCode":
        target = "oed_codes_country"
    elif "Currency" in field:
        target = "oed_codes_currency"
    else:
        for term, pattern in FINANCIAL_FIELDS:
            if pattern.search(field):
                target = f"oed_codes_financial_{snake(term)}"
    return target if target in tables else ""


@dataclass
class Row:
    table: str
    file: str
    field: Field
    target: str
    entity_description: str
    subject_area: str

    @property
    def column(self) -> str:
        return self.field.name.lower()


def _rows(oed_dir: Path, ord_dir: Path) -> list[Row]:
    codes = set(load_code_tables(oed_dir, ord_dir))
    rows = [Row(f"oed_{file.lower()}", file, f, code_table_for(f.name, codes), OED_FILES[file][0], OED_FILES[file][1])
            for file, fields in load_oed_fields(oed_dir).items() for f in fields]
    described = {r["Acroymn"].strip(): f"{r['Table'].strip()}: {' '.join(r['Description'].split())}"
                 for r in read_table(ord_dir / "ORD_Tables.csv", "Category")}
    for table, fields in load_ord_fields(ord_dir).items():
        rows += [Row(f"ord_{table.lower()}", table, f, ORD_FIELD_LISTS.get(f.name, ""), described.get(table, table), "ORD results")
                 for f in fields]
    return rows


def _comment(r: Row) -> str:
    return f"{r.field.description}, required: {r.field.status} (Property)" if r.field.status else r.field.description


def postgres_sql(oed_dir: Path, ord_dir: Path) -> str:
    out = []
    tables: dict[str, list[Row]] = {}
    for r in _rows(oed_dir, ord_dir):
        tables.setdefault(r.table, []).append(r)
    for name, rows in tables.items():
        sql = f"create table {ident(name)} (\n" + ",\n".join(f"  {ident(r.column)} {pg_type(r.field.source_type)}" for r in rows) + "\n);\n"
        sql += f"comment on table {ident(name)} is {_quote(rows[0].entity_description)};\n"
        sql += "".join(f"comment on column {ident(name)}.{ident(r.column)} is {_quote(_comment(r))};\n"
                       for r in rows if _comment(r))
        out.append(sql)
    for t in load_code_tables(oed_dir, ord_dir).values():
        described = any(c.description for c in t.codes)
        columns = ("code", "name", "description") if described else ("code", "name")
        sql = f"create table {t.table} (\n  code text primary key,\n" + ",\n".join(f"  {c} text" for c in columns[1:]) + "\n);\n"
        sql += f"comment on table {t.table} is {_quote(t.description)};\n"
        values = ",\n".join("(" + ", ".join(_quote(v) for v in (c.code, c.name, c.description)[:len(columns)]) + ")" for c in t.codes)
        sql += f"insert into {t.table} ({', '.join(columns)}) values\n{values};\n"
        out.append(sql)
    return "\n".join(out)


def lineage(oed_dir: Path, ord_dir: Path) -> list[dict[str, str]]:
    return [
        {"database": DATABASE, "table": r.table, "column": r.column, "source_id": f"{r.file}.{r.field.name}",
         "source_name": r.field.name, "entity": r.file, "type": pg_type(r.field.source_type),
         "kind": "key" if r.field.name in KEY_FIELDS else "type key" if r.target else "attribute", "target": r.target,
         "platform": "", "extension": "", "description": _comment(r), "entity_description": r.entity_description,
         "subject_area": r.subject_area}
        for r in _rows(oed_dir, ord_dir)
    ]


def typelists(oed_dir: Path, ord_dir: Path) -> list[dict]:
    used: dict[str, list[str]] = {}
    for r in _rows(oed_dir, ord_dir):
        if r.target:
            used.setdefault(r.target, []).append(f"{r.table}.{r.column}")
    return [{"name": t.name, "description": t.description,
             "codes": [{"code": c.code, "name": c.name, "description": c.description, "priority": None, "retired": False}
                       for c in t.codes],
             "table": t.table, "used_by": used.get(t.table, [])}
            for t in load_code_tables(oed_dir, ord_dir).values()]


def main(oed_dir: Path, ord_dir: Path, out_dir: Path) -> None:
    rows = lineage(oed_dir, ord_dir)
    lists = typelists(oed_dir, ord_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{DATABASE}.sql").write_text(postgres_sql(oed_dir, ord_dir))
    with open(out_dir / "columns.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, LINEAGE_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    (out_dir / "typelists.json").write_text(json.dumps(lists, indent=1))
    print(f"{len({r['table'] for r in rows})} tables, {len(rows)} columns, {len(lists)} code tables, "
          f"{sum(len(t['codes']) for t in lists)} codes, {sum(r['kind'] == 'type key' for r in rows)} type keys")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
