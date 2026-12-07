# ABOUTME: Models the WCIO and IAIABC element dictionaries as Postgres record-layout tables (empty, commented).
# ABOUTME: WCIO: one table per product; IAIABC: FROI and SROI tables. Each column remembers its source element id.
# SPDX-License-Identifier: Apache-2.0
"""Usage: python standards_to_ddl.py <mapping-framework dir> <out dir>

Writes wcio.sql, iaiabc.sql and columns.csv (database, table, column, source_id, element name)
so a mapping on a column can be traced back to the standard's element.
"""

from __future__ import annotations

import csv
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

WCIO_PRODUCTS = {
    "wcpols": "WCPOLS: workers compensation policy data (declarations, endorsements, classifications)",
    "wcnoa": "WCNOA: notice of action (cancellation, reinstatement, non-renewal notices)",
    "wcstat": "WCSTAT: unit statistical report (exposure, premium and loss per policy period)",
    "wcrating": "WCRATING: experience rating data (payroll, losses, expected losses)",
    "wccdci": "WCCDCI: detailed claim information (claim-level injury, benefits and costs)",
    "wcrate": "WCRATE: rates, loss costs and rating values by classification",
    "wccpap": "WCCPAP: compliance and assigned risk plan applications",
    "wccrit": "WCCRIT: carrier rating and intermediate calculations",
    "wcmods": "WCMODS: experience modification factors",
    "wccntl": "WCCNTL: control and transmittal records",
    "wcnotify": "WCNOTIFY: notifications between carriers and bureaus",
    "general": "WCIO elements not assigned to a product",
}
IAIABC_REPORTS = {
    "froi": "IAIABC Claims EDI R3.1 First Report of Injury (FROI): employer, employee, injury, claim administrator",
    "sroi": "IAIABC Claims EDI R3.1 Subsequent Report of Injury (SROI): benefits, payments, wages, claim status",
}


@dataclass
class Column:
    name: str
    type: str
    comment: str | None
    source_id: str
    source_name: str


@dataclass
class Table:
    comment: str
    columns: list[Column] = field(default_factory=list)


def postgres_type(fmt: str) -> str:
    f = fmt.strip().upper()
    if "DATE" in f:
        return "date"
    if f.startswith("$"):
        return "numeric(18,2)"
    if f.startswith("%") or f.endswith(" F") or re.fullmatch(r"\d*\.\d+( N)?", f):
        return "numeric"
    if re.search(r"A/N|AN\b|\bA$|\d+A$", f) or f in ("", "HHMM"):
        return "text"
    if re.search(r"(^|\d|\s)N$", f):
        return "numeric"
    return "text"


def column_name(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower().replace("'", "")).strip("_")
    return f"c_{slug}" if slug[:1].isdigit() else slug


_MAX_IDENTIFIER = 63  # Postgres truncates longer identifiers silently


def unique_names(names: list[str]) -> list[str]:
    """*names* cut to Postgres's identifier limit, with ``_2``, ``_3`` on repeats."""
    seen: dict[str, int] = {}
    out = []
    for name in names:
        base = name[:_MAX_IDENTIFIER]
        seen[base] = seen.get(base, 0) + 1
        if seen[base] == 1:
            out.append(base)
        else:
            suffix = f"_{seen[base]}"
            out.append(base[: _MAX_IDENTIFIER - len(suffix)] + suffix)
    return out


def _finish(tables: dict[str, Table]) -> dict[str, Table]:
    for table in tables.values():
        for column, name in zip(
            table.columns, unique_names([c.name for c in table.columns])
        ):
            column.name = name
    return tables


def wcio_tables(rows: list[dict[str, str]]) -> dict[str, Table]:
    tables: dict[str, Table] = {}
    for row in rows:
        formats = dict(re.findall(r"(\w+)\(([^)]*)\)", row.get("product_format") or ""))
        products = [p for p in (row.get("products") or "").split(";") if p] or [
            "general"
        ]
        for product in products:
            key = product.lower()
            table = tables.setdefault(key, Table(WCIO_PRODUCTS.get(key, product)))
            table.columns.append(
                Column(
                    column_name(row["name"]),
                    postgres_type(formats.get(product, "")),
                    row.get("definition") or None,
                    row["den"],
                    row["name"],
                )
            )
    return _finish(tables)


def iaiabc_tables(rows: list[dict[str, str]]) -> dict[str, Table]:
    tables = {key: Table(comment) for key, comment in IAIABC_REPORTS.items()}
    for row in rows:
        report = row["on_report"].strip().upper()
        for key in ("froi", "sroi"):
            if report in (key.upper(), "BOTH"):
                tables[key].columns.append(
                    Column(
                        column_name(row["name"]),
                        postgres_type(row["format"]),
                        None,
                        row["dn"],
                        row["name"],
                    )
                )
    return _finish(tables)


def _literal(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


def postgres_ddl(schema: str, tables: dict[str, Table]) -> str:
    out = [f'CREATE SCHEMA IF NOT EXISTS "{schema}";']
    comments = []
    for name, table in tables.items():
        lines = ",\n".join(f'  "{c.name}" {c.type}' for c in table.columns)
        out.append(f'CREATE TABLE "{schema}"."{name}" (\n{lines}\n);')
        comments.append(
            f'COMMENT ON TABLE "{schema}"."{name}" IS {_literal(table.comment)};'
        )
        for c in table.columns:
            if c.comment:
                comments.append(
                    f'COMMENT ON COLUMN "{schema}"."{name}"."{c.name}" IS {_literal(c.comment)};'
                )
    return "\n\n".join(out + comments) + "\n"


def load(framework: Path) -> tuple[dict[str, Table], dict[str, Table]]:
    def rows(path: str) -> list[dict[str, str]]:
        with open(framework / path, encoding="utf-8") as fh:
            return list(csv.DictReader(fh))

    return (
        wcio_tables(rows("wcio/source/wcio-elements.csv")),
        iaiabc_tables(rows("iaiabc/source/iaiabc-elements.csv")),
    )


def main(framework: Path, out_dir: Path) -> None:
    wcio, iaiabc = load(framework)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "wcio.sql").write_text(postgres_ddl("wcio", wcio))
    (out_dir / "iaiabc.sql").write_text(postgres_ddl("iaiabc", iaiabc))
    with open(out_dir / "columns.csv", "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["database", "table", "column", "type", "source_id", "source_name"]
        )
        for database, tables in (("wcio", wcio), ("iaiabc", iaiabc)):
            for table_name, table in tables.items():
                for c in table.columns:
                    writer.writerow(
                        [
                            database,
                            table_name,
                            c.name,
                            c.type,
                            c.source_id,
                            c.source_name,
                        ]
                    )
    print(
        {
            db: {t: len(v.columns) for t, v in tabs.items()}
            for db, tabs in (("wcio", wcio), ("iaiabc", iaiabc))
        }
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
