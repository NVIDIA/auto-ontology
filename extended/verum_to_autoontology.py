# ABOUTME: Converts the Verum incubator ontology (Iceberg DDL + Ossie model projections) into Auto-Ontology inputs.
# ABOUTME: Emits a Postgres schema of empty tables with comments/keys and a flat Ossie 0.2 YAML bound to it.
# SPDX-License-Identifier: Apache-2.0
"""Usage: python verum_to_autoontology.py <incubator/projections dir> <out dir> [database]

The Iceberg projection supplies the physical shape (tables, column types, descriptions);
the Ossie projection supplies the semantic layer (terms, synonyms, relationships).
Column names are folded to lowercase so generated SQL never needs quoted identifiers.
"""

from __future__ import annotations

import copy
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

OSSIE_VERSION = "0.2.0.dev0"

_CREATE = re.compile(
    r"^CREATE TABLE IF NOT EXISTS ([a-z_][a-z0-9_]*)\.([a-z_][a-z0-9_]*) \($"
)
_COLUMN = re.compile(
    r"^\s{2}([A-Za-z_][A-Za-z0-9_]*)\s+"
    r"(DECIMAL\(\d+,\s*\d+\)|ARRAY<[A-Z]+>|[A-Z]+)"  # matched case-insensitively, stored upper-case
    r"(\s+NOT NULL)?"
    r"(?:\s+COMMENT\s+'((?:[^']|'')*)')?,?\s*$",
    re.IGNORECASE,
)
_TABLE_COMMENT = re.compile(r"^COMMENT\s+'((?:[^']|'')*)'\s*$")

_SCALAR_TYPES = {
    "STRING": "text",
    "DATE": "date",
    "TIMESTAMP": "timestamptz",
    "TIMESTAMPTZ": "timestamptz",
    "BOOLEAN": "boolean",
    "INT": "integer",
    "INTEGER": "integer",
    "LONG": "bigint",
}


@dataclass
class Column:
    name: str
    type: str
    not_null: bool
    comment: str | None


@dataclass
class Table:
    columns: list[Column] = field(default_factory=list)
    comment: str | None = None


def _unquote(text: str | None) -> str | None:
    return None if text is None else text.replace("''", "'")


def parse_iceberg_ddl(text: str) -> dict[tuple[str, str], Table]:
    """Tables keyed by (schema, table), in file order."""
    tables: dict[tuple[str, str], Table] = {}
    current: Table | None = None
    in_columns = False
    for line in text.splitlines():
        if match := _CREATE.match(line):
            current = tables[(match.group(1), match.group(2))] = Table()
            in_columns = True
            continue
        if current is None:
            continue
        if in_columns:
            if line.startswith(")"):
                in_columns = False
            elif line.strip() and not line.strip().startswith("--"):
                column = _COLUMN.match(line)
                if not column:
                    raise ValueError(f"Unparsed column line: {line!r}")
                current.columns.append(
                    Column(
                        column.group(1),
                        column.group(2).upper(),
                        bool(column.group(3)),
                        _unquote(column.group(4)),
                    )
                )
        elif match := _TABLE_COMMENT.match(line):
            current.comment = _unquote(match.group(1))
    return tables


def postgres_type(iceberg: str) -> str:
    if decimal := re.fullmatch(r"DECIMAL\((\d+),\s*(\d+)\)", iceberg):
        return f"numeric({decimal.group(1)},{decimal.group(2)})"
    if array := re.fullmatch(r"ARRAY<([A-Z]+)>", iceberg):
        return f"{postgres_type(array.group(1))}[]"
    if iceberg in _SCALAR_TYPES:
        return _SCALAR_TYPES[iceberg]
    raise ValueError(f"No Postgres type for Iceberg type {iceberg}")


def _column_of(expression: str) -> str:
    return expression.strip().strip("{}").lower()


def flat_ossie(wrapped: dict[str, Any], *, database: str) -> dict[str, Any]:
    """The 0.1.1 ``semantic_model`` wrapper as a flat 0.2 document bound to *database*."""
    models = wrapped.get("semantic_model") or []
    if len(models) != 1:
        raise ValueError(f"Expected exactly one semantic model, found {len(models)}")
    flat = {"version": OSSIE_VERSION, **copy.deepcopy(models[0])}
    for dataset in flat["datasets"]:
        dataset["source"] = f"{database}.{dataset['source']}"
        dataset["primary_key"] = [
            key.lower() for key in dataset.get("primary_key") or []
        ]
        for item in dataset.get("fields") or []:
            for dialect in item["expression"]["dialects"]:
                dialect["expression"] = _column_of(dialect["expression"])
    for relationship in flat.get("relationships") or []:
        relationship["from_columns"] = [c.lower() for c in relationship["from_columns"]]
        relationship["to_columns"] = [c.lower() for c in relationship["to_columns"]]
    return flat


def _ident(*parts: str) -> str:
    return ".".join(f'"{part}"' for part in parts)


def _literal(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


def postgres_ddl(tables: dict[tuple[str, str], Table], flat: dict[str, Any]) -> str:
    """Schemas, empty tables, primary keys, comments, and the foreign keys Postgres can enforce."""
    datasets = {}
    for dataset in flat["datasets"]:
        _, schema, table = dataset["source"].split(".")
        datasets[dataset["name"]] = ((schema, table), dataset.get("primary_key") or [])
    primary_keys = dict(datasets.values())

    out = [
        f"CREATE SCHEMA IF NOT EXISTS {_ident(schema)};"
        for schema in sorted({s for s, _ in tables})
    ]
    comments: list[str] = []
    for (schema, table), spec in tables.items():
        names = [column.name.lower() for column in spec.columns]
        if len(set(names)) != len(names):
            raise ValueError(
                f"{schema}.{table} has columns that collide when lowercased"
            )
        lines = [
            f"  {_ident(name)} {postgres_type(column.type)}{' NOT NULL' if column.not_null else ''}"
            for name, column in zip(names, spec.columns)
        ]
        key = primary_keys.get((schema, table)) or []
        if key and set(key) <= set(names):
            lines.append(f"  PRIMARY KEY ({', '.join(_ident(k) for k in key)})")
        out.append(
            f"CREATE TABLE {_ident(schema, table)} (\n" + ",\n".join(lines) + "\n);"
        )
        if spec.comment:
            comments.append(
                f"COMMENT ON TABLE {_ident(schema, table)} IS {_literal(spec.comment)};"
            )
        for name, column in zip(names, spec.columns):
            if column.comment:
                comments.append(
                    f"COMMENT ON COLUMN {_ident(schema, table, name)} IS {_literal(column.comment)};"
                )

    foreign_keys: list[str] = []
    for relationship in flat.get("relationships") or []:
        (source, _), (target, target_key) = (
            datasets[relationship["from"]],
            datasets[relationship["to"]],
        )
        source_columns = {c.name.lower() for c in tables[source].columns}
        if (
            target_key
            and sorted(relationship["to_columns"]) == sorted(target_key)
            and set(relationship["from_columns"]) <= source_columns
        ):
            statement = (
                f"ALTER TABLE {_ident(*source)} ADD FOREIGN KEY "
                f"({', '.join(_ident(c) for c in relationship['from_columns'])}) "
                f"REFERENCES {_ident(*target)} ({', '.join(_ident(c) for c in relationship['to_columns'])});"
            )
            if statement not in foreign_keys:
                foreign_keys.append(statement)
    return "\n\n".join(out + comments + foreign_keys) + "\n"


def main(projections: Path, out_dir: Path, database: str = "verum_ontology") -> None:
    tables: dict[tuple[str, str], Table] = {}
    for name in ("primary_insurance.sql", "reinsurance.sql"):
        tables.update(parse_iceberg_ddl((projections / "iceberg" / name).read_text()))
    flat = flat_ossie(
        yaml.safe_load(
            (projections / "ossie" / "verum-semantic-model.json").read_text()
        ),
        database=database,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{database}.sql").write_text(postgres_ddl(tables, flat))
    (out_dir / "verum-ossie.yaml").write_text(
        yaml.safe_dump(flat, sort_keys=False, allow_unicode=True)
    )
    print(
        f"{len(tables)} tables, {len(flat['datasets'])} datasets, {len(flat.get('relationships') or [])} relationships -> {out_dir}"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:4])
