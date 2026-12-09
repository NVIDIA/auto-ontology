# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A JSON column's described keys, rendered as the expressions that read them.

A JSON column documented key by key is stored as one description: a summary
line, then one ``path: meaning`` line per key, where a dotted path names a key
nested in an object and the meaning may open with the key's type::

    JSONB column. Archaeological feature analysis results ...
    Mat_Kind: TEXT. Material type ... Stored values in sample rows: 'Organic'.
    Analysis_Status.Hue_Study: TEXT. Color analysis results ...

Collapsed into one clipped line, as any other description is, only the summary
survives, and the model writes ``->>`` paths from guesses. Here each key gets a
line of its own with the exact expression, cast when the key holds a number,
date or boolean, since ``->>`` always returns text. A description with no key
lines is not this shape and is left to the caller.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

from auto_ontology.utils.sql_identifiers import quoted_identifier

#: Expressions are written in PostgreSQL syntax, which only ``jsonb`` implies:
#: a ``json`` column can be MySQL's, whose paths are written differently.
_EXPRESSION_TYPES = frozenset({"jsonb"})
_JSON_TYPES = frozenset({"json", "jsonb"})

_KEY_LINE = re.compile(
    r"^\s*(?P<path>[A-Za-z_][\w$]*(?:\.[A-Za-z_][\w$]*)*):\s*(?P<rest>.+)$"
)
_TYPE_PREFIX = re.compile(r"^(?P<type>[A-Z][A-Z ]*[A-Z](?:\(\d+(?:,\s*\d+)?\))?)\.\s*")
_STORED_VALUES = re.compile(
    r"\s*Stored values in sample rows:\s*(?P<values>.*?)\.?\s*$"
)

_CASTS = {
    "SMALLINT": "integer",
    "INT": "integer",
    "INTEGER": "integer",
    "BIGINT": "bigint",
    "REAL": "real",
    "FLOAT": "double precision",
    "DOUBLE": "double precision",
    "DOUBLE PRECISION": "double precision",
    "NUMERIC": "numeric",
    "DECIMAL": "numeric",
    "BOOLEAN": "boolean",
    "BOOL": "boolean",
    "DATE": "date",
    "TIMESTAMP": "timestamp",
    "TIMESTAMPTZ": "timestamptz",
}

_PLAIN_IDENTIFIER = re.compile(r"^[a-z_][a-z0-9_]*$")
#: PostgreSQL's reserved key words, including those reserved except as a function
#: or type name: neither kind can stand bare as a column reference.
_RESERVED = frozenset(
    """
    all analyse analyze and any array as asc asymmetric authorization binary both
    case cast check collate collation column concurrently constraint create cross
    current_catalog current_date current_role current_schema current_time
    current_timestamp current_user default deferrable desc distinct do else end
    except false fetch for foreign freeze from full grant group having ilike in
    initially inner intersect into is isnull join lateral leading left like limit
    localtime localtimestamp natural not notnull null offset on only or order
    outer overlaps placing primary references returning right select
    session_user similar some symmetric system_user table tablesample then to
    trailing true union unique user using variadic verbose when where window with
    """.split()
)


@dataclass(frozen=True)
class JsonKey:
    """One described key of a JSON column."""

    path: tuple[str, ...]
    type: str | None
    meaning: str
    values: str


@dataclass(frozen=True)
class JsonDescription:
    """A JSON column's description split into its summary and its keys."""

    summary: str
    keys: tuple[JsonKey, ...]


def is_json_type(data_type: object) -> bool:
    return str(data_type or "").strip().lower() in _JSON_TYPES


def parse(description: object, data_type: object) -> JsonDescription | None:
    """*description* split into summary and keys; ``None`` when it has no keys."""
    if not is_json_type(data_type):
        return None
    lines = [line for line in str(description or "").splitlines() if line.strip()]
    if len(lines) < 2:
        return None
    keys: list[JsonKey] = []
    for line in lines[1:]:
        match = _KEY_LINE.match(line)
        if match is None:
            continue
        rest = match.group("rest").strip()
        key_type = None
        if typed := _TYPE_PREFIX.match(rest):
            key_type = typed.group("type")
            rest = rest[typed.end() :]
        values = ""
        if stored := _STORED_VALUES.search(rest):
            values = stored.group("values").strip()
            rest = rest[: stored.start()]
        keys.append(
            JsonKey(
                path=tuple(match.group("path").split(".")),
                type=key_type,
                meaning=rest.strip().rstrip(".").strip(),
                values=values,
            )
        )
    if not keys:
        return None
    return JsonDescription(summary=lines[0].strip(), keys=tuple(keys))


def _column_reference(column: str) -> str:
    if _PLAIN_IDENTIFIER.match(column) and column not in _RESERVED:
        return column
    return quoted_identifier(column, "postgres")


def _literal(key: str) -> str:
    return "'" + key.replace("'", "''") + "'"


def access_expression(column: str, path: tuple[str, ...], key_type: str | None) -> str:
    """The PostgreSQL expression that reads *path* out of *column*, cast by type."""
    steps = "".join(f"->{_literal(p)}" for p in path[:-1])
    expression = f"{_column_reference(column)}{steps}->>{_literal(path[-1])}"
    cast = _CASTS.get((key_type or "").split("(")[0].strip())
    return f"({expression})::{cast}" if cast else expression


def key_label(column: str, data_type: object, key: JsonKey) -> str:
    """How *key* is named: its expression on ``jsonb``, its dotted path otherwise."""
    if str(data_type or "").strip().lower() in _EXPRESSION_TYPES:
        return access_expression(column, key.path, key.type)
    return f"{column}.{'.'.join(key.path)}"


def key_lines(
    column: str,
    data_type: object,
    parsed: JsonDescription,
    clip: Callable[[str], str],
    indent: str = "    ",
) -> list[str]:
    """One line per key of *parsed*: its expression, type, meaning and values.

    *clip* shortens one meaning, so the limit a description gets applies to
    each key rather than to all of them together.
    """
    lines = []
    for key in parsed.keys:
        line = f"{indent}{key_label(column, data_type, key)}"
        if key.type:
            line += f" {key.type}"
        details = [clip(key.meaning)] if key.meaning else []
        if key.values:
            details.append(f"e.g. {key.values}")
        if details:
            line += " — " + "; ".join(details)
        lines.append(line)
    return lines


def key_names(column: str, data_type: object, parsed: JsonDescription) -> str:
    """*parsed*'s keys on one line, for a block shortened to fit."""
    return ", ".join(key_label(column, data_type, key) for key in parsed.keys)
