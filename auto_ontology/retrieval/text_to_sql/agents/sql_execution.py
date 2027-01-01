# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run SQL through an injected DB connector and package the result."""

import json
import logging
from typing import Any, Optional

import sqlglot
from sqlglot import exp

from auto_ontology.retrieval.text_to_sql.chat_sql import execute_chat_sql
from auto_ontology.connectors.base import SQLDatabase

logger = logging.getLogger(__name__)


class QueryResponse:
    def __init__(
        self,
        result: list[str],
        sliced: bool,
        error: Optional[str] = None,
        statement: Optional[str] = None,
    ):
        self.result = result
        self.sliced = sliced
        self.error = error
        # The SQL as executed, which is not always the SQL as generated -- see
        # ``_sanitize_sql_for_dialect``. Classifying ``error`` means stripping
        # the statement the driver echoed, so it has to be this text.
        self.statement = statement


def _is_word_char(char: str) -> bool:
    return char.isalnum() or char == "_"


def _find_qualifier_dot(sql: str, pos: int) -> Optional[int]:
    """Index of the ``.`` separator at or after ``pos``, skipping whitespace and comments."""
    n = len(sql)
    while pos < n:
        if sql[pos].isspace():
            pos += 1
        elif sql.startswith("/*", pos):
            close = sql.find("*/", pos + 2)
            if close == -1:
                return None
            pos = close + 2
        elif sql.startswith("--", pos):
            newline = sql.find("\n", pos)
            if newline == -1:
                return None
            pos = newline + 1
        else:
            return pos if sql[pos] == "." else None
    return None


def _sanitize_sql_for_dialect(sql: str, dialect: str) -> str:
    """Strip invalid schema qualifiers for dialects that don't use them.

    For sqlite, sqlglot only *locates* a ``public`` schema on table and column
    references; that span is cut out of the original text, which is never
    regenerated. So a string literal such as ``'Public. Library'`` is left
    alone, and so is everything else in the statement: regenerating it would
    also rewrite expressions (sqlite's generator turns ``CAST(x AS DATE)`` into
    ``DATE(x)``, which returns a different value). A statement sqlglot cannot
    parse, or parses only as an opaque command, is returned as written: the
    qualifier left in place makes sqlite report an error, where a text
    substitution could rewrite a literal and silently return other rows.
    """
    if (dialect or "").lower() != "sqlite":
        return sql

    try:
        statements = sqlglot.parse(sql, read="sqlite")
    except sqlglot.errors.SqlglotError:
        return sql
    if any(s is None or isinstance(s, exp.Command) for s in statements):
        return sql
    cuts: set[tuple[int, int, bool]] = set()
    for statement in statements:
        for node in statement.find_all(exp.Table, exp.Column):
            for part in ("catalog", "db"):
                qualifier = node.args.get(part)
                if not isinstance(qualifier, exp.Identifier):
                    continue
                if qualifier.name.lower() != "public":
                    continue
                start, end = qualifier.meta.get("start"), qualifier.meta.get("end")
                if start is None or end is None:
                    return sql
                # Cut the qualifier and its dot as separate spans so a comment
                # between them survives, and any whitespace after the dot:
                # ``public . t`` becomes ``t``.
                dot = _find_qualifier_dot(sql, end + 1)
                if dot is None:
                    return sql
                stop = dot + 1
                while stop < len(sql) and sql[stop].isspace():
                    stop += 1
                qualifier_stop = end + 1
                while sql[qualifier_stop].isspace():
                    qualifier_stop += 1
                cuts.add((start, qualifier_stop, True))
                cuts.add((dot, stop, False))
    for start, stop, qualifier_span in sorted(cuts, reverse=True):
        # Cutting a quoted qualifier can join the previous keyword to the next
        # token (``FROM"public".t``); keep a space between them.
        glue = ""
        if qualifier_span and 0 < start and stop < len(sql):
            if _is_word_char(sql[start - 1]) and _is_word_char(sql[stop]):
                glue = " "
        sql = sql[:start] + glue + sql[stop:]
    return sql


def _deduplicate_result_columns(df: Any) -> Any:
    """Return ``df`` with deterministic, unique result-column labels.

    Existing unique labels are reserved so resolving one duplicate cannot steal
    a label belonging to another result column. For example, ``ID, ID, ID__2``
    becomes ``ID, ID__3, ID__2``.
    """
    columns = list(df.columns)
    reserved = set(columns)
    used: set[Any] = set()
    occurrences: dict[Any, int] = {}
    normalized: list[Any] = []

    for column in columns:
        occurrences[column] = occurrences.get(column, 0) + 1
        if column not in used:
            normalized.append(column)
            used.add(column)
            continue

        suffix = occurrences[column]
        candidate = f"{column}__{suffix}"
        while candidate in reserved or candidate in used:
            suffix += 1
            candidate = f"{column}__{suffix}"
        normalized.append(candidate)
        used.add(candidate)

    if normalized != columns:
        df = df.copy()
        df.columns = normalized
    return df


def _run_sql(
    sql: str,
    connector: SQLDatabase | None,
) -> QueryResponse:
    """Execute SQL against the supplied ``connector``.

    Caller is responsible for picking the right connector for ``sql``
    (e.g. by matching ``relevant_tables[*].database_name`` against
    ``connector.database_name``).
    """
    if connector is None:
        return QueryResponse(
            result=None, sliced=False, error="No connector available to execute SQL."
        )
    dialect = getattr(connector, "dialect", "")
    executed_sql = _sanitize_sql_for_dialect(sql, dialect)
    try:
        df = execute_chat_sql(connector, executed_sql)
        return response_for_frame(sql, connector, df)
    except Exception as e:
        logger.exception("SQL execution failed (injected connector)")
        return QueryResponse(
            result=None, sliced=False, error=str(e), statement=executed_sql
        )


#: Largest integer a browser JSON number (an IEEE 754 double) holds exactly.
_MAX_SAFE_INTEGER = 2**53 - 1


def _browser_exact(value: Any) -> Any:
    """*value* with integers a browser number cannot hold exactly as text.

    JSON numbers parse as doubles in the browser, so an identifier such as
    9007199254740993 would round to 9007199254740992 in the result table and
    its CSV export. Sending those integers as strings keeps every digit;
    the table renders text as-is and the exporter only converts a cell back
    to a number when that round-trips exactly. Safe integers stay numbers.
    """
    if type(value) is int and abs(value) > _MAX_SAFE_INTEGER:
        return str(value)
    if isinstance(value, list):
        return [_browser_exact(item) for item in value]
    if isinstance(value, dict):
        return {key: _browser_exact(item) for key, item in value.items()}
    return value


def _records_json(df: Any) -> str:
    """*df* as a JSON array of row objects, with floats written briefly.

    ``to_json`` writes a fixed number of decimals: its default of 10 turns a
    rate like 3.2e-11 into 0.0, and its maximum of 15 pads 123456.7 out to
    123456.700000000012. So write 15, read the text back, and let
    ``json.dumps`` print each of those values the short way. Integers too
    large for a browser number travel as text, digits intact.
    """
    text = df.to_json(
        orient="records", date_format="iso", default_handler=str, double_precision=15
    )
    try:
        return json.dumps(
            _browser_exact(json.loads(text)),
            separators=(",", ":"),
            allow_nan=False,
        )
    except ValueError:
        # A value pandas rounded past the largest double reads back as inf,
        # which has no JSON spelling; keep pandas' own text then.
        return text


def response_for_frame(
    sql: str,
    connector: SQLDatabase,
    df: Any,
) -> QueryResponse:
    """The :class:`QueryResponse` for *sql*, given the frame running it on *connector* returned."""
    dialect = getattr(connector, "dialect", "")
    executed_sql = _sanitize_sql_for_dialect(sql, dialect)
    df = _deduplicate_result_columns(df)
    payload = _records_json(df) if len(df) else "[]"
    return QueryResponse(
        result=[payload],
        sliced=False,
        error=None,
        statement=executed_sql,
    )
