# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hardened, read-only probe executor.

This is the single choke point for every live query the probing layer issues.
It guarantees a probe:
- is a single ``SELECT`` / ``WITH`` statement (no DDL/DML, no multi-statement),
- has a row cap in the connector's SQL dialect,
- counts against a per-question call budget.

Probes run **inline on the calling thread**. The pipeline's connectors are
shared and long-lived, and thread-affine connectors (e.g. SQLite binds each
connection to its creating thread) reuse the calling thread's existing
connection — so inline execution avoids leaking a fresh connection per probe.
Bounding relies on row caps, the call budget, and an optional wall-clock
budget shared by every probe. Connectors that advertise statement-timeout
support receive the remaining wall-clock budget for each statement.

The same executor backs both the Phase-1 deterministic probes and any future
Phase-2 LLM-driven exploration loop, so all live access inherits these guards.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from auto_ontology.connectors.base import SQLDatabase

from auto_ontology.retrieval.text_to_sql.db_probe.config import (
    DB_PROBE_MAX_CALLS,
    DB_PROBE_MAX_ROWS,
)

from auto_ontology.retrieval.text_to_sql.chat_sql import execute_chat_sql
from auto_ontology.utils.sql_limits import with_row_limit

logger = logging.getLogger(__name__)

# Statement keywords that must never appear in a probe (mutations / side effects).
_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|truncate|grant|revoke|"
    r"attach|detach|pragma|vacuum|reindex|merge|call|exec|execute|copy|into)\b",
    re.IGNORECASE,
)


def is_read_only_select(sql: str) -> bool:
    """Return ``True`` only for a single, side-effect-free ``SELECT``/``WITH`` query."""
    if not sql:
        return False
    stripped = sql.strip().rstrip(";").strip()
    if not stripped:
        return False
    # Reject multi-statement payloads (anything with an interior ';').
    if ";" in stripped:
        return False
    lowered = stripped.lower()
    if not (lowered.startswith("select") or lowered.startswith("with")):
        return False
    if _FORBIDDEN.search(stripped):
        return False
    return True


def _terminal_select(tree: exp.Query) -> exp.Query | None:
    """Return the rightmost query in a set-operation chain."""
    current: exp.Expression | None = tree
    while isinstance(current, exp.SetOperation):
        current = current.expression
    return current if isinstance(current, exp.Query) else None


def _has_trailing_order(tree: exp.Query) -> bool:
    """True when a set operation ends with a top-level ORDER BY clause."""
    current: exp.Expression | None = tree
    while isinstance(current, exp.SetOperation):
        if current.args.get("order") is not None:
            return True
        current = current.expression
    return isinstance(current, exp.Query) and current.args.get("order") is not None


def _detach_tsql_options(
    body: exp.Query, terminal: exp.Query | None
) -> list[exp.Expression]:
    """Pop statement-level T-SQL ``OPTION(...)`` hints off a set operation."""
    options: list[exp.Expression] = []
    for node in (body, terminal):
        if node is not None and node.args.get("options"):
            options.extend(node.args.pop("options"))
    return options


def _has_tsql_cap(sql: str, max_rows: int) -> bool:
    """Verify the rendered query bounds the whole result, including set operations."""
    tree = sqlglot.parse_one(sql, read="tsql")
    if not isinstance(tree, exp.Query):
        return False
    cap = tree.args.get("limit")
    if isinstance(tree, exp.SetOperation):
        # SQLGlot puts OFFSET on the set operation and FETCH on its last
        # SELECT. TOP on that SELECT alone would leave earlier arms unbounded.
        terminal = _terminal_select(tree)
        if terminal is None or not isinstance(tree.args.get("offset"), exp.Offset):
            return False
        cap = cap or terminal.args.get("limit")
        if not isinstance(cap, exp.Fetch):
            return False
    if not isinstance(cap, (exp.Limit, exp.Fetch)):
        return False
    count = cap.args.get("count") if isinstance(cap, exp.Fetch) else cap.expression
    options = cap.args.get("limit_options")
    return (
        isinstance(count, exp.Literal)
        and count.is_int
        and 0 <= int(count.this) <= max_rows
        and not (
            options and (options.args.get("percent") or options.args.get("with_ties"))
        )
    )


def _apply_tsql_limit(tree: exp.Expression, max_rows: int) -> str:
    """Apply a native T-SQL row cap (TOP or OFFSET/FETCH) to a parsed query."""
    if not isinstance(tree, exp.Query):
        raise ValueError(f"Unsupported T-SQL probe statement: {type(tree).__name__}")
    limit = int(max_rows)
    if isinstance(tree, exp.Select):
        bounded = tree.limit(limit).sql(dialect="tsql")
    elif _has_trailing_order(tree):
        # T-SQL forbids ORDER BY inside a derived table without TOP/OFFSET,
        # so cap ordered set operations (UNION/INTERSECT/EXCEPT) with OFFSET/FETCH.
        # sqlglot attaches OFFSET to the set-operation root and FETCH/OPTION to
        # the terminal SELECT; detach options and clear both pagination clauses
        # before emitting one OFFSET/FETCH followed by OPTION(...).
        body = tree.copy()
        terminal = _terminal_select(body)
        query_options = _detach_tsql_options(body, terminal)
        offset_node = body.args.get("offset") or (
            terminal.args.get("offset") if terminal is not None else None
        )
        offset_sql = (
            offset_node.expression.sql(dialect="tsql")
            if isinstance(offset_node, exp.Offset)
            and offset_node.expression is not None
            else "0"
        )
        effective_limit = limit
        terminal_cap = terminal.args.get("limit") if terminal is not None else None
        if isinstance(terminal_cap, exp.Fetch):
            count = terminal_cap.args.get("count")
            options = terminal_cap.args.get("limit_options")
            if (
                isinstance(count, exp.Literal)
                and count.is_int
                and int(count.this) >= 0
                and not (
                    options
                    and (options.args.get("percent") or options.args.get("with_ties"))
                )
            ):
                effective_limit = min(int(count.this), limit)
            assert terminal is not None
            terminal.set("limit", None)
        body.set("limit", None)
        body.set("offset", None)
        if terminal is not None:
            terminal.set("offset", None)
        option_sql = (
            f" OPTION({', '.join(opt.sql(dialect='tsql') for opt in query_options)})"
            if query_options
            else ""
        )
        bounded = (
            f"{body.sql(dialect='tsql')} OFFSET {offset_sql} ROWS "
            f"FETCH NEXT {effective_limit} ROWS ONLY{option_sql}"
        )
    else:
        body = tree.copy()
        terminal = _terminal_select(body)
        query_options = _detach_tsql_options(body, terminal)
        with_clause = body.args.pop("with_", None)
        wrapped = exp.select("*").from_(body.subquery("_probe")).limit(limit)
        if with_clause is not None:
            wrapped.set("with_", with_clause)
        if query_options:
            wrapped.set("options", query_options)
        bounded = wrapped.sql(dialect="tsql")
    if not _has_tsql_cap(bounded, max_rows):
        raise ValueError("Rendered T-SQL probe is missing a TOP or FETCH row cap")
    return bounded


def _ensure_limit(sql: str, max_rows: int, dialect: object = None) -> str:
    """Keep a smaller native row cap, or apply the probe budget in its dialect."""
    stripped = sql.strip().rstrip(";").strip()
    name = dialect if isinstance(dialect, str) and dialect else None
    try:
        tree = sqlglot.parse_one(stripped, read=name)
    except SqlglotError:
        if name != "oracle":
            raise
        # Oracle syntax sqlglot cannot parse (MODEL, for one) is capped without
        # a rewrite: ROWNUM works on every release and keeps the inner ORDER BY.
        # The newlines keep a trailing ``--`` comment from swallowing the wrap.
        return f"SELECT * FROM (\n{stripped}\n) WHERE ROWNUM <= {int(max_rows)}"
    cap = tree.args.get("limit")
    if cap is None:
        if name == "tsql":
            return _apply_tsql_limit(tree, max_rows)
        return with_row_limit(stripped, max_rows, name)
    count_key = "count" if isinstance(cap, exp.Fetch) else "expression"
    count = cap.args.get(count_key)
    options = cap.args.get("limit_options")
    if (
        isinstance(count, exp.Literal)
        and count.is_int
        and int(count.this) >= 0
        and not (
            options and (options.args.get("percent") or options.args.get("with_ties"))
        )
    ):
        if name == "tsql":
            # Render native TOP or FETCH even if the input used LIMIT.
            cap.set(count_key, exp.Literal.number(min(int(count.this), max_rows)))
            bounded = tree.sql(dialect=name)
            if not _has_tsql_cap(bounded, max_rows):
                return _apply_tsql_limit(tree, max_rows)
            return bounded
        if int(count.this) <= max_rows:
            return stripped
    if name == "tsql":
        return _apply_tsql_limit(tree, max_rows)
    return tree.limit(max_rows).sql(dialect=name)


@dataclass
class ProbeExecutor:
    """Runs read-only probes against a single connector under strict limits.

    Supports the context-manager protocol for symmetry with future
    resource-holding backends; the current inline implementation holds nothing::

        with ProbeExecutor(connector) as ex:
            ex.run("SELECT ...")

    Parameters
    ----------
    connector:
        The resolved :class:`SQLDatabase` to probe (may be ``None`` — every
        ``run`` then fails gracefully).
    total_timeout_s:
        Optional wall-clock budget shared by all calls. Each statement receives
        only the time remaining in this budget.
    """

    connector: Optional[SQLDatabase]
    max_calls: int = DB_PROBE_MAX_CALLS
    max_rows: int = DB_PROBE_MAX_ROWS
    total_timeout_s: float | None = None
    calls: int = field(default=0, init=False)
    log: list[dict[str, Any]] = field(default_factory=list, init=False)
    _deadline: float | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if self.total_timeout_s is not None:
            self._deadline = time.monotonic() + max(0.0, self.total_timeout_s)

    @property
    def budget_left(self) -> int:
        return max(0, self.max_calls - self.calls)

    def close(self) -> None:
        """No-op — inline execution holds no resources. Present for API symmetry."""

    def __enter__(self) -> "ProbeExecutor":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def run(self, sql: str, purpose: str = "") -> dict[str, Any]:
        """Execute one probe, returning a structured result entry.

        The entry is always appended to ``self.log`` and returned; it never
        raises. Shape: ``{sql, purpose, ok, rows, row_count, truncated, error,
        elapsed_ms}``.
        """
        entry: dict[str, Any] = {
            "sql": sql,
            "purpose": purpose,
            "ok": False,
            "rows": None,
            "row_count": 0,
            "truncated": False,
            "error": None,
            "elapsed_ms": 0,
        }

        if self.connector is None:
            entry["error"] = "no connector available"
            self.log.append(entry)
            return entry

        if self.calls >= self.max_calls:
            entry["error"] = "probe budget exhausted"
            self.log.append(entry)
            return entry

        remaining_s = (
            self._deadline - time.monotonic() if self._deadline is not None else None
        )
        if remaining_s is not None and remaining_s <= 0:
            entry["error"] = "probe time budget exhausted"
            self.log.append(entry)
            return entry

        if not is_read_only_select(sql):
            entry["error"] = "rejected: not a single read-only SELECT"
            logger.warning("Probe rejected (not read-only): %s", sql)
            self.log.append(entry)
            return entry

        self.calls += 1
        dialect = getattr(self.connector, "dialect", None)
        try:
            bounded_sql = _ensure_limit(sql, self.max_rows, dialect)
        except Exception as exc:
            entry["error"] = (
                f"could not apply SQL Server row cap: {exc}"
                if dialect == "tsql"
                else str(exc)
            )
            logger.warning(
                "Probe rejected because its row cap could not be applied: %s", exc
            )
            self.log.append(entry)
            return entry
        entry["sql"] = bounded_sql

        start = time.perf_counter()
        try:
            df = execute_chat_sql(
                self.connector,
                bounded_sql,
                kind="probe SQL",
                timeout_s=remaining_s,
            )
        except Exception as exc:  # noqa: BLE001 — probes must never break the pipeline
            entry["error"] = str(exc)
            entry["elapsed_ms"] = int((time.perf_counter() - start) * 1000)
            logger.info("Probe failed: %s :: %s", bounded_sql, exc)
            self.log.append(entry)
            return entry

        entry["elapsed_ms"] = int((time.perf_counter() - start) * 1000)
        try:
            total = len(df)
            records = df.head(self.max_rows).to_dict(orient="records")
        except Exception as exc:  # noqa: BLE001
            entry["error"] = f"result parse failed: {exc}"
            self.log.append(entry)
            return entry

        entry["ok"] = True
        entry["rows"] = records
        entry["row_count"] = total
        entry["truncated"] = total > self.max_rows
        self.log.append(entry)
        return entry


__all__ = ["ProbeExecutor", "is_read_only_select"]
