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

import functools
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import sqlglot
from sqlglot import exp
from sqlglot.dialects.dialect import Dialect
from sqlglot.errors import SqlglotError

from auto_ontology.utils.sql_limits import with_row_limit

from auto_ontology.connectors.base import SQLDatabase

from auto_ontology.retrieval.text_to_sql.db_probe.config import (
    DB_PROBE_MAX_CALLS,
    DB_PROBE_MAX_ROWS,
)

from auto_ontology.retrieval.text_to_sql.chat_sql import execute_chat_sql

logger = logging.getLogger(__name__)

# Nodes that make a statement more than a read, wherever they sit in the tree:
# the Fabric connector's list, plus ``Lock`` for ``SELECT ... FOR UPDATE``.
# ``Into`` is ``SELECT ... INTO new_table``, which parses as a SELECT.
_WRITE_NODES: tuple[type[exp.Expression], ...] = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Merge,
    exp.Create,
    exp.Drop,
    exp.Alter,
    exp.TruncateTable,
    exp.Command,
    exp.Into,
    exp.Execute,
    exp.Lock,
)


@functools.lru_cache(maxsize=None)
def _tokenizers(dialect: Optional[str]) -> tuple[Dialect, tuple[type, type]]:
    """*dialect*'s tokenizer, once without and once with ``\\`` as an escape.

    The escape characters are a class attribute the tokenizer reads when the
    class is built, so each reading needs a class of its own.
    """
    resolved = Dialect.get_or_raise(dialect)
    base = resolved.tokenizer_class
    plain = [e for e in base.STRING_ESCAPES if e != "\\"]
    without, with_ = (
        type("_Tokenizer", (base,), {"STRING_ESCAPES": escapes})
        for escapes in (plain, [*plain, "\\"])
    )
    return resolved, (without, with_)


def is_read_only_select(sql: str, dialect: object = None) -> bool:
    """Return ``True`` only for a single, side-effect-free ``SELECT``/``WITH`` query.

    The statement is parsed in *dialect*: it must be one query with no write
    node anywhere in its tree. That leaves literals and quoted names out of the
    check, so ``status = 'Update pending'`` or a column named ``"Delete Flag"``
    is not read as a write, and ``REPLACE(...)`` is a function call.

    The parse is only as good as sqlglot's agreement with the engine on where a
    literal or comment ends, so the probe is refused when that could differ:

    - the two readings of ``\\`` (MySQL's ``NO_BACKSLASH_ESCAPES``, Postgres's
      ``standard_conforming_strings``) end a literal in different places;
    - a comment is MySQL's executable ``/*! ... */``, which the parser drops;
    - a comment contains ``/*`` or ``*/``: engines disagree on nesting.

    SQL that does not tokenize or parse, and a *dialect* sqlglot does not know,
    are refused too. A non-string *dialect* (a test double's attribute) reads
    as no dialect. This check is the only guard for a connector without a
    read-only account or flag.
    """
    name = dialect if isinstance(dialect, str) and dialect else None
    try:
        resolved, classes = _tokenizers(name)
        readings = [tokenizer(dialect=resolved).tokenize(sql) for tokenizer in classes]
        # Probe diagnostics must not carry source SQL text. Keep parsing and
        # all statement checks unchanged, but omit SQL from parser context.
        trees = [
            tree
            for tree in sqlglot.parse(sql, read=name, error_message_context=0)
            if tree is not None
        ]
    except (SqlglotError, ValueError):
        return False
    without, with_ = (
        [(token.token_type, token.start, token.end) for token in reading]
        for reading in readings
    )
    if without != with_:
        return False
    for token in readings[0]:
        for comment in token.comments:
            if comment.lstrip().startswith("!") or "/*" in comment or "*/" in comment:
                return False
    if len(trees) != 1 or not isinstance(trees[0], exp.Query):
        return False
    return trees[0].find(*_WRITE_NODES) is None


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
        return with_row_limit(stripped, max_rows, name)
    count = cap.args.get("expression") or cap.args.get("count")
    options = cap.args.get("limit_options")
    if (
        isinstance(count, exp.Literal)
        and count.is_int
        and 0 <= int(count.this) <= max_rows
        and not (
            options and (options.args.get("percent") or options.args.get("with_ties"))
        )
    ):
        return stripped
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

        dialect = getattr(self.connector, "dialect", None)
        if not is_read_only_select(sql, dialect):
            entry["error"] = "rejected: not a single read-only SELECT"
            # Not the SQL itself: probes carry the user's filter values.
            logger.warning("Probe rejected (not read-only, %d characters)", len(sql))
            self.log.append(entry)
            return entry

        bounded_sql = sql
        self.calls += 1

        start = time.perf_counter()
        try:
            bounded_sql = _ensure_limit(sql, self.max_rows, dialect)
            entry["sql"] = bounded_sql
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
