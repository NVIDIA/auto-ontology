# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hardened, read-only probe executor.

This is the single choke point for every live query the probing layer issues.
It guarantees a probe:
- is a single ``SELECT`` / ``WITH`` statement (no DDL/DML, no multi-statement),
- is ``LIMIT``-bounded (auto-appended when missing),
- counts against a per-question call budget.

Probes run **inline on the calling thread**. The pipeline's connectors are
shared and long-lived, and thread-affine connectors (e.g. SQLite binds each
connection to its creating thread) reuse the calling thread's existing
connection — so inline execution avoids leaking a fresh connection per probe.
Bounding relies on ``LIMIT``, the call budget, and an optional wall-clock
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

from sqlglot.dialects.dialect import Dialect
from sqlglot.tokens import TokenType

from auto_ontology.connectors.base import SQLDatabase

from auto_ontology.retrieval.text_to_sql.db_probe.config import (
    DB_PROBE_MAX_CALLS,
    DB_PROBE_MAX_ROWS,
)

from auto_ontology.retrieval.text_to_sql.chat_sql import execute_chat_sql

logger = logging.getLogger(__name__)

# Statement keywords that must never appear in a probe (mutations / side effects).
_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|truncate|grant|revoke|"
    r"attach|detach|pragma|vacuum|reindex|merge|call|exec|execute|copy|into)\b",
    re.IGNORECASE,
)
_LIMIT_RE = re.compile(r"\blimit\b", re.IGNORECASE)

_STRING_TOKENS = frozenset(
    getattr(TokenType, name)
    for name in (
        "STRING",
        "NATIONAL_STRING",
        "RAW_STRING",
        "HEREDOC_STRING",
        "BIT_STRING",
        "HEX_STRING",
        "BYTE_STRING",
        "UNICODE_STRING",
    )
    if hasattr(TokenType, name)
)


def _statement_text(
    sql: str, dialect: Optional[str] = None, *, keep_comments: bool = True
) -> str:
    """*sql* as the checks below should see it, with string literals emptied.

    The keyword, ``;`` and ``LIMIT`` checks are about the statement, not the
    values it compares against. Probes are built from the submitted query's own
    filter values, so ``status = 'Update pending'`` must not read as an UPDATE,
    nor ``note = 'a;b'`` as two statements. Tokenizing (rather than masking
    quotes by hand) keeps a quote inside a comment from hiding real code.

    Comments are kept by default, so the read-only check still sees them:
    MySQL runs the contents of a ``/*! ... */`` comment. Only the LIMIT check
    drops them, since a ``limit`` in a comment is not a LIMIT clause. When *sql*
    does not tokenize, it is checked as written.

    So is any *sql* with a backslash: whether it escapes a quote depends on the
    server (MySQL's ``NO_BACKSLASH_ESCAPES``, Postgres's
    ``standard_conforming_strings``), so the tokenizer and the server could end
    a literal in different places. Without one, they agree.
    """
    if "\\" in sql:
        return sql
    try:
        tokens = Dialect.get_or_raise(dialect).tokenize(sql)
    except Exception as error:  # noqa: BLE001 - any tokenizer failure
        # Only the error type is logged: the SQL and the tokenizer's message,
        # which quotes it, can hold filter values.
        logger.debug(
            "Probe SQL did not tokenize (%s); checking it as written",
            type(error).__name__,
        )
        return sql
    parts: list[str] = []
    for token in tokens:
        parts.append("''" if token.token_type in _STRING_TOKENS else token.text)
        if keep_comments:
            parts.extend(token.comments)
    return " ".join(parts)


def is_read_only_select(sql: str, dialect: Optional[str] = None) -> bool:
    """Return ``True`` only for a single, side-effect-free ``SELECT``/``WITH`` query.

    *dialect* is the sqlglot dialect the statement is written in; it decides
    what counts as a string literal (backslash escapes, dollar quoting).
    """
    if not sql:
        return False
    stripped = _statement_text(sql, dialect).strip().rstrip(";").strip()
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


def _ensure_limit(sql: str, max_rows: int, dialect: Optional[str] = None) -> str:
    """Append ``LIMIT max_rows`` when the query has no explicit LIMIT.

    A ``limit`` inside a literal or a comment is not a LIMIT clause. The clause
    goes on a new line, so a trailing ``--`` comment cannot swallow it.
    """
    stripped = sql.strip().rstrip(";").strip()
    if _LIMIT_RE.search(_statement_text(stripped, dialect, keep_comments=False)):
        return stripped
    return f"{stripped}\nLIMIT {max_rows}"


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
            logger.warning("Probe rejected (not read-only): %s", sql)
            self.log.append(entry)
            return entry

        bounded_sql = _ensure_limit(sql, self.max_rows, dialect)
        entry["sql"] = bounded_sql
        self.calls += 1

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
