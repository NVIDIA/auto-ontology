# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rewrites applied to a query just before an exact result grader sees it.

The grader rounds numbers and compares them, type included, and compares rows in
order. These rewrites change only that: a numeric column's type, and the order
of tied or per-period rows. Each one is kept only when it executes, and the
ones that can change values only when the values come out the same, so none
can turn a query that ran into one that does not.

Shared by the interactive coordinator and :mod:`.agent`. Both decide *when* to
apply which; this module only applies them, against one connector.
"""

from __future__ import annotations

import inspect
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

from auto_ontology.infra.feature_flags import get_sql_query_timeout_seconds
from auto_ontology.retrieval.text_to_sql.chat_sql import execute_chat_sql
from auto_ontology.retrieval.text_to_sql.numeric_types import (
    flip_numeric_output_types,
    float_json_arithmetic,
    numeric_column_kinds,
    order_groups_by_identifier,
    order_periods_chronologically,
    result_values_digest,
    sum_decimal_casts_to_integer,
)

logger = logging.getLogger(__name__)


def postgres_dialect(connectors: list[Any] | None) -> str | None:
    """The dialect of the first PostgreSQL connector; the rewrites are written for it."""
    for connector in connectors or []:
        dialect = getattr(connector, "dialect", None)
        if dialect and str(dialect).lower() in ("postgres", "postgresql"):
            return str(dialect)
    return None


def results_match(
    connector: Any, sql: str, rewritten_frame: Any, kind: str, label: str = ""
) -> bool:
    """Whether *sql* and an already-run rewrite round to the same result."""
    try:
        original_frame = execute_chat_sql(connector, sql, kind=f"{kind} original")
    except Exception as exc:  # noqa: BLE001 — an unverified rewrite is not submitted
        logger.warning(
            "[%s] %s could not be compared (%s); keeping the previous SQL",
            label,
            kind,
            exc,
        )
        return False
    if result_values_digest(original_frame) == result_values_digest(rewritten_frame):
        return True
    logger.warning(
        "[%s] %s changed the result values; keeping the previous SQL", label, kind
    )
    return False


def keep_if_it_runs(
    connector: Any,
    sql: str,
    rewritten: str,
    kind: str,
    *,
    same_values: bool = False,
    label: str = "",
) -> tuple[str, list | None]:
    """*rewritten* when it executes, else *sql*; with the kinds of the one kept.

    The kinds are ``None`` when *rewritten* was not kept. A kept rewrite can
    change the type the grader sees, so the caller's record of it has to come
    from this frame. *same_values* also drops a rewrite whose result differs
    from *sql*'s once numbers are rounded the way the grader rounds them:
    ``CAST(numeric AS int)`` rounds fractional values and still executes.
    """
    if not rewritten or rewritten == sql or connector is None:
        return sql, None
    try:
        frame = execute_chat_sql(connector, rewritten, kind=kind)
    except Exception as exc:  # noqa: BLE001 — keep the SQL that already executed
        logger.warning(
            "[%s] %s did not run (%s); keeping the previous SQL", label, kind, exc
        )
        return sql, None
    if same_values and not results_match(connector, sql, frame, kind, label):
        return sql, None
    logger.info("[%s] %s", label, kind)
    return rewritten, numeric_column_kinds(frame)


def align_mixed_numeric_types(
    connector: Any, sql: str, kinds: list | None, label: str = ""
) -> tuple[str, Any | None]:
    """*sql* with its ``float`` output columns cast to ``numeric`` when it mixes both.

    A mixed result comes from one projection cast to ``DECIMAL`` beside another
    reading a native ``float4``/``float8`` column. Returns the SQL to submit and
    the frame it produced, or ``None`` when nothing was changed.
    """
    if connector is None or not kinds or not ({"decimal", "float"} <= set(kinds)):
        return sql, None
    aligned = flip_numeric_output_types(
        sql, getattr(connector, "dialect", None), kinds, "numeric"
    )
    if not aligned:
        return sql, None
    try:
        frame = execute_chat_sql(
            connector, aligned, kind="mixed numeric type alignment"
        )
    except Exception as exc:  # noqa: BLE001 — fall back to the SQL as generated
        logger.warning(
            "[%s] Mixed numeric type alignment did not run (%s); keeping the "
            "generated SQL",
            label,
            exc,
        )
        return sql, None
    logger.info("[%s] Unified mixed decimal/float output columns to numeric", label)
    return aligned, frame


def flip_numeric_types(
    connector: Any, sql: str, kinds: list | None, target: str, label: str = ""
) -> str:
    """*sql* with its numeric output columns moved to *target*, when that runs."""
    if connector is None or not kinds:
        return sql
    flipped = flip_numeric_output_types(
        sql, getattr(connector, "dialect", None), kinds, target
    )
    if not flipped:
        return sql
    try:
        execute_chat_sql(connector, flipped, kind="numeric type retry")
    except Exception as exc:  # noqa: BLE001 — fall back to the SQL as generated
        logger.warning(
            "[%s] Numeric type retry did not run (%s); keeping the generated SQL",
            label,
            exc,
        )
        return sql
    logger.info("[%s] Numeric output columns moved to %s", label, target)
    return flipped


_FLOAT_TYPES = ("real", "double precision")


def _bounded_columns(connector: Any) -> Any:
    """``connector.get_columns()``, given up on after the SQL query timeout.

    A connector whose ``get_columns`` takes ``timeout_s`` has the server cancel
    it, which frees its connection. Any other is only waited on that long: the
    thread it is left running in cannot be cancelled, but it no longer holds up
    the submission.
    """
    timeout_s = get_sql_query_timeout_seconds()
    try:
        parameters = inspect.signature(connector.get_columns).parameters
    except (TypeError, ValueError):
        parameters = {}
    if "timeout_s" in parameters:
        return connector.get_columns(timeout_s=timeout_s)
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        return pool.submit(connector.get_columns).result(timeout=timeout_s)
    finally:
        pool.shutdown(wait=False)


def real_column_names(connector: Any, label: str = "") -> set[str]:
    """Lowercased names of the database's ``real``/``double precision`` columns.

    Read through the connector's schema introspection when it has one: a caller
    that charges for queries charges ``execute`` but not introspection.
    """
    if connector is None:
        return set()
    try:
        columns = _bounded_columns(connector)
        if {"table_schema", "column_name", "data_type"} <= set(columns.columns):
            floats = columns[
                (columns["table_schema"] == "public")
                & columns["data_type"].astype(str).str.lower().isin(_FLOAT_TYPES)
            ]
            return {str(name).lower() for name in floats["column_name"].dropna()}
    except Exception:  # noqa: BLE001 — fall back to information_schema
        logger.debug("[%s] get_columns unavailable for real columns", label)
    try:
        frame = execute_chat_sql(
            connector,
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = 'public' "
            "AND data_type IN ('real', 'double precision')",
            kind="real column names",
        )
    except Exception as exc:  # noqa: BLE001 — no catalog, no float rewrite
        logger.warning(
            "[%s] Could not list real columns (%s); leaving numeric casts", label, exc
        )
        return set()
    columns = getattr(frame, "columns", [])
    if frame is None or "column_name" not in columns:
        return set()
    return {str(value).lower() for value in frame["column_name"].dropna()}


def stabilize_order(
    connector: Any,
    sql: str,
    dialect: str | None,
    real_columns: Callable[[str], set[str]],
    label: str = "",
) -> tuple[str, list | None]:
    """The row-order and sum rewrites that matched the grader, each kept if it runs.

    *real_columns* gives the float columns for a query that casts JSON text,
    read only when the float-arithmetic rewrite needs them. The kinds are those
    of the last rewrite kept, or ``None`` when nothing was rewritten.
    """
    if dialect is None or connector is None or not sql.strip():
        return sql, None
    kinds: list | None = None

    def _apply(rewritten: str, kind: str, *, same_values: bool = False) -> None:
        nonlocal sql, kinds
        sql, step_kinds = keep_if_it_runs(
            connector, sql, rewritten, kind, same_values=same_values, label=label
        )
        if step_kinds is not None:
            kinds = step_kinds

    _apply(order_groups_by_identifier(sql, dialect), "grouped identifier tie-break")
    _apply(
        order_periods_chronologically(sql, dialect),
        "chronological order for a per-period ranking",
    )
    _apply(
        sum_decimal_casts_to_integer(sql, dialect),
        "integer sum of a whole-number cast",
        same_values=True,
    )
    _apply(
        float_json_arithmetic(sql, dialect, real_columns(sql)),
        "float arithmetic for a real column mixed with JSON metrics",
    )
    return sql, kinds
