# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Window aggregates a filter in the same SELECT narrows: the ``submit`` check.

``SELECT units, MIN(units) OVER (PARTITION BY department) FROM courses
WHERE units > (SELECT AVG(units) FROM courses)`` executes and returns the
right rows with the wrong minimum: a window function reads the rows its own
SELECT keeps after ``WHERE``, so a filter written to choose the output rows
also shrinks the population the window measures. The minimum above is the
minimum of the rows above average, not of the department. Moving the window
into a CTE or derived table over the full population, with the filter outside
it, computes the measure the question names.

This module finds that shape in one SELECT at a time, from evaluation order
alone: a window aggregate is reported when a ``WHERE`` conjunct of the same
SELECT reads a column the window does not partition by. Such a conjunct can
remove rows from within a partition. A conjunct that reads only partition
columns cannot: it is the same for every row of a partition, so it keeps or
drops whole partitions and leaves each surviving partition's population
whole. Only a bare partition column exempts — a partition item that computes
from a column (``EXTRACT(YEAR FROM d)``, ``UPPER(dept)``) can still group
rows a filter on that column separates. Partition columns are matched by
table and name when both sides are qualified, and by name alone when either
side is not.

A conjunct is judged by the columns it reads in this SELECT's own scope, and
only those: ``units > (SELECT AVG(units) ...)`` is judged by its outer
``units``, while the columns inside the subquery — correlated references to
this SELECT's tables included — belong to that subquery's SELECT, which is
checked on its own. A conjunct that is only a correlated ``EXISTS`` or ``IN``
reads no column in this scope and is not judged. Not read at all: filters in
a join's ``ON`` clause, an aggregate under ``FILTER (WHERE ...)``, and a
named window's definition (``WINDOW w AS (...)``) — ``OVER w`` carries no
partition of its own here, so it is judged as partition-less. Grouped queries
(whose windows read group rows, a different population) and non-aggregate
windows (``ROW_NUMBER``, ``RANK``) are left alone.

The shape is not always wrong: "the minimum among the retained courses" is
meant over the filtered rows, and no reading of the SQL can tell that from
the failure above. So, as with fanout, a false report costs the model a
turn, not the answer: ``submit`` refuses a given SQL text once, and accepts
it unchanged the second time.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from sqlglot import exp
from sqlglot.optimizer.scope import traverse_scope

from auto_ontology.retrieval.text_to_sql.react import config
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext

logger = logging.getLogger(__name__)

_MAX_REPORTED = 5


@dataclass(frozen=True)
class ShrunkWindow:
    """One window aggregate whose population a same-SELECT filter narrows."""

    window: str
    filters: tuple[str, ...]

    def describe(self) -> str:
        filters = ", ".join(f"`{f}`" for f in self.filters)
        return (
            f"{self.window} is computed after the WHERE of the same SELECT, "
            f"so it reads only the rows that filter keeps ({filters}), not "
            "the full population. If the question names the full population, "
            "compute the window in a CTE or derived table over it first, "
            "then apply the filter outside it."
        )


def find_shrunk_windows(statement: exp.Expression) -> list[ShrunkWindow]:
    """Every window aggregate in *statement* a same-SELECT filter narrows."""
    try:
        scopes = traverse_scope(statement)
    except Exception:  # noqa: BLE001 — a shape sqlglot cannot scope is not a finding
        logger.debug("window population: could not scope the query", exc_info=True)
        return []
    found: list[ShrunkWindow] = []
    for scope in scopes:
        if isinstance(scope.expression, exp.Select):
            found += _ScopeCheck(scope.expression).shrunk()
    return list(dict.fromkeys(found))


class _ScopeCheck:
    """The window-population check of one SELECT, without the queries in it."""

    def __init__(self, select: exp.Select):
        self.select = select

    def shrunk(self) -> list[ShrunkWindow]:
        # A grouped SELECT's windows read group rows; whether its WHERE
        # narrows the window or defines the groups' own measures is not
        # separable here, so grouped queries are left alone.
        if self.select.args.get("group"):
            return []
        where = self.select.args.get("where")
        if not where:
            return []
        windows = [
            node
            for node in self.select.find_all(exp.Window)
            if self._local(node) and isinstance(node.this, exp.AggFunc)
        ]
        if not windows:
            return []
        conjuncts = _conjuncts(where.this)
        read = [
            [column for column in conjunct.find_all(exp.Column) if self._local(column)]
            for conjunct in conjuncts
        ]
        found = []
        for window in windows:
            partition = _partition_columns(window)
            narrowing = tuple(
                conjunct.sql()
                for conjunct, columns in zip(conjuncts, read, strict=True)
                if any(not _covered(column, partition) for column in columns)
            )
            if narrowing:
                found.append(ShrunkWindow(window.sql(), narrowing))
        return found

    def _local(self, node: exp.Expression) -> bool:
        return node.find_ancestor(exp.Select) is self.select


def _partition_columns(window: exp.Window) -> list[exp.Column]:
    """The window's partition columns, bare columns only.

    A partition item that computes from a column (``EXTRACT(YEAR FROM d)``,
    ``UPPER(dept)``) does not exempt a filter on that column: rows the filter
    removes can sit inside one of the expression's partitions, so the window
    still reads a shrunken population.
    """
    columns = []
    for part in window.args.get("partition_by") or []:
        if isinstance(part, exp.Paren):
            part = part.this
        if isinstance(part, exp.Column):
            columns.append(part)
    return columns


def _covered(column: exp.Column, partition: list[exp.Column]) -> bool:
    """Whether *column* is one of the *partition* columns.

    Table and name must both match when both sides are qualified, so a
    namesake column of another table does not exempt the filter; an
    unqualified side states only a name, and falls back to matching it.
    """
    for part in partition:
        if part.name.lower() != column.name.lower():
            continue
        if part.table and column.table and part.table.lower() != column.table.lower():
            continue
        return True
    return False


def _conjuncts(condition: exp.Expression) -> list[exp.Expression]:
    condition = condition.this if isinstance(condition, exp.Paren) else condition
    if isinstance(condition, exp.And):
        return _conjuncts(condition.this) + _conjuncts(condition.expression)
    return [condition]


def safe_find_shrunk_windows(statement: exp.Expression) -> list[ShrunkWindow]:
    """:func:`find_shrunk_windows`, where a failing check finds nothing.

    The check only advises against a query that already passed the others, so
    an error in it must not keep the query from running.
    """
    if not config.window_population_check_enabled():
        return []
    try:
        return find_shrunk_windows(statement)
    except Exception:  # noqa: BLE001
        logger.warning("window population check failed; not applied", exc_info=True)
        return []


def _listed(findings: list[ShrunkWindow]) -> str:
    return "\n- ".join(f.describe() for f in findings[:_MAX_REPORTED])


def submit_refusal(
    ctx: ToolContext,
    findings: list[ShrunkWindow],
    sql: str,
    resubmit: str = "submit this version",
) -> str | None:
    """Why ``submit`` refuses *sql*, the first time only; ``None`` to accept it.

    *resubmit* says how to send the same query again, as in ``submit``. On the
    last answer attempt there is no turn to send it again in, so it is accepted.
    """
    if (
        not config.window_population_check_enabled()
        or not findings
        or ctx.last_answer_attempt
        or sql in ctx.window_population_refused
    ):
        return None
    ctx.window_population_refused.add(sql)
    return (
        "Not accepted. Does the question measure over all rows, or only the "
        "filtered ones? A filter in the same SELECT narrows the population a "
        f"window aggregate reads:\n- {_listed(findings)}\nIf the question does "
        f"want the measure over the filtered rows only, {resubmit} again unchanged."
    )


def run_sql_hint(findings: list[ShrunkWindow], limit: int) -> str:
    """A note of at most *limit* chars for ``run_sql``'s result; it only warns."""
    if not config.window_population_check_enabled() or not findings or limit < 2:
        return ""
    hint = (
        "\n\nNote: a filter in the same SELECT narrows the population a "
        f"window aggregate reads:\n- {_listed(findings)}"
    )
    return hint if len(hint) <= limit else hint[: limit - 1] + "…"
