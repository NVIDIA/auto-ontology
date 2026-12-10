# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep a final query replayable after an exploratory read found nothing.

An exploratory ``run_sql`` that reads a table and finds nothing (no rows, or
one row of NULLs and zeros) describes the current data. A model that takes it
as the answer can submit the finding instead of the calculation:
``SELECT CAST(NULL AS INTEGER) AS total`` returns the NULL a SUM over no rows
returns, and keeps returning it once matching rows arrive, where the SUM
returns their total.

After such a read, ``submit`` sends back once a final query whose result reads
no table and states nothing. A table named only in FROM does not count, as in
``SELECT NULL FROM t LIMIT 1``: an output or a filter has to read its columns,
or an aggregate or ``*`` its rows, followed through CTEs and subqueries. A
constant that states something else, as ``SELECT 2 + 2`` does, is not the
empty read's finding and is accepted.

The same query submitted again, or on the last answer attempt, is accepted as
an observation of the current data, and the submission says so.
"""

from __future__ import annotations

import json
import math
from typing import Any

import sqlglot
from sqlglot import exp
from sqlglot.optimizer.scope import Scope, build_scope

from auto_ontology.retrieval.text_to_sql.agents.sql_execution import QueryResponse
from auto_ontology.retrieval.text_to_sql.react import config
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext

ACCEPTED_AS_OBSERVATION = (
    "Accepted as an observation of the current data: the query reads no table, "
    "so it does not recompute the answer when the data changes."
)
# Deeper nesting is read as reading the data rather than followed.
_MAX_DEPTH = 32


class _UnknownScopeLayout(Exception):
    """The installed SQLGlot scope API does not expose set-operation branches."""


def _set_operation_children(scope: Scope) -> list[Scope]:
    # SQLGlot 30.19 renamed this API. An empty list is valid in both versions.
    children = getattr(scope, "set_operation_scopes", None)
    if children is None:
        children = getattr(scope, "union_scopes", None)
    if children is None:
        raise _UnknownScopeLayout
    return children


def reads_data(statement: exp.Expression | None) -> bool | None:
    """Whether the result of *statement* reads a table, or ``None`` if unsure."""
    if statement is None:
        return None
    try:
        root = build_scope(statement)
        return None if root is None else _Reader().scope_reads(root, 0)
    except (sqlglot.errors.SqlglotError, _UnknownScopeLayout):
        return None


def found_nothing(rows: list[list[Any]] | None) -> bool:
    """Whether *rows* is no row, or one row of only NULLs, zeros, FALSE and ''."""
    if rows is None or len(rows) > 1:
        return False
    return all(map(_is_nothing, rows[0])) if rows else True


def frame_rows(frame: Any) -> list[list[Any]] | None:
    """The first two rows of a result frame, as lists of values."""
    try:
        return [list(row) for row in frame.head(2).itertuples(index=False)]
    except AttributeError:
        return None


def response_rows(db_response: QueryResponse) -> list[list[Any]] | None:
    """The rows of a submitted result, or ``None`` when they cannot be read."""
    rows: list[list[Any]] = []
    for part in db_response.result or []:
        text = (part or "").strip()
        if not text:
            continue
        try:
            records = json.loads(text)
        except ValueError:
            return None
        if not isinstance(records, list):
            return None
        for record in records:
            if not isinstance(record, dict):
                return None
            rows.append(list(record.values()))
    return rows


def states_snapshot(
    ctx: ToolContext, statement: exp.Expression | None, db_response: QueryResponse
) -> bool:
    """Whether a submitted result repeats an empty read instead of reading a table."""
    return (
        config.empty_result_check_enabled()
        and ctx.saw_empty_source_probe
        and not db_response.sliced
        and reads_data(statement) is False
        and found_nothing(response_rows(db_response))
    )


def snapshot_rejection(
    ctx: ToolContext,
    statement: exp.Expression | None,
    resubmit: str = "submit this version",
) -> str | None:
    """Why a snapshot result is sent back, or ``None`` when it is accepted.

    ``None`` on the last answer attempt and for a query this sent back once.
    """
    if statement is None or ctx.last_answer_attempt:
        return None
    query = statement.sql()
    if query in ctx.snapshot_checked:
        return None
    ctx.snapshot_checked.add(query)
    return (
        "Not accepted yet. An earlier query read a table and found nothing, and "
        "this query returns that finding as a constant: it reads no table, so it "
        "returns the same result however the data changes. Compute the answer "
        "from the tables and filters the question names; over no matching rows "
        "SUM and AVG return NULL and COUNT returns 0 on their own. If the answer "
        f"does not depend on the data, {resubmit} again."
    )


def was_sent_back(ctx: ToolContext, statement: exp.Expression | None) -> bool:
    """Whether :func:`snapshot_rejection` already sent *statement* back once."""
    return statement is not None and statement.sql() in ctx.snapshot_checked


def _is_nothing(value: Any) -> bool:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return True
    try:
        return bool(value == 0 or value == "")
    except (TypeError, ValueError):
        # pandas.NA cannot be compared; any other value that cannot is data.
        return str(value) == "<NA>"


def _filters(select: exp.Select) -> list[exp.Expression]:
    """The WHERE, HAVING and join conditions of *select*, USING keys as columns."""
    clauses = [select.args.get("where"), select.args.get("having")]
    conditions = [c.this for c in clauses if c is not None]
    for join in select.args.get("joins") or []:
        if join.args.get("on") is not None:
            conditions.append(join.args["on"])
        for key in join.args.get("using") or []:
            conditions.append(exp.column(key.name, table=join.this.alias_or_name))
    return conditions


def _only_nulls(nested: exp.Expression, inner: exp.Expression) -> bool:
    """Whether *nested* is a scalar subquery whose every output is NULL."""
    # EXISTS, IN, ALL and ANY depend on whether there are rows, NULL or not.
    # sqlglot can wrap the subquery once more under the predicate.
    predicates = (exp.Exists, exp.In, exp.All, exp.Any)
    parent = nested.parent
    if (
        isinstance(parent, predicates)
        or (isinstance(parent, exp.Subquery) and isinstance(parent.parent, predicates))
        or not isinstance(inner, exp.Select)
    ):
        return False
    for output in inner.expressions:
        value = output.unalias()
        while isinstance(value, (exp.Cast, exp.Paren)):
            value = value.this
        if not isinstance(value, exp.Null):
            return False
    return bool(inner.expressions)


def _is_star(output: exp.Expression) -> bool:
    return isinstance(output, exp.Star) or isinstance(output.this, exp.Star)


class _Reader:
    """Answers for one statement, each computed once: CTEs that read one
    another several times would otherwise be followed once per path."""

    def __init__(self) -> None:
        self._known: dict[tuple[str, int, str], bool] = {}

    def _once(self, key: tuple[str, int, str], depth: int, answer: Any) -> bool:
        if depth > _MAX_DEPTH:
            return True
        if key not in self._known:
            # A scope met again while it is being followed, as in a recursive
            # CTE, is read as reading the data.
            self._known[key] = True
            self._known[key] = answer()
        return self._known[key]

    def scope_reads(self, scope: Scope, depth: int) -> bool:
        return self._once(
            ("scope", id(scope), ""), depth, lambda: self._scope(scope, depth)
        )

    def _scope(self, scope: Scope, depth: int) -> bool:
        if children := _set_operation_children(scope):
            return any(self.scope_reads(s, depth + 1) for s in children)
        select = scope.expression
        if not isinstance(select, exp.Select):
            return True
        return any(
            self._reads(node, scope, depth)
            for node in [*select.expressions, *_filters(select)]
        )

    def _reads(self, node: exp.Expression, scope: Scope, depth: int) -> bool:
        """Whether *node*, in *scope*, reads a column or the rows of a table."""
        own = list(node.walk(prune=lambda n: isinstance(n, (exp.Subquery, exp.Select))))
        for nested in own:
            if isinstance(nested, (exp.Subquery, exp.Select)):
                inner = nested.this if isinstance(nested, exp.Subquery) else nested
                found = [s for s in scope.subquery_scopes if s.expression is inner]
                # Whether a subquery has rows changes EXISTS, IN and a scalar
                # subquery's value, unless the only value it can return is NULL.
                if (
                    not found
                    or (
                        not _only_nulls(nested, inner)
                        and self.reaches_table(found[0], depth + 1)
                    )
                    or self.scope_reads(found[0], depth + 1)
                ):
                    return True
        own = [n for n in own if not isinstance(n, (exp.Subquery, exp.Select))]
        sources = {
            name.lower(): source for name, (_, source) in scope.selected_sources.items()
        }
        # An aggregate, a window or * depends on how many rows there are.
        if any(isinstance(n, (exp.AggFunc, exp.Window, exp.Star)) for n in own) and any(
            self.reaches_table(source, depth) for source in sources.values()
        ):
            return True
        for column in own:
            if not isinstance(column, exp.Column):
                continue
            name = column.table.lower() if column.table else ""
            if not name and len(sources) == 1:
                name = next(iter(sources))
            source = sources.get(name)
            if source is None:
                return True
            if isinstance(column.this, exp.Star) or not isinstance(source, Scope):
                reads = self.reaches_table(source, depth)
            else:
                reads = self.output_reads(source, column.name, depth + 1)
            if reads:
                return True
        return False

    def reaches_table(self, source: Any, depth: int) -> bool:
        """Whether *source* is, or selects from, a named table."""
        if not isinstance(source, Scope):
            return not (isinstance(source, exp.Table) and not source.name)

        def answer() -> bool:
            inner = _set_operation_children(source) or [
                s for _, s in source.selected_sources.values()
            ]
            return any(self.reaches_table(s, depth + 1) for s in inner)

        return self._once(("table", id(source), ""), depth, answer)

    def output_reads(self, scope: Scope, name: str, depth: int) -> bool:
        """Whether the output *name* of *scope*, or the rows it keeps, read a table."""
        return self._once(
            ("output", id(scope), name.lower()),
            depth,
            lambda: self._output(scope, name.lower(), depth),
        )

    def _output(self, scope: Scope, name: str, depth: int) -> bool:
        select = scope.expression
        if _set_operation_children(scope) or not isinstance(select, exp.Select):
            return self.scope_reads(scope, depth)
        outputs = select.expressions
        if any(map(_is_star, outputs)):
            return self.scope_reads(scope, depth)
        # A column list, as in WITH v(a, b) AS (...), names the outputs in order.
        names = [c.lower() for c in scope.outer_columns] or [
            o.alias_or_name.lower() for o in outputs
        ]
        if name not in names or names.index(name) >= len(outputs):
            return True
        output = outputs[names.index(name)]
        return any(
            self._reads(node, scope, depth) for node in [output, *_filters(select)]
        )
