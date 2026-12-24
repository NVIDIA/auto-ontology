# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare two SQL queries for structural equivalence.
The comparison is **insensitive to SELECT-column order** wherever that order
cannot be observed: the main SELECT, ``EXISTS`` operands, and CTEs or derived
tables that do not rename their columns positionally.  An optional
``ignore_literals`` flag neutralises constant values (strings, numbers,
booleans) so that two queries differing only in filter values are considered
equal.

Column order and integer ordinals are **kept** wherever SQL reads them by
position, because there two orders mean two different queries:

* ``ORDER BY 1`` / ``GROUP BY 2`` -- the ordinal names a SELECT column;
* set-operation branches (``UNION``, ``INTERSECT``, ``EXCEPT``) pair columns by
  position;
* ``INSERT ... SELECT`` and ``CREATE TABLE ... AS SELECT`` map or lay out
  columns by position;
* a CTE or derived table with a column list (``WITH w(p, q) AS ...``,
  ``AS s(x, y)``) renames by position;
* ``(a, b) IN (SELECT ...)`` compares tuples by position;
* any of the above reached through an outer ``SELECT *``.

Calling these equal would let query-history ingestion fold one query's text
and counters into a different query.  Leaving a genuinely equivalent pair
apart only costs a second history row, so anything not known to be
order-free is compared as written.

Example
-------
::

    from query_comparator import compare_queries

    same = compare_queries(
        "SELECT id, name FROM users WHERE created > '2024-01-01'",
        "SELECT name, id FROM users WHERE created > '2025-06-15'",
        ignore_literals=True,
    )
    # same -> True
"""

from __future__ import annotations

import logging

import sqlglot
from sqlglot import exp

logger = logging.getLogger(__name__)


def _is_ordinal(literal: exp.Literal) -> bool:
    """Whether *literal* is a positional reference such as ``ORDER BY 1``."""
    if not literal.is_int:
        return False
    parent = literal.parent
    if isinstance(parent, exp.Group):
        return True
    return isinstance(parent, exp.Ordered) and isinstance(parent.parent, exp.Order)


def _has_ordinal_reference(select: exp.Select) -> bool:
    """Whether *select*'s own ORDER BY or GROUP BY names a column by position."""
    order = select.args.get("order")
    group = select.args.get("group")
    candidates = [o.this for o in order.expressions] if order else []
    candidates += list(group.expressions) if group else []
    return any(isinstance(c, exp.Literal) and _is_ordinal(c) for c in candidates)


def _renames_columns(node: exp.Expression) -> bool:
    """Whether *node* (a CTE or derived table) has a positional column list."""
    alias = node.args.get("alias")
    return isinstance(alias, exp.TableAlias) and bool(alias.columns)


def _select_order_is_free(select: exp.Select) -> bool:
    """Whether reordering *select*'s output columns leaves the query unchanged.

    Only contexts known to ignore column order qualify; anything else --
    set-operation branches, ``INSERT``/``CREATE`` sources, ``IN`` subqueries,
    lateral sources and whatever sqlglot adds later -- is treated as
    positional.  A CTE or derived table is free only when its consumer is,
    since an outer ``SELECT *`` passes the inner order straight through.
    """
    if _has_ordinal_reference(select):
        return False

    node: exp.Expression = select
    while isinstance(node.parent, (exp.Subquery, exp.Paren)):
        node = node.parent
        if isinstance(node, exp.Subquery) and _renames_columns(node):
            return False

    parent = node.parent
    if parent is None or isinstance(parent, exp.Exists):
        return True
    if isinstance(parent, (exp.From, exp.Join)):
        consumer = parent.parent
    elif isinstance(parent, exp.CTE):
        if _renames_columns(parent):
            return False
        with_ = parent.parent
        consumer = with_.parent if with_ is not None else None
    else:
        return False
    return isinstance(consumer, exp.Select) and _select_order_is_free(consumer)


def _normalize(tree: exp.Expression, dialect: str | None, ignore_literals: bool) -> str:
    """Return a canonical SQL string for *tree* suitable for equality comparison.

    1. Optionally replace every literal value with a ``?`` placeholder,
       except integer ordinals in ``ORDER BY`` / ``GROUP BY``.
    2. Sort the SELECT expressions alphabetically in every ``SELECT`` whose
       column order cannot be observed (see :func:`_select_order_is_free`).
    3. Lower-case the resulting SQL for case-insensitive identifier matching.
    """
    tree = tree.copy()
    # Decide before rewriting anything, while ordinals are still literals.
    order_free = [s for s in tree.find_all(exp.Select) if _select_order_is_free(s)]

    if ignore_literals:
        for literal in list(tree.find_all(exp.Literal)):
            if not _is_ordinal(literal):
                literal.replace(exp.Placeholder())
        # Double-quoted values (e.g. "15/12/2024") are parsed as quoted
        # identifiers rather than string literals.  Neutralise unqualified
        # quoted-identifier Column nodes that almost certainly represent
        # constant values rather than real column references.
        for col in list(tree.find_all(exp.Column)):
            ident = col.this
            if (
                isinstance(ident, exp.Identifier)
                and ident.args.get("quoted")
                and not col.table
            ):
                col.replace(exp.Placeholder())

    for select_node in order_free:
        exprs = list(select_node.expressions)
        if len(exprs) > 1:
            exprs.sort(key=lambda e: e.sql(dialect=dialect).lower())
            select_node.set("expressions", exprs)

    return tree.sql(dialect=dialect).lower()


def normalize_sql(
    sql: str,
    dialect: str | None = None,
    ignore_literals: bool = False,
) -> str | None:
    """Parse *sql* and return its canonical normalised form.

    Returns ``None`` when the SQL cannot be parsed.  The returned string can
    be cached and compared with ``==`` to detect structural equivalence
    without re-parsing.
    """
    try:
        tree = sqlglot.parse_one(sql, dialect=dialect)
    except sqlglot.errors.ParseError:
        return None
    return _normalize(tree, dialect, ignore_literals)


def compare_queries(
    sql1: str,
    sql2: str,
    dialect: str | None = None,
    ignore_literals: bool = False,
) -> bool:
    """Return ``True`` when *sql1* and *sql2* are structurally equivalent.

    Parameters
    ----------
    sql1, sql2:
        SQL query strings to compare.
    dialect:
        Optional sqlglot dialect (e.g. ``"duckdb"``, ``"snowflake"``).
    ignore_literals:
        When ``True``, all constant values (strings, numbers) are replaced
        with placeholders before comparison.  This makes
        ``WHERE x = '2024'`` equal to ``WHERE x = '2025'``.
    """
    n1 = normalize_sql(sql1, dialect=dialect, ignore_literals=ignore_literals)
    n2 = normalize_sql(sql2, dialect=dialect, ignore_literals=ignore_literals)
    if n1 is None or n2 is None:
        return False
    return n1 == n2
