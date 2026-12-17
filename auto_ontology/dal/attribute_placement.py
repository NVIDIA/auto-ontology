# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Effective placement of a ColumnAttribute for readers.

``column_attribute.table_id`` and ``source_column`` are the stored anchor:
part of the merge key the import writers maintain. A blocked handoff can
leave that anchor on a retired table while the live owner links already
point at the surviving column, so readers must not treat the anchor as
placement on its own. Placement is structural and never depends on the
repair marker:

* settled anchor (a live owner matches it): the anchor, exactly as stored;
* stale anchor with a live owner: the lowest-id live owner, matching the
  settle step's default choice and the primary-column convention;
* no live owner: the anchor, the only placement left.

Every reader that scopes or reports a ColumnAttribute by table goes
through here, so the list, its counts and certification cannot
disagree about where an attribute lives. Placement is one
representative table; destructive scope is different and uses
:func:`_contained_in`, because deleting through a representative
would cascade owner links in other databases.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import case, exists, func, select

from auto_ontology.dal import schema as s


def _anchor_settled() -> Any:
    """A live owner column matches the stored anchor."""
    return exists(
        select(1)
        .select_from(
            s.column__has_attribute.join(
                s.catalog_column,
                s.catalog_column.c.id == s.column__has_attribute.c.column_id,
            )
        )
        .where(
            s.column__has_attribute.c.attribute_id == s.column_attribute.c.id,
            s.catalog_column.c.name == s.column_attribute.c.source_column,
            s.catalog_column.c.table_id == s.column_attribute.c.table_id,
        )
        .correlate(s.column_attribute)
    )


def _fallback_owner(column: Any) -> Any:
    """*column* of the lowest-id live owner, or NULL with no owner."""
    return (
        select(column)
        .select_from(
            s.column__has_attribute.join(
                s.catalog_column,
                s.catalog_column.c.id == s.column__has_attribute.c.column_id,
            )
        )
        .where(s.column__has_attribute.c.attribute_id == s.column_attribute.c.id)
        .order_by(s.catalog_column.c.id)
        .limit(1)
        .correlate(s.column_attribute)
        .scalar_subquery()
    )


def _effective_table_id() -> Any:
    return case(
        (_anchor_settled(), s.column_attribute.c.table_id),
        else_=func.coalesce(
            _fallback_owner(s.catalog_column.c.table_id),
            s.column_attribute.c.table_id,
        ),
    )


def _effective_source_column() -> Any:
    return case(
        (_anchor_settled(), s.column_attribute.c.source_column),
        else_=func.coalesce(
            _fallback_owner(s.catalog_column.c.name),
            s.column_attribute.c.source_column,
        ),
    )


def _effective_table_in(tables: Any) -> Any:
    """The effective table is in *tables* (a list or a subquery).

    An indexable necessary condition first — anchor in scope or a live
    owner in scope — so the settled/stale split only runs on candidates.
    """
    owner_in = exists(
        select(1)
        .select_from(
            s.column__has_attribute.join(
                s.catalog_column,
                s.catalog_column.c.id == s.column__has_attribute.c.column_id,
            )
        )
        .where(
            s.column__has_attribute.c.attribute_id == s.column_attribute.c.id,
            s.catalog_column.c.table_id.in_(tables),
        )
        .correlate(s.column_attribute)
    )
    return (s.column_attribute.c.table_id.in_(tables) | owner_in) & (
        (_anchor_settled() & s.column_attribute.c.table_id.in_(tables))
        | (
            ~_anchor_settled()
            & func.coalesce(
                _fallback_owner(s.catalog_column.c.table_id),
                s.column_attribute.c.table_id,
            ).in_(tables)
        )
    )


def _owner_table_in(tables: Any, *, inside: bool) -> Any:
    """A live owner column's table is inside (or outside) *tables*."""
    table = s.catalog_column.c.table_id
    return exists(
        select(1)
        .select_from(
            s.column__has_attribute.join(
                s.catalog_column,
                s.catalog_column.c.id == s.column__has_attribute.c.column_id,
            )
        )
        .where(
            s.column__has_attribute.c.attribute_id == s.column_attribute.c.id,
            table.in_(tables) if inside else table.notin_(tables),
        )
        .correlate(s.column_attribute)
    )


def _contained_in(tables: Any) -> Any:
    """Every live owner is in *tables*, and at least one is.

    The destructive-scope predicate: a shared attribute is another
    database's data too, so one representative placement must never
    select it for deletion. With no live owner there is no membership
    to contain, and the stored anchor decides, as it did before
    effective placement.
    """
    owner_inside = _owner_table_in(tables, inside=True)
    owner_outside = _owner_table_in(tables, inside=False)
    has_owner = exists(
        select(1)
        .where(s.column__has_attribute.c.attribute_id == s.column_attribute.c.id)
        .correlate(s.column_attribute)
    )
    return (owner_inside & ~owner_outside) | (
        ~has_owner & s.column_attribute.c.table_id.in_(tables)
    )
