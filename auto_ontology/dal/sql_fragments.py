# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reusable SQL expressions shared across the catalog and semantic reads.

Small, but disproportionately load-bearing: the description fallback here
decides what the UI and the SQL generator see as a column's description.

A paging note that belongs to callers rather than here: without a total
``ORDER BY``, consecutive pages can both repeat and drop rows. Every paged
query must order by something unique.
"""

from __future__ import annotations

from sqlalchemy import ColumnElement, FromClause, and_, case, false, or_, func, select

from auto_ontology.dal import schema as s
from auto_ontology.dal.column_attribute_reviews import effective_certified, with_review


def name_contains(column: ColumnElement, search: str) -> ColumnElement:
    """Case-insensitive substring match on *column*, wildcards escaped.

    The caller means a literal substring. Unescaped, ``_`` matches any
    character (so ``customer_id`` also finds ``customerXid``) and a lone ``%``
    returns every row.
    """
    needle = (
        search.strip().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    )
    return column.ilike(f"%{needle}%", escape="\\")


INFERRED_FK_METHODS = ("value_confirmed", "value_match", "meaning_judged", "llm_pick")


def _unambiguous_inference(
    edge: FromClause, *, active: bool = False
) -> ColumnElement[bool]:
    """An inferred FK names an attribute, not which owner passed validation.

    Do not extend its proof to owners added after compilation. Leave declared
    and legacy relationships on their existing paths.
    """
    owners = s.column__has_attribute.alias("inferred_owners")
    multiple = (
        select(1)
        .select_from(owners)
        .where(owners.c.attribute_id == edge.c.attribute_id)
        .correlate(edge)
        .offset(1)
        .exists()
    )
    return or_(
        edge.c.method.is_(None),
        edge.c.method.not_in(INFERRED_FK_METHODS),
        and_(~multiple, edge.c.use_in_join_paths.is_(True)) if active else ~multiple,
    )


def _reference_column(
    link_table: FromClause, column_id: ColumnElement
) -> ColumnElement:
    match = link_table.c.column_id == column_id
    if link_table is s.column__semantic_fk:
        return and_(match, _unambiguous_inference(link_table, active=True))
    return match


def _non_blank(column: ColumnElement) -> ColumnElement:
    """The column's value, or ``NULL`` when it is absent or whitespace.

    Blank is treated as missing throughout the fallback, so an empty string
    stored on a column does not mask a real description on the attribute behind
    it. Dropping the guard would make the fallback silently useless for every
    row someone had saved and cleared.
    """
    return func.nullif(func.trim(func.coalesce(column, "")), "")


def _attribute_description(column_id: ColumnElement, link_table) -> ColumnElement:
    """First non-blank ColumnAttribute description reachable via *link_table*."""
    attribute = s.column_attribute
    return (
        select(attribute.c.description)
        .select_from(
            link_table.join(attribute, attribute.c.id == link_table.c.attribute_id)
        )
        .where(
            _reference_column(link_table, column_id),
            _non_blank(attribute.c.description).isnot(None),
        )
        # Ordering by id keeps the answer the same between calls. Which
        # attribute wins when a column has several is still arbitrary, but it
        # is at least stably arbitrary.
        .order_by(attribute.c.id)
        .limit(1)
        .scalar_subquery()
    )


def _attribute_certified(
    column_id: ColumnElement, link_table: FromClause
) -> ColumnElement:
    """Effective certification of the attribute :func:`_attribute_description` picks.

    Not the raw flag: an attribute whose column changed since review, or is
    gone, must not be shown as certified.
    """
    attribute = s.column_attribute
    return (
        select(effective_certified())
        .select_from(
            with_review(
                link_table.join(attribute, attribute.c.id == link_table.c.attribute_id)
            )
        )
        .where(
            _reference_column(link_table, column_id),
            _non_blank(attribute.c.description).isnot(None),
        )
        .order_by(attribute.c.id)
        .limit(1)
        .scalar_subquery()
    )


def column_description_expr(column=s.catalog_column) -> ColumnElement:
    """A column's description, falling back through its attributes.

    Prefers the column's own description; then a ``HAS_ATTRIBUTE`` attribute's;
    then a ``SEMANTIC_FK`` one's. The order matters and is not alphabetical: an
    attribute the column *is* an instance of describes it better than one it
    merely *references*.

    Takes the **table or alias** the caller is selecting from, not an id. Both
    are needed — ``description`` for the first branch and ``id`` to correlate
    the subqueries — and reading the description back out of a second
    ``SELECT`` on ``catalog_column`` would correlate the table with itself,
    turning the ``WHERE`` into a tautology that matches every row. Postgres
    catches that as a cardinality violation rather than returning a wrong
    answer, which is the good outcome; passing the alias avoids it entirely.
    """
    return func.coalesce(
        _non_blank(column.c.description), column_attribute_description_expr(column)
    )


def column_attribute_description_expr(column=s.catalog_column) -> ColumnElement:
    """The description of the attribute a column *is*, else of the one it references.

    The attribute half of :func:`column_description_expr`, for a caller that
    shows it beside the column's own description rather than instead of it.
    Takes the table or alias, for the same reason.
    """
    return func.coalesce(
        _attribute_description(column.c.id, s.column__has_attribute),
        _attribute_description(column.c.id, s.column__semantic_fk),
    )


def column_attribute_certified_expr(
    column: FromClause = s.catalog_column,
) -> ColumnElement:
    """Whether the description :func:`column_attribute_description_expr`
    returns is certified: the flag of the attribute that supplied it.

    Follows the same order, so a column showing the attribute it references
    reports that attribute's certification. ``false`` when there is none.
    """
    return case(
        (
            _attribute_description(column.c.id, s.column__has_attribute).isnot(None),
            func.coalesce(
                _attribute_certified(column.c.id, s.column__has_attribute), false()
            ),
        ),
        (
            _attribute_description(column.c.id, s.column__semantic_fk).isnot(None),
            func.coalesce(
                _attribute_certified(column.c.id, s.column__semantic_fk), false()
            ),
        ),
        else_=false(),
    )


def table_description_expr(table=s.catalog_table) -> ColumnElement:
    """A table's description, falling back to the Term it represents.

    Takes the table or alias, for the same reason as
    :func:`column_description_expr`.
    """
    table_id = table.c.id
    from_term = (
        select(s.term.c.description)
        .select_from(s.table__term.join(s.term, s.term.c.id == s.table__term.c.term_id))
        .where(
            s.table__term.c.table_id == table_id,
            _non_blank(s.term.c.description).isnot(None),
        )
        .order_by(s.term.c.id)
        .limit(1)
        .scalar_subquery()
    )
    return func.coalesce(_non_blank(table.c.description), from_term)


def table_description_certified_expr(
    table: FromClause = s.catalog_table,
) -> ColumnElement:
    """Whether the description :func:`table_description_expr` returns is
    certified: the table's own flag, or the flag of the Term it falls back to.
    """
    term_certified = (
        select(s.term.c.description_certified)
        .select_from(s.table__term.join(s.term, s.term.c.id == s.table__term.c.term_id))
        .where(
            s.table__term.c.table_id == table.c.id,
            _non_blank(s.term.c.description).isnot(None),
        )
        .order_by(s.term.c.id)
        .limit(1)
        .scalar_subquery()
    )
    return case(
        (_non_blank(table.c.description).isnot(None), table.c.description_certified),
        else_=func.coalesce(term_certified, false()),
    )
