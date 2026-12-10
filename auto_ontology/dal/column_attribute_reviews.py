# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare the columns a ColumnAttribute was certified against with the live catalog.

The ColumnAttribute counterpart of :mod:`auto_ontology.dal.sql_attribute_reviews`.
A review binds the attribute's ``HAS_ATTRIBUTE`` owners; there is usually one,
but an attribute shared across sources has one in each, and drift in any of
them makes the review incompatible.
"""

from collections.abc import Iterable
from datetime import datetime

from sqlalchemy import (
    FromClause,
    Join,
    Select,
    and_,
    any_,
    case,
    func,
    literal,
    or_,
    select,
    update,
)
from sqlalchemy.dialects.postgresql import ARRAY, TEXT, insert
from sqlalchemy.sql.elements import ColumnElement

from auto_ontology.dal import schema as s
from auto_ontology.dal.catalog_review_lock import (
    CatalogReviewConflict,
    exempt_review_from_pending_key_check,
    lock_review_sources,
)
from auto_ontology.dal.session import IN_QUERY_BATCH, store, write_transaction
from auto_ontology.dal.sql_attribute_reviews import type_family

_review = s.column_attribute_review
_binding = s.column_attribute_review_binding
_attribute = s.column_attribute
_owner = s.column__has_attribute
_column = s.catalog_column
_table = s.catalog_table
_schema = s.catalog_schema
_database = s.catalog_database

#: In the order :func:`_owning_columns` projects them.
_BINDING = (
    "attribute_id",
    "column_id",
    "database_id",
    "database_name",
    "schema_id",
    "table_id",
    "table_name",
    "column_name",
    "data_type",
)


def _owning_columns() -> Select:
    """The bindings a review records: each owning column, its table and source."""
    return select(
        _owner.c.attribute_id,
        _column.c.id.label("column_id"),
        _schema.c.database_id,
        _database.c.name.label("database_name"),
        _schema.c.id.label("schema_id"),
        _table.c.id.label("table_id"),
        _table.c.name.label("table_name"),
        _column.c.name.label("column_name"),
        _column.c.data_type,
    ).select_from(
        _owner.join(_column, _column.c.id == _owner.c.column_id)
        .join(_table, _table.c.id == _column.c.table_id)
        .join(_schema, _schema.c.id == _table.c.schema_id)
        .join(_database, _database.c.id == _schema.c.database_id)
    )


def lock_column_review_sources(attr_id: str) -> set[str]:
    """Lock every catalog an explicit column certification may bind."""
    owners = _owning_columns().where(_owner.c.attribute_id == attr_id).subquery()
    names = {
        row["database_name"]
        for row in store().query_read(select(owners.c.database_name).distinct())
    }
    lock_review_sources(names)
    return names


def record_column_review(
    attr_id: str, *, locked_sources: set[str] | None = None
) -> None:
    """Save the owning columns' bindings in the same transaction as approval.

    Replaces the previous review's bindings. Raises ``ValueError`` when the
    attribute has no owning column: a review that binds nothing could never
    detect drift later.
    """
    store().query_write(_binding.delete().where(_binding.c.attribute_id == attr_id))
    statement = insert(_review).values(
        attribute_id=attr_id, reviewed_at=func.clock_timestamp()
    )
    store().query_write(
        statement.on_conflict_do_update(
            index_elements=[_review.c.attribute_id],
            set_={"incompatible": False, "reviewed_at": statement.excluded.reviewed_at},
        )
    )
    # Lock the columns as their types are read and until certification commits.
    # Otherwise a refresh can retype a column and scan for drift while this
    # binding is still invisible. Lock only the owning columns, in id order.
    owning_columns = (
        _owning_columns()
        .where(_owner.c.attribute_id == attr_id)
        .order_by(_column.c.id)
        .with_for_update(read=True, of=_column)
    )
    rows = store().query_write(
        insert(_binding)
        .from_select(list(_BINDING), owning_columns)
        .returning(_binding.c.database_name)
    )
    if not rows:
        raise ValueError(
            "This attribute is not linked to any column in the catalog, so it "
            "cannot be certified. Link it to a column first: re-ingest the "
            "source or compile its table, or import a model that declares it."
        )
    if locked_sources is not None:
        bound_sources = {row["database_name"] for row in rows}
        if not bound_sources <= locked_sources:
            raise CatalogReviewConflict(
                "The attribute's catalog sources changed while it was being reviewed. "
                "Retry certification."
            )
        exempt_review_from_pending_key_check(
            bound_sources, "column_attributes", attr_id
        )


def backfill_column_reviews(database_name: str) -> int:
    """Record a baseline for certified attributes of *database_name* that lack one.

    Attributes certified before reviews were tracked have nothing to compare a
    refresh with. Called before a refresh writes the catalog, so the baseline is
    the schema the certification has been served against so far. Every owning
    column is bound, including those in other sources. An attribute already
    without a column needs none: :func:`review_status` reports it incompatible
    as it is. Returns the number of reviews recorded.

    One transaction: a review left without its bindings would read as current
    and never detect drift, and having a review it is not backfilled again.
    """
    owned_here = (
        select(1)
        .select_from(
            _owner.join(_column, _column.c.id == _owner.c.column_id)
            .join(_table, _table.c.id == _column.c.table_id)
            .join(_schema, _schema.c.id == _table.c.schema_id)
            .join(_database, _database.c.id == _schema.c.database_id)
        )
        .where(
            _owner.c.attribute_id == _attribute.c.id,
            _database.c.name == database_name,
        )
        .correlate(_attribute)
        .exists()
    )
    with write_transaction():
        headers = store().query_write(
            insert(_review)
            .from_select(
                ["attribute_id"],
                select(_attribute.c.id).where(
                    _attribute.c.certified.is_(True),
                    owned_here,
                    ~select(1)
                    .where(_review.c.attribute_id == _attribute.c.id)
                    .exists(),
                ),
            )
            .on_conflict_do_nothing(index_elements=[_review.c.attribute_id])
            .returning(_review.c.attribute_id)
        )
        attribute_ids = [row["attribute_id"] for row in headers]
        for start in range(0, len(attribute_ids), IN_QUERY_BATCH):
            batch = attribute_ids[start : start + IN_QUERY_BATCH]
            store().query_write(
                insert(_binding).from_select(
                    list(_BINDING),
                    _owning_columns().where(_owner.c.attribute_id.in_(batch)),
                )
            )
    return len(attribute_ids)


def with_review(source: FromClause) -> Join:
    """Attach each attribute's last review to a FROM clause holding ``column_attribute``.

    Keyed by attribute, so the join never multiplies rows. Required by
    :func:`review_status` and :func:`effective_certified`.
    """
    return source.outerjoin(_review, _review.c.attribute_id == _attribute.c.id)


# A subquery rather than a join: an attribute may have several owning columns.
# Correlated to the attribute alone, as callers' FROM may already hold
# `column__has_attribute`, which would otherwise correlate too.
def _owned() -> ColumnElement[bool]:
    return (
        select(1)
        .where(_owner.c.attribute_id == _attribute.c.id)
        .correlate(_attribute)
        .exists()
    )


# Checked on read rather than flagged by each writer: imports in both modes and
# compiles add owners, and any later path that links one is covered too.
def _unbound_owner() -> ColumnElement[bool]:
    """Whether the attribute has an owning column its last review did not bind."""
    bound = (
        select(1)
        .where(
            _binding.c.attribute_id == _owner.c.attribute_id,
            _binding.c.column_id == _owner.c.column_id,
        )
        .correlate(_owner)
        .exists()
    )
    return (
        select(1)
        .where(_owner.c.attribute_id == _attribute.c.id, ~bound)
        .correlate(_attribute)
        .exists()
    )


def review_status() -> ColumnElement[str]:
    """``pending``, ``untracked``, ``current`` or ``incompatible``, as for SQL.

    An attribute nobody certifies is pending whatever its last review says;
    the review is kept, and certifying again replaces it. A certified attribute
    with no owning column is incompatible whether or not it was ever reviewed:
    a rename or drop replaces the column, and the ``HAS_ATTRIBUTE`` link
    cascades away with the old one. A reviewed attribute linked since to a
    column its review did not bind is incompatible too, until certifying again
    binds it. Needs :func:`with_review` in the statement's FROM clause.
    """
    return case(
        (_attribute.c.certified.is_not(True), "pending"),
        (_review.c.incompatible, "incompatible"),
        (~_owned(), "incompatible"),
        (_review.c.attribute_id.is_(None), "untracked"),
        (_unbound_owner(), "incompatible"),
        else_="current",
    )


def effective_certified() -> ColumnElement[bool]:
    """Same result as ``review_status() IN CERTIFIED_STATUSES``.

    Needs :func:`with_review` in the statement's FROM clause.
    """
    return and_(
        _attribute.c.certified.is_(True),
        _review.c.incompatible.is_not(True),
        _owned(),
        or_(_review.c.attribute_id.is_(None), ~_unbound_owner()),
    )


def _drifted_binding() -> ColumnElement[bool]:
    """Whether a binding of the correlated review no longer matches the catalog.

    A binding holds while its column is still one of the attribute's owners,
    unchanged: a rename or drop replaces the column id, a move changes its
    table, schema or source, an in-place retype keeps the id but not the base
    type (see :func:`~auto_ontology.dal.sql_attribute_reviews.type_family`),
    and an import that relinks the attribute removes the owner link.
    """
    still_bound = (
        select(literal(1))
        .select_from(
            _owner.join(_column, _column.c.id == _owner.c.column_id)
            .join(_table, _table.c.id == _column.c.table_id)
            .join(_schema, _schema.c.id == _table.c.schema_id)
        )
        .where(
            _owner.c.attribute_id == _binding.c.attribute_id,
            _column.c.id == _binding.c.column_id,
            _column.c.table_id == _binding.c.table_id,
            _column.c.name == _binding.c.column_name,
            type_family(_column.c.data_type).is_not_distinct_from(
                type_family(_binding.c.data_type)
            ),
            _table.c.name == _binding.c.table_name,
            _table.c.schema_id == _binding.c.schema_id,
            _schema.c.database_id == _binding.c.database_id,
        )
        .correlate(_binding)
        .exists()
    )
    return (
        select(1)
        .where(_binding.c.attribute_id == _review.c.attribute_id, ~still_bound)
        .correlate(_review)
    )


def _mark(scope: ColumnElement[bool]) -> list[str]:
    """Flag reviews with a drifted binding among those *scope* selects."""
    drifted = _drifted_binding().where(scope).exists()
    rows = store().query_write(
        update(_review)
        .where(~_review.c.incompatible, drifted)
        .values(incompatible=True)
        .returning(_review.c.attribute_id)
    )
    return [row["attribute_id"] for row in rows]


def mark_incompatible_column_reviews(database_name: str) -> list[str]:
    """Record newly incompatible column reviews after a successful source refresh.

    Only bindings in *database_name* are compared, so other sources an
    attribute is shared with stay out of it. Scoped by name, so a binding left
    from before a reset of the source is caught here too. Returns the
    attribute ids flagged.
    """
    return _mark(_binding.c.database_name == database_name)


def mark_column_reviews_of_attributes(attribute_ids: Iterable[str]) -> list[str]:
    """Flag reviews of *attribute_ids* whose owning columns changed.

    For writes outside a refresh that relink attributes, such as a model
    import. Returns the attribute ids flagged.
    """
    ids = sorted(set(attribute_ids))
    flagged: list[str] = []
    for start in range(0, len(ids), IN_QUERY_BATCH):
        flagged += _mark(
            _binding.c.attribute_id.in_(ids[start : start + IN_QUERY_BATCH])
        )
    return flagged


def mark_column_reviews_reading_keys(
    table_ids: Iterable[str],
    column_ids: Iterable[str],
    *,
    excluded_review_ids: Iterable[str] = (),
    reviewed_before: datetime | None = None,
) -> list[str]:
    """Flag reviews bound to *table_ids* or *column_ids*, whose keys changed.

    A binding is still to the same column, so :func:`_mark` would not flag it,
    but the grain or join it was reviewed against is gone. Returns the
    attribute ids flagged. Explicit certifications made after publication
    are exempt; the timestamp cutoff is only for legacy checkpoints.
    """
    scope = [~_review.c.incompatible]
    if excluded := sorted(set(excluded_review_ids)):
        scope.append(~(_review.c.attribute_id == any_(literal(excluded, ARRAY(TEXT)))))
    if reviewed_before is not None:
        scope.append(_review.c.reviewed_at <= reviewed_before)
    flagged: list[str] = []
    for field, ids in (
        (_binding.c.table_id, sorted(set(table_ids))),
        (_binding.c.column_id, sorted(set(column_ids))),
    ):
        for start in range(0, len(ids), IN_QUERY_BATCH):
            bound = (
                select(1)
                .where(
                    _binding.c.attribute_id == _review.c.attribute_id,
                    field.in_(ids[start : start + IN_QUERY_BATCH]),
                )
                .correlate(_review)
                .exists()
            )
            rows = store().query_write(
                update(_review)
                .where(*scope, bound)
                .values(incompatible=True)
                .returning(_review.c.attribute_id)
            )
            flagged += [row["attribute_id"] for row in rows]
    return flagged


def mark_column_reviews_of_deleted_sources(database_ids: list[str]) -> None:
    """Flag column reviews with a binding in a source that was reset."""
    if database_ids:
        bound_there = (
            select(1)
            .where(
                _binding.c.attribute_id == _review.c.attribute_id,
                _binding.c.database_id.in_(database_ids),
            )
            .correlate(_review)
            .exists()
        )
        store().query_write(
            update(_review)
            .where(~_review.c.incompatible, bound_there)
            .values(incompatible=True)
        )
