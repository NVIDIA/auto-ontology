# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Persistence operations for automatic PII classification."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from sqlalchemy import (
    ColumnElement,
    Select,
    Text,
    exists,
    func,
    literal,
    not_,
    or_,
    select,
)
from sqlalchemy.dialects.postgresql import insert

from auto_ontology.dal import schema as s
from auto_ontology.dal.datasources import VALUE_PROFILE_COLUMNS
from auto_ontology.dal.session import IN_QUERY_BATCH, store, write_transaction
from auto_ontology.dal.tags import (
    PII_TAG_NAME,
    TARGET_COLUMN,
    TARGET_COLUMN_ATTRIBUTE,
    TARGET_SQL_ATTRIBUTE,
    detach_tag,
    get_tag_by_name,
)


def mark_columns_pii_processed(column_ids: list[str]) -> int:
    """Mark successfully classified catalog columns as processed.

    Ids are updated in batches of :data:`IN_QUERY_BATCH`. A first ingest of a
    large catalog can have more columns than psycopg's 65535 bind parameters,
    and a single ``IN`` of that many literals would raise -- silently, since
    ingest swallows a detection failure, and permanently, since nothing would
    then be marked processed to shrink the next pass.
    """

    if not column_ids:
        return 0

    marked = 0
    for offset in range(0, len(column_ids), IN_QUERY_BATCH):
        chunk = column_ids[offset : offset + IN_QUERY_BATCH]
        rows = store().query_write(
            s.catalog_column.update()
            .where(
                s.catalog_column.c.id.in_(chunk),
                s.catalog_column.c.pii_processed.is_(False),
            )
            .values(pii_processed=True)
            .returning(s.catalog_column.c.id)
        )
        marked += len(rows)
    return marked


def pii_tagged_column_ids(column_ids: list[str]) -> set[str]:
    """The subset of *column_ids* that carry the shared ``PII`` tag.

    Read from the label on the column, so a hand-applied tag counts exactly
    like a detector one. Empty when no column was ever tagged ``PII`` (the tag
    does not exist yet). Batched by :data:`IN_QUERY_BATCH` for the same
    bind-parameter limit as :func:`mark_columns_pii_processed`.
    """
    ids = [column_id for column_id in column_ids if column_id]
    if not ids:
        return set()
    pii_tag = get_tag_by_name(PII_TAG_NAME)
    if pii_tag is None:
        return set()

    tagged: set[str] = set()
    for offset in range(0, len(ids), IN_QUERY_BATCH):
        chunk = ids[offset : offset + IN_QUERY_BATCH]
        rows = store().query_read(
            select(s.tag_target.c.column_id).where(
                s.tag_target.c.tag_id == str(pii_tag["id"]),
                s.tag_target.c.column_id.in_(chunk),
            )
        )
        tagged.update(str(row["column_id"]) for row in rows)
    return tagged


@contextmanager
def writing_values_of(column_id: str) -> Iterator[bool]:
    """A transaction for writing one column's values; yields whether it may.

    ``False`` when the column is tagged ``PII`` or gone. Its row is locked until
    the block commits, and inserting a tag target needs a share lock on that row
    for its foreign key. So a tag is either committed and seen here, or waits
    until the values are visible to the clean-up that follows it.
    """
    with write_transaction():
        locked = store().query_read(
            select(s.catalog_column.c.id)
            .where(s.catalog_column.c.id == column_id)
            .with_for_update()
        )
        # A statement of its own: only one that starts after the lock was
        # granted sees a tag whose transaction the lock waited for.
        yield bool(locked) and not pii_tagged_column_ids([column_id])


def _pii_column_scope(
    column_ids: list[str] | None,
) -> tuple[ColumnElement[bool], list[list[str] | None]] | None:
    """The "column is tagged ``PII``" condition, and the id chunks to apply it to.

    ``None`` when there is nothing to do: no ``PII`` tag exists yet, or
    *column_ids* names no column. A ``None`` chunk means the whole catalog.
    """
    pii_tag = get_tag_by_name(PII_TAG_NAME)
    if pii_tag is None:
        return None
    tagged = (
        select(literal(1))
        .where(
            s.tag_target.c.tag_id == str(pii_tag["id"]),
            s.tag_target.c.column_id == s.catalog_column.c.id,
        )
        .exists()
    )
    if column_ids is None:
        return tagged, [None]
    ids = [column_id for column_id in column_ids if column_id]
    if not ids:
        return None
    return tagged, [
        ids[offset : offset + IN_QUERY_BATCH]
        for offset in range(0, len(ids), IN_QUERY_BATCH)
    ]


def clear_values_of_pii_columns(column_ids: list[str] | None = None) -> int:
    """Null the value profile of ``PII``-tagged columns that still hold one.

    Every field in :data:`~auto_ontology.dal.datasources.VALUE_PROFILE_COLUMNS`,
    for every tagged column -- or only those among *column_ids* -- whose profile
    is not already empty. Driven by the labels, like
    :func:`tag_attributes_of_tagged_columns`, so a hand-applied or rule-applied
    tag counts, and a column cleared once is not touched again: the pass is
    idempotent and the first run is the backfill.

    Returns how many columns were cleared.
    """
    scope = _pii_column_scope(column_ids)
    if scope is None:
        return 0
    tagged, chunks = scope
    holding = or_(
        *(s.catalog_column.c[name].is_not(None) for name in VALUE_PROFILE_COLUMNS)
    )

    cleared = 0
    for chunk in chunks:
        conditions = [tagged, holding]
        if chunk is not None:
            conditions.append(s.catalog_column.c.id.in_(chunk))
        rows = store().query_write(
            s.catalog_column.update()
            .where(*conditions)
            .values(dict.fromkeys(VALUE_PROFILE_COLUMNS))
            .returning(s.catalog_column.c.id)
        )
        cleared += len(rows)
        _clear_notes_quoting(chunk)
    return cleared


def _clear_notes_quoting(chunk: list[str] | None) -> None:
    """Null the value notes that quote a ``PII``-tagged column of their table.

    A code column's note lists another column's values ("codes by country —
    WE: France, Germany") and names that column, so tagging ``country`` must
    clear ``region``'s note as well as ``country``'s own profile. *chunk*
    limits the tagged columns considered, as in the caller.
    """
    pii_tag = get_tag_by_name(PII_TAG_NAME)
    if pii_tag is None:
        return
    source = s.catalog_column.alias("pii_source")
    source_tagged = (
        select(literal(1))
        .where(
            s.tag_target.c.tag_id == str(pii_tag["id"]),
            s.tag_target.c.column_id == source.c.id,
        )
        .exists()
    )
    quoted = (
        select(literal(1))
        .where(
            source.c.table_id == s.catalog_column.c.table_id,
            source.c.id != s.catalog_column.c.id,
            func.strpos(
                s.catalog_column.c.value_notes,
                literal("codes by ") + source.c.name + literal(" — "),
            )
            > 0,
            source_tagged,
            *([source.c.id.in_(chunk)] if chunk is not None else []),
        )
        .exists()
    )
    store().query_write(
        s.catalog_column.update()
        .where(s.catalog_column.c.value_notes.is_not(None), quoted)
        .values(value_notes=None)
    )


def fetch_attributes_of_pii_columns(
    column_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    """The ColumnAttributes owned by ``PII``-tagged columns, wherever they live.

    Every tagged column, or only those among *column_ids*, whatever their
    profile holds: a vector embedded from the values outlives the catalog
    clearing them, so this is what the semantic VDB is checked against.

    Rows carry ``attribute_id``, ``table_id`` and ``database_name``.
    """
    scope = _pii_column_scope(column_ids)
    if scope is None:
        return []
    tagged, chunks = scope

    rows: list[dict[str, Any]] = []
    for chunk in chunks:
        conditions = [tagged]
        if chunk is not None:
            conditions.append(s.catalog_column.c.id.in_(chunk))
        rows.extend(
            dict(row)
            for row in store().query_read(
                select(
                    s.column__has_attribute.c.attribute_id,
                    s.catalog_table.c.id.label("table_id"),
                    s.catalog_database.c.name.label("database_name"),
                )
                .select_from(
                    s.column__has_attribute.join(
                        s.catalog_column,
                        s.catalog_column.c.id == s.column__has_attribute.c.column_id,
                    )
                    .join(
                        s.catalog_table,
                        s.catalog_table.c.id == s.catalog_column.c.table_id,
                    )
                    .join(
                        s.catalog_schema,
                        s.catalog_schema.c.id == s.catalog_table.c.schema_id,
                    )
                    .join(
                        s.catalog_database,
                        s.catalog_database.c.id == s.catalog_schema.c.database_id,
                    )
                )
                .where(*conditions)
            )
        )
    return rows


def _column_attributes_of_tagged_columns(tag_id: str) -> Select:
    """Ids of unprocessed ColumnAttributes whose column carries *tag_id*.

    ``column__has_attribute`` only: that edge says the column *is* an instance of
    the attribute. ``column__semantic_fk`` says the column merely references an
    attribute describing a column elsewhere, so a PII foreign key must not make
    the thing it points at PII.

    Joined through the Term link because an attribute with no Term is invisible
    app-wide and cannot be tagged through ``attach_tag`` either.

    ``pii_processed`` is filtered here, so an attribute handled once is never a
    candidate again -- which is what lets a person remove its tag for good.
    """
    return (
        select(s.column__has_attribute.c.attribute_id.label("id"))
        .select_from(
            s.tag_target.join(
                s.column__has_attribute,
                s.column__has_attribute.c.column_id == s.tag_target.c.column_id,
            )
            .join(
                s.column_attribute__term,
                s.column_attribute__term.c.attribute_id
                == s.column__has_attribute.c.attribute_id,
            )
            .join(
                s.column_attribute,
                s.column_attribute.c.id == s.column__has_attribute.c.attribute_id,
            )
        )
        .where(
            s.tag_target.c.tag_id == tag_id,
            s.column_attribute.c.pii_processed.is_(False),
        )
        .distinct()
    )


def _sql_attributes_of_tagged_columns(tag_id: str) -> Select:
    """Ids of unprocessed SqlAttributes whose SQL reads a column with *tag_id*.

    Reached through the statement the attribute is computed by:
    ``sql_attribute__sql`` -> ``sql_query__column`` -> the column. Term-linked
    and unprocessed only, for the reasons on
    :func:`_column_attributes_of_tagged_columns`.
    """
    return (
        select(s.sql_attribute__sql.c.attribute_id.label("id"))
        .select_from(
            s.tag_target.join(
                s.sql_query__column,
                s.sql_query__column.c.column_id == s.tag_target.c.column_id,
            )
            .join(
                s.sql_attribute__sql,
                s.sql_attribute__sql.c.sql_query_id
                == s.sql_query__column.c.sql_query_id,
            )
            .join(
                s.sql_attribute__term,
                s.sql_attribute__term.c.attribute_id
                == s.sql_attribute__sql.c.attribute_id,
            )
            .join(
                s.sql_attribute,
                s.sql_attribute.c.id == s.sql_attribute__sql.c.attribute_id,
            )
        )
        .where(
            s.tag_target.c.tag_id == tag_id,
            s.sql_attribute.c.pii_processed.is_(False),
        )
        .distinct()
    )


def tag_attributes_of_tagged_columns(tag_id: str) -> tuple[int, int]:
    """Copy *tag_id* from tagged columns onto the attributes built from them.

    Returns ``(column_attributes, sql_attributes)`` newly labelled.

    Each attribute is handled **once**. A candidate is an attribute with
    ``pii_processed`` false that is built from a column carrying *tag_id*; it is
    labelled (unless it already is) and then marked processed. It is never a
    candidate again, so a person who removes the label has overridden it for
    good -- the same rule ``catalog_column.pii_processed`` gives columns.

    An attribute built from no tagged column is left unprocessed, so it is still
    picked up if one of its columns is tagged later.

    The source of truth is the label on the column itself, not the detector's
    verdict. A column a person tagged by hand propagates exactly like one the
    detector tagged, and this does not depend on the column's own
    ``pii_processed`` -- which matters because attributes are written by
    semantic compilation, *after* the ingest that classified the column.

    Additive on ingest/compile. Taking the tag off a column is the other
    exception -- see :func:`untag_attributes_of_column` -- as is a rewritten
    SqlAttribute expression that no longer reads a tagged column
    (:func:`realign_sql_attribute_pii`).

    Labels carry no ``tagged_by`` and no ``rule_id``, which the UI reads as
    "Auto Generated". A label already on the attribute keeps its source.
    """
    applied: list[int] = []
    stored = s.tag_target.alias("stored")
    with write_transaction():
        for column, attribute, candidates in (
            (
                s.tag_target.c.column_attribute_id,
                s.column_attribute,
                _column_attributes_of_tagged_columns,
            ),
            (
                s.tag_target.c.sql_attribute_id,
                s.sql_attribute,
                _sql_attributes_of_tagged_columns,
            ),
        ):
            found = candidates(tag_id).subquery()
            rows = store().query_write(
                insert(s.tag_target)
                .from_select(
                    ["tag_id", column.name],
                    select(literal(tag_id, Text), found.c.id).where(
                        not_(
                            exists(
                                select(literal(1)).where(
                                    stored.c.tag_id == tag_id,
                                    stored.c[column.name] == found.c.id,
                                )
                            )
                        )
                    ),
                )
                .on_conflict_do_nothing()
                .returning(s.tag_target.c.id)
            )
            applied.append(len(rows))
            # The candidate set again rather than ids read back into Python: a
            # first pass over a large catalog can have more candidates than
            # psycopg's 65535 bind parameters, and an `IN` of that many
            # literals would raise -- silently, since the caller swallows a
            # propagation failure, and permanently, since nothing would then be
            # marked processed to shrink the next pass. The statement's
            # snapshot still sees every candidate unprocessed.
            store().query_write(
                attribute.update()
                .where(attribute.c.id.in_(select(found.c.id)))
                .values(pii_processed=True)
            )
    return applied[0], applied[1]


def _sql_attribute_reads_tagged_column(attr_id: str, tag_id: str) -> bool:
    """True when any SQL for *attr_id* still reads a column carrying *tag_id*."""
    return bool(
        store().query_read(
            select(s.sql_attribute__sql.c.attribute_id)
            .select_from(
                s.tag_target.join(
                    s.sql_query__column,
                    s.sql_query__column.c.column_id == s.tag_target.c.column_id,
                ).join(
                    s.sql_attribute__sql,
                    s.sql_attribute__sql.c.sql_query_id
                    == s.sql_query__column.c.sql_query_id,
                )
            )
            .where(
                s.tag_target.c.tag_id == tag_id,
                s.sql_attribute__sql.c.attribute_id == attr_id,
            )
            .limit(1)
        )
    )


def realign_sql_attribute_pii(attr_id: str, tag_id: str | None) -> bool:
    """Drop *tag_id* after an expression rewrite if the SQL no longer reads it.

    Returns True when the SQL does not read a column carrying *tag_id*: the
    label is taken off (if present) and ``pii_processed`` is cleared so a
    later tag on one of the new columns can still propagate. Returns False
    when the SQL still reads a tagged column: the label and the processed
    flag stay. *tag_id* None means there is no such tag, so no column can
    carry it.
    """
    if tag_id is not None and _sql_attribute_reads_tagged_column(attr_id, tag_id):
        return False
    with write_transaction():
        if tag_id is not None:
            detach_tag(tag_id=tag_id, kind=TARGET_SQL_ATTRIBUTE, item_id=attr_id)
        store().query_write(
            s.sql_attribute.update()
            .where(s.sql_attribute.c.id == attr_id)
            .values(pii_processed=False)
        )
    return True


def untag_attributes_of_column(column_id: str, tag_id: str) -> None:
    """Drop *tag_id* from attributes of *column_id* after the column lost it.

    Call this *after* the column's own label is gone.

    Every ColumnAttribute this column *is* (``column__has_attribute``, not a
    semantic FK) loses the label and ``pii_processed`` is cleared so a later
    tag on the column can still propagate -- unless another column that is the
    same attribute still carries *tag_id*, in which case it keeps both. SQL attributes whose query reads
    this column are realigned: the label stays if they still read another
    tagged column.

    One transaction: a later SQL realign must not leave column attributes
    already untagged if it fails. Nested :func:`write_transaction` calls
    reuse this one.
    """
    other = s.column__has_attribute.alias("other_instance")
    still_tagged = exists(
        select(literal(1))
        .select_from(
            other.join(
                s.tag_target,
                s.tag_target.c.column_id == other.c.column_id,
            )
        )
        .where(
            other.c.attribute_id == s.column__has_attribute.c.attribute_id,
            other.c.column_id != column_id,
            s.tag_target.c.tag_id == tag_id,
        )
    )
    with write_transaction():
        # Lock the attributes first, in id order, so two transactions removing
        # their columns' labels can't each see the other's label as still there
        # and both leave the attribute tagged: the second waits, then sees the
        # first's removal committed (#1176).
        store().query_read(
            select(s.column_attribute.c.id)
            .where(
                s.column_attribute.c.id.in_(
                    select(s.column__has_attribute.c.attribute_id).where(
                        s.column__has_attribute.c.column_id == column_id
                    )
                )
            )
            .order_by(s.column_attribute.c.id)
            .with_for_update()
        )
        column_attr_ids = [
            row["attribute_id"]
            for row in store().query_read(
                select(s.column__has_attribute.c.attribute_id).where(
                    s.column__has_attribute.c.column_id == column_id,
                    not_(still_tagged),
                )
            )
        ]
        sql_attr_ids = [
            row["attribute_id"]
            for row in store().query_read(
                select(s.sql_attribute__sql.c.attribute_id)
                .select_from(
                    s.sql_attribute__sql.join(
                        s.sql_query__column,
                        s.sql_query__column.c.sql_query_id
                        == s.sql_attribute__sql.c.sql_query_id,
                    )
                )
                .where(s.sql_query__column.c.column_id == column_id)
                .distinct()
            )
        ]
        if column_attr_ids:
            for attr_id in column_attr_ids:
                detach_tag(
                    tag_id=tag_id,
                    kind=TARGET_COLUMN_ATTRIBUTE,
                    item_id=attr_id,
                )
            store().query_write(
                s.column_attribute.update()
                .where(s.column_attribute.c.id.in_(column_attr_ids))
                .values(pii_processed=False)
            )
        for attr_id in sql_attr_ids:
            realign_sql_attribute_pii(attr_id, tag_id)


def untag_attributes_of_columns_being_deleted(column_ids: list[str]) -> None:
    """Drop PII from attributes before *column_ids* leave the catalog.

    Ingest deletes dropped columns (and whole tables/schemas) without going
    through the tags API. Postgres then cascades the column's own label and
    the SQL / HAS_ATTRIBUTE edges, which would leave PII on the attributes.
    Take PII off the columns first so SQL realign does not still see them as
    tagged, then reuse :func:`untag_attributes_of_column`. One transaction
    covers every detach and every untag; nested scopes reuse it.
    """
    ids = list(dict.fromkeys(column_id for column_id in column_ids if column_id))
    if not ids:
        return
    pii_tag = get_tag_by_name(PII_TAG_NAME)
    if pii_tag is None:
        return
    pii_id = str(pii_tag["id"])
    with write_transaction():
        for column_id in ids:
            detach_tag(tag_id=pii_id, kind=TARGET_COLUMN, item_id=column_id)
        for column_id in ids:
            untag_attributes_of_column(column_id, pii_id)
