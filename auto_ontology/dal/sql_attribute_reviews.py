# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare the last explicitly reviewed SQL bindings with the live catalog."""

import hashlib
from collections.abc import Iterable
from datetime import datetime
from typing import Any

import sqlglot
from sqlalchemy import (
    Select,
    Text,
    and_,
    any_,
    case,
    column,
    func,
    literal,
    null,
    or_,
    select,
    true,
    update,
)
from sqlalchemy.dialects.postgresql import ARRAY, insert
from sqlalchemy.sql.elements import ColumnElement
from sqlalchemy.sql.selectable import FromClause, Join

from auto_ontology.dal import schema as s
from auto_ontology.dal.catalog_review_lock import (
    CatalogReviewConflict,
    exempt_review_from_pending_key_check,
)
from auto_ontology.dal.session import store

_IDS = ARRAY(Text)

_review = s.sql_attribute_review
_attribute = s.sql_attribute
_table = s.catalog_table
_schema = s.catalog_schema
_column = s.catalog_column
_table_source = _table.join(_schema, _schema.c.id == _table.c.schema_id)


def expression_hash(sql: str) -> str:
    """Identify a statement regardless of layout, keyword case and comments.

    Identifiers and literals keep their case: a match blocks a query, so two
    statements that could mean different things must not collide. The generic
    parser is deliberate — sources rarely record a dialect, and approval and the
    agent's check must hash alike. SQL it cannot parse falls back to collapsed
    whitespace.
    """
    text = sql.strip().rstrip(";").strip()
    try:
        text = sqlglot.parse_one(text).sql(comments=False)
    except sqlglot.errors.SqlglotError:
        text = " ".join(text.split())
    return hashlib.sha256(text.encode()).hexdigest()


def review_sources(attr_id: str, expression: str) -> list[tuple[str, str | None]]:
    """The saved statement's candidate sources, not the owning Term's source.

    Re-reviewing the statement the last review recorded keeps that review's
    source, matched by name because a re-ingested source gets a new id; an
    empty result means that source is gone. Otherwise the candidates come from
    the statement's table links, or, when a reset cascaded those away, from the
    last review's source. Statements are shared by text across sources, so the
    links can belong to another source too: after a reset of this one they
    would be the only links left, which is why they lose to the recorded review.
    """
    link = s.sql_attribute__sql
    query = s.sql_query
    query_table = s.sql_query__table
    database = s.catalog_database
    reviewed = store().query_read(
        select(database.c.name, database.c.dialect)
        .select_from(
            _review.outerjoin(database, database.c.name == _review.c.database_name)
        )
        .where(_review.c.attribute_id == attr_id, _review.c.expression == expression)
    )
    if reviewed:
        return [(r["name"], r["dialect"]) for r in reviewed if r["name"] is not None]
    rows = store().query_read(
        select(database.c.name, database.c.dialect)
        .select_from(
            link.join(query, query.c.id == link.c.sql_query_id)
            .join(query_table, query_table.c.sql_query_id == query.c.id)
            .join(_table_source, _table.c.id == query_table.c.table_id)
            .join(database, database.c.id == _schema.c.database_id)
        )
        .where(link.c.attribute_id == attr_id, query.c.sql_full_query == expression)
        .distinct()
    )
    if not rows:
        rows = store().query_read(
            select(database.c.name, database.c.dialect)
            .select_from(
                _review.join(database, database.c.name == _review.c.database_name)
            )
            .where(_review.c.attribute_id == attr_id)
        )
    return sorted((row["name"], row["dialect"]) for row in rows)


def lock_review_target(attr_id: str) -> dict[str, Any] | None:
    """Serialize a review with expression edits on the same attribute.

    Returns the locked row's ``expression``, or None when the attribute is gone.
    """
    rows = store().query_read(
        select(_attribute.c.expression)
        .where(_attribute.c.id == attr_id)
        .with_for_update()
    )
    return rows[0] if rows else None


def review_exists(attr_id: str) -> bool:
    """Whether *attr_id* has a review; read under :func:`lock_review_target`."""
    rows = store().query_read(
        select(literal(1)).where(_review.c.attribute_id == attr_id)
    )
    return bool(rows)


def record_review(
    attr_id: str,
    expression: str,
    table_ids: list[str],
    column_ids: list[str],
    *,
    locked_source: str | None = None,
) -> None:
    """Save the parser's physical bindings in the same transaction as approval.

    Every referenced table gets a binding, even for queries such as COUNT(*)
    that can read a table without naming a column.
    """
    database = s.catalog_database
    tables = store().query_read(
        select(
            _schema.c.database_id,
            database.c.name.label("database_name"),
            _schema.c.id.label("schema_id"),
            _table.c.id.label("table_id"),
            _table.c.name.label("table_name"),
        )
        .select_from(
            _table_source.join(database, database.c.id == _schema.c.database_id)
        )
        .where(_table.c.id.in_(table_ids))
    )
    columns = store().query_read(
        select(
            _column.c.table_id,
            _column.c.id.label("column_id"),
            _column.c.name.label("column_name"),
            _column.c.data_type,
        ).where(_column.c.id.in_(column_ids))
    )
    sources = {(row["database_id"], row["database_name"]) for row in tables}
    if (
        len(sources) != 1
        or len(tables) != len(set(table_ids))
        or len(columns) != len(set(column_ids))
        or any(row["table_id"] not in table_ids for row in columns)
    ):
        raise ValueError("Could not capture SQL bindings from one catalog source")
    database_id, database_name = sources.pop()
    if locked_source is not None and database_name != locked_source:
        raise CatalogReviewConflict(
            "The SQL's catalog source changed while it was being reviewed. "
            "Retry certification."
        )
    by_table = {
        row["table_id"]: {
            k: v for k, v in row.items() if k not in {"database_id", "database_name"}
        }
        for row in tables
    }
    bindings = list(by_table.values()) + [
        {**by_table[row["table_id"]], **row} for row in columns
    ]
    statement = insert(_review).values(
        attribute_id=attr_id,
        database_id=database_id,
        database_name=database_name,
        expression=expression,
        expression_hash=expression_hash(expression),
        bindings=bindings,
        reviewed_at=func.clock_timestamp(),
    )
    store().query_write(
        statement.on_conflict_do_update(
            index_elements=[_review.c.attribute_id],
            set_={
                "database_id": statement.excluded.database_id,
                "database_name": statement.excluded.database_name,
                "expression": statement.excluded.expression,
                "expression_hash": statement.excluded.expression_hash,
                "bindings": statement.excluded.bindings,
                "incompatible": False,
                "reviewed_at": statement.excluded.reviewed_at,
            },
        )
    )
    if locked_source is not None:
        exempt_review_from_pending_key_check([locked_source], "sql_attributes", attr_id)


def type_family(data_type: ColumnElement[str]) -> ColumnElement[str]:
    """A connector's type name without the spelling a driver upgrade can change.

    Drops case, whitespace, ClickHouse's ``Nullable``/``LowCardinality``
    wrappers and numeric parameters (``varchar(255)``, ``decimal(10,2)``), so
    only a different base type counts as a retype. Element types, as in
    ``Array(Int32)``, are kept. Applied at comparison time, so stored
    bindings keep the raw name.
    """
    text = func.regexp_replace(func.lower(data_type), r"\s+", "", "g")
    text = func.regexp_replace(text, r"(nullable|lowcardinality)\(", "", "g")
    text = func.regexp_replace(text, r"\([0-9,]*\)", "", "g")
    return func.regexp_replace(text, r"[()]", "", "g")


def _drifted_bindings(*, detail: bool = False) -> Select:
    """Bindings of the correlated review that no longer match the catalog.

    With *detail*, a single row aggregates what changed (NULL when nothing did).
    """
    binding = (
        func.jsonb_to_recordset(_review.c.bindings)
        .table_valued(
            column("schema_id", Text),
            column("table_id", Text),
            column("table_name", Text),
            column("column_id", Text),
            column("column_name", Text),
            column("data_type", Text),
        )
        .render_derived(with_types=True)
    )
    live = binding.outerjoin(_table_source, _table.c.id == binding.c.table_id)
    live = live.outerjoin(_column, _column.c.id == binding.c.column_id)
    retyped = type_family(_column.c.data_type).is_distinct_from(
        type_family(binding.c.data_type)
    )
    found = {
        "table_id": binding.c.table_id,
        "table_name": binding.c.table_name,
        "column_name": binding.c.column_name,
        "data_type": binding.c.data_type,
        "live_table": _table.c.id,
        "live_column": _column.c.id,
        "live_column_table": _column.c.table_id,
        "live_column_name": _column.c.name,
        "live_data_type": _column.c.data_type,
        "retyped": retyped,
    }
    pairs = [part for key, value in found.items() for part in (key, value)]
    projection = (
        func.jsonb_agg(func.jsonb_build_object(*pairs)) if detail else literal(1)
    )
    return (
        select(projection)
        .select_from(live)
        .where(
            or_(
                _schema.c.database_id.is_distinct_from(_review.c.database_id),
                _table.c.schema_id.is_distinct_from(binding.c.schema_id),
                _table.c.name.is_distinct_from(binding.c.table_name),
                and_(
                    binding.c.column_id.is_not(None),
                    or_(
                        _column.c.id.is_(None),
                        _column.c.table_id.is_distinct_from(binding.c.table_id),
                        _column.c.name.is_distinct_from(binding.c.column_name),
                        retyped,
                    ),
                ),
            )
        )
        .correlate(_review)
    )


def _binding_drift() -> ColumnElement[bool]:
    return _drifted_bindings().exists()


def incompatible_review() -> ColumnElement[bool]:
    """Read the recorded flag only; the per-binding drift check is too costly per row.

    The catalog changes only through a refresh (:func:`mark_incompatible_reviews`)
    or a source reset (:func:`mark_reviews_of_deleted_sources`), and both
    record the flag. The flag covers the reviewed statement only: once the
    definition's SQL is edited it is pending review, while the flagged row
    keeps :func:`incompatible_reviewed_sql` refusing copies of the old SQL.
    """
    return (
        select(1)
        .where(
            _review.c.attribute_id == _attribute.c.id,
            _review.c.incompatible,
            _review.c.expression == _attribute.c.expression,
        )
        .correlate(_attribute)
        .exists()
    )


def with_review(source: FromClause) -> Join:
    """Attach each attribute's last review to a FROM clause holding ``sql_attribute``.

    Keyed by attribute, so the join never multiplies rows. Required by
    :func:`review_status` and :func:`effective_certified`.
    """
    return source.outerjoin(_review, _review.c.attribute_id == _attribute.c.id)


def review_status() -> ColumnElement[str]:
    """Needs :func:`with_review` in the statement's FROM clause.

    A definition nobody certifies is pending whatever its last review says;
    the review is kept, so :func:`incompatible_reviewed_sql` still refuses
    copies of stale SQL.
    """
    return case(
        (~_attribute.c.certified, "pending"),
        (
            and_(
                _review.c.incompatible, _review.c.expression == _attribute.c.expression
            ),
            "incompatible",
        ),
        (_review.c.attribute_id.is_(None), "untracked"),
        (_review.c.expression.is_distinct_from(_attribute.c.expression), "pending"),
        else_="current",
    )


CERTIFIED_STATUSES = frozenset({"current", "untracked"})


def effective_certified() -> ColumnElement[bool]:
    """Leave legacy flags alone; tracked definitions must still match their review.

    Same result as ``review_status() IN CERTIFIED_STATUSES``. Needs
    :func:`with_review` in the statement's FROM clause.
    """
    return and_(
        _attribute.c.certified.is_(True),
        or_(
            _review.c.attribute_id.is_(None),
            and_(
                _review.c.expression == _attribute.c.expression,
                ~_review.c.incompatible,
            ),
        ),
    )


def _untracked_certified(database: ColumnElement[bool]) -> list[dict[str, Any]]:
    """Certified SQL with no review whose statement reads a table of *database*.

    Rows carry ``id``, ``expression``, ``database_id`` and ``database_name``;
    an attribute whose SQL reads two sources gets a row for each.
    """
    link = s.sql_attribute__sql
    query_table = s.sql_query__table
    db = s.catalog_database
    return store().query_read(
        select(
            _attribute.c.id,
            _attribute.c.expression,
            db.c.id.label("database_id"),
            db.c.name.label("database_name"),
        )
        .select_from(
            _attribute.join(link, link.c.attribute_id == _attribute.c.id)
            .join(query_table, query_table.c.sql_query_id == link.c.sql_query_id)
            .join(_table_source, _table.c.id == query_table.c.table_id)
            .join(db, db.c.id == _schema.c.database_id)
        )
        .where(
            database,
            _attribute.c.certified.is_(True),
            _attribute.c.expression.is_not(None),
            ~select(1).where(_review.c.attribute_id == _attribute.c.id).exists(),
        )
        .distinct()
        .order_by(_attribute.c.id, db.c.name)
    )


def untracked_certified(database_name: str) -> list[dict[str, Any]]:
    """Certified SQL of *database_name* that predates review tracking."""
    return _untracked_certified(s.catalog_database.c.name == database_name)


def untracked_certified_by_id(
    attribute_ids: list[str], database_name: str
) -> list[dict[str, Any]]:
    """Rows as :func:`untracked_certified` returns, for *attribute_ids* in *database_name*.

    Found by id rather than through the statement's table links, which a
    refresh that drops a table cascades away. Attributes reviewed meanwhile,
    no longer certified, or of a source by that name that is gone are left out.
    """
    if not attribute_ids:
        return []
    db = s.catalog_database
    return store().query_read(
        select(
            _attribute.c.id,
            _attribute.c.expression,
            db.c.id.label("database_id"),
            db.c.name.label("database_name"),
        )
        .select_from(_attribute.join(db, db.c.name == database_name))
        .where(
            _attribute.c.id.in_(attribute_ids),
            _attribute.c.certified.is_(True),
            _attribute.c.expression.is_not(None),
            ~select(1).where(_review.c.attribute_id == _attribute.c.id).exists(),
        )
        .order_by(_attribute.c.id)
    )


def record_unreviewable(
    attr_id: str, expression: str, database_id: str, database_name: str
) -> bool:
    """Flag certified SQL whose bindings could not be captured.

    Its statement no longer validates against its source, so it has no
    bindings to record; it is incompatible as it stands. Leaves a review that
    appeared meanwhile alone. Returns whether a flag was written.
    """
    rows = store().query_write(
        insert(_review)
        .values(
            attribute_id=attr_id,
            database_id=database_id,
            database_name=database_name,
            expression=expression,
            expression_hash=expression_hash(expression),
            bindings=[],
            incompatible=True,
        )
        .on_conflict_do_nothing(index_elements=[_review.c.attribute_id])
        .returning(_review.c.attribute_id)
    )
    return bool(rows)


def flag_untracked_of_sources(database_name: str | None) -> list[str]:
    """Before a reset, flag certified SQL of the source that has no review yet.

    A reset cascades away the statement links that tie such SQL to its source,
    after which nothing could find it to review. Every source when
    *database_name* is ``None``. Returns the attribute ids flagged.
    """
    database = (
        true() if database_name is None else s.catalog_database.c.name == database_name
    )
    flagged = []
    for row in _untracked_certified(database):
        if record_unreviewable(
            row["id"], row["expression"], row["database_id"], row["database_name"]
        ):
            flagged.append(row["id"])
    return flagged


def mark_reviews_of_deleted_sources(database_ids: list[str]) -> None:
    """Flag reviews whose source was reset.

    A re-ingested source gets a new id, so a refresh would never reach them.
    """
    if database_ids:
        store().query_write(
            update(_review)
            .where(_review.c.database_id.in_(database_ids), ~_review.c.incompatible)
            .values(incompatible=True)
        )


def mark_incompatible_reviews(database_name: str) -> list[str]:
    """Record newly incompatible reviews after a successful source refresh.

    Scoped by name, so a review left from before a reset is caught here too
    (its source id no longer matches) if the reset could not flag it.
    """
    rows = store().query_write(
        update(_review)
        .where(
            _review.c.database_name == database_name,
            ~_review.c.incompatible,
            _binding_drift(),
        )
        .values(incompatible=True)
        .returning(_review.c.attribute_id)
    )
    return [row["attribute_id"] for row in rows]


def mark_reviews_reading_keys(
    database_name: str,
    table_ids: list[str],
    column_ids: list[str],
    *,
    excluded_review_ids: Iterable[str] = (),
    reviewed_before: datetime | None = None,
) -> list[str]:
    """Flag reviews whose SQL reads *table_ids* or *column_ids*, whose keys changed.

    Their bindings still match the catalog, so :func:`mark_incompatible_reviews`
    keeps them, but the grain or join the SQL was reviewed against is gone. The
    ids are bound as two arrays, so their number is not limited by bind
    parameters. Explicit certifications made after publication are exempt;
    the timestamp cutoff is only for legacy checkpoints. Returns the ids flagged.
    """
    if not table_ids and not column_ids:
        return []
    binding = (
        func.jsonb_to_recordset(_review.c.bindings)
        .table_valued(column("table_id", Text), column("column_id", Text))
        .render_derived(with_types=True)
    )
    reads = (
        select(1)
        .select_from(binding)
        .where(
            or_(
                binding.c.table_id == any_(literal(sorted(set(table_ids)), _IDS)),
                binding.c.column_id == any_(literal(sorted(set(column_ids)), _IDS)),
            )
        )
        .correlate(_review)
        .exists()
    )
    scope = [_review.c.database_name == database_name, ~_review.c.incompatible]
    if excluded := sorted(set(excluded_review_ids)):
        scope.append(~(_review.c.attribute_id == any_(literal(excluded, _IDS))))
    if reviewed_before is not None:
        scope.append(_review.c.reviewed_at <= reviewed_before)
    rows = store().query_write(
        update(_review)
        .where(*scope, reads)
        .values(incompatible=True)
        .returning(_review.c.attribute_id)
    )
    return [row["attribute_id"] for row in rows]


def _describe_drift(binding: dict[str, Any]) -> str:
    table = binding["table_name"]
    column_name = binding.get("column_name")
    if binding["live_table"] is None:
        return f"table {table} is no longer in the catalog"
    if column_name is None:
        return f"table {table} moved or was renamed"
    if (
        binding["live_column"] is None
        or binding["live_column_table"] != binding["table_id"]
    ):
        return f"column {table}.{column_name} is no longer in the catalog"
    if binding["live_column_name"] != column_name:
        return (
            f"column {table}.{column_name} was renamed to {binding['live_column_name']}"
        )
    if binding["retyped"]:
        return (
            f"column {table}.{column_name} changed type from "
            f"{binding['data_type']} to {binding['live_data_type']}"
        )
    return f"table {table} moved or was renamed"


def incompatible_reviewed_sql(database_name: str, sql: str) -> list[str]:
    """Explain why a copy of stale saved SQL is refused, even from an older turn.

    A copy is the same statement up to :func:`expression_hash`. Matched on the
    source's name, so reviews from before a reset of that source still count.
    A reset source comes back with new catalog ids, so its bindings, matched
    by id, would all read as dropped; such a review gets a neutral reason.
    Returns one problem per matching saved definition; empty when none match.
    """
    source_reset = ~(
        select(1).where(s.catalog_database.c.id == _review.c.database_id).exists()
    )
    drift = _drifted_bindings(detail=True).scalar_subquery()
    rows = store().query_read(
        select(
            _attribute.c.name,
            case((source_reset, null()), else_=drift).label("drift"),
            source_reset.label("reset"),
        )
        .select_from(
            _review.join(_attribute, _attribute.c.id == _review.c.attribute_id)
        )
        .where(
            _review.c.database_name == database_name,
            _review.c.expression_hash == expression_hash(sql),
            _review.c.incompatible,
        )
        .order_by(_attribute.c.name)
    )
    problems = []
    for row in rows:
        if row["reset"]:
            problems.append(
                f"This SQL repeats the saved definition {row['name']!r}, whose "
                "source was reset; the definition has not been reviewed since. "
                "Check it against the tables and columns shown in the current "
                "catalog."
            )
            continue
        changes = sorted({_describe_drift(b) for b in row["drift"] or []})
        reason = (
            "; ".join(changes)
            if changes
            else "a source refresh flagged it and it has not been reviewed since"
        )
        problems.append(
            f"This SQL repeats the saved definition {row['name']!r}, which is "
            f"incompatible with the current source schema ({reason}). Rewrite it "
            "against the tables and columns shown in the current catalog."
        )
    return problems
