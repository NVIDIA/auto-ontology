# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Catalog reads and writes: databases, schemas, tables, columns.

The functions at the bottom of the file reach the semantic tier — terms and
attributes — and their joins are where the interesting cases live.

Two shapes recur and are easy to break:

* **A database with no schemas, or a schema with no tables, does not appear.**
  These are inner joins, so an empty database is invisible rather than
  present-with-zero. Callers treat absence as "nothing here".
* **Zone scoping filters the counted rows, not just the returned ones**, so a
  scoped user sees a schema count covering only the tables they can see.
"""

from __future__ import annotations

import logging
from typing import Any, Sequence

import pandas as pd
from sqlalchemy import (
    ColumnElement,
    Text,
    and_,
    any_,
    case,
    column,
    distinct,
    func,
    literal,
    or_,
    select,
    update,
)
from sqlalchemy import values as sa_values

from auto_ontology.dal import schema as s
from auto_ontology.dal.session import store, write_transaction
from auto_ontology.dal.sql_fragments import (
    column_attribute_certified_expr,
    column_attribute_description_expr,
    column_description_expr,
    table_description_certified_expr,
    table_description_expr,
)
from auto_ontology.dal.supplements import fetch_notes_for_tables
from auto_ontology.dal.tags import (
    PII_TAG_NAME,
    TARGET_COLUMN,
    TARGET_SCHEMA,
    TARGET_TABLE,
    fetch_tags_map,
)
from auto_ontology.dal.users import resolve_accessible_catalog_ids
from auto_ontology.semantic.constants import SQL_ATTR_SOURCE_BRIDGE
from auto_ontology.utils.sample_values import (
    dump_sample_values,
    parse_sample_values,
    stringify_sample_values,
)

logger = logging.getLogger(__name__)

#: Labels ``fetch_node_properties_by_id`` will look up, and their tables.
_NODE_TABLES = {
    "Database": s.catalog_database,
    "Schema": s.catalog_schema,
    "Table": s.catalog_table,
    "Column": s.catalog_column,
}

# Refresh ownership is internal to profiling. A catalog edit cannot replace it.
_NODE_PROPERTIES = {
    label: tuple(
        c for c in table.c if c is not s.catalog_table.c.profiled_key_refresh_id
    )
    for label, table in _NODE_TABLES.items()
}


def _catalog_join():
    """Column → Table → Schema → Database."""
    return (
        s.catalog_column.join(
            s.catalog_table, s.catalog_column.c.table_id == s.catalog_table.c.id
        )
        .join(s.catalog_schema, s.catalog_table.c.schema_id == s.catalog_schema.c.id)
        .join(
            s.catalog_database,
            s.catalog_schema.c.database_id == s.catalog_database.c.id,
        )
    )


def _table_join():
    """Table → Schema → Database."""
    return s.catalog_table.join(
        s.catalog_schema, s.catalog_table.c.schema_id == s.catalog_schema.c.id
    ).join(
        s.catalog_database, s.catalog_schema.c.database_id == s.catalog_database.c.id
    )


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------


def fetch_databases(zone_ids: list[str] | None = None) -> list[dict[str, Any]]:
    """Databases with a schema count. ``schemas`` is empty — the tree is lazy."""
    scoped = resolve_accessible_catalog_ids(zone_ids)

    statement = (
        select(
            s.catalog_database.c.id,
            s.catalog_database.c.name,
            s.catalog_database.c.owner_id,
            s.catalog_database.c.dialect,
            s.catalog_database.c.created,
            s.catalog_database.c.pulled,
            func.count(s.catalog_schema.c.id).label("schema_count"),
        )
        .select_from(
            s.catalog_database.join(
                s.catalog_schema,
                s.catalog_schema.c.database_id == s.catalog_database.c.id,
            )
        )
        .group_by(
            s.catalog_database.c.id,
            s.catalog_database.c.name,
            s.catalog_database.c.owner_id,
            s.catalog_database.c.dialect,
            s.catalog_database.c.created,
            s.catalog_database.c.pulled,
        )
        .order_by(s.catalog_database.c.name)
    )
    if scoped is not None:
        statement = statement.where(
            and_(
                s.catalog_database.c.id.in_(list(scoped["db_ids"])),
                s.catalog_schema.c.id.in_(list(scoped["schema_ids"])),
            )
        )

    return [
        {
            "id": r["id"],
            "name": r["name"],
            # Nothing writes a database description, so this is always None.
            # Kept in the shape because callers read the key.
            "description": None,
            "owner_id": r["owner_id"],
            "dialect": r["dialect"],
            "created": r["created"],
            "pulled": r["pulled"],
            "num_of_schemas": int(r["schema_count"]),
            "schemas": [],
        }
        for r in store().query_read(statement)
    ]


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


def fetch_schemas_for_database(
    db_id: str,
    zone_ids: list[str] | None = None,
) -> dict[str, Any] | None:
    """``{schemas_count, schemas}`` for a database, or ``None`` if it has none.

    ``None`` rather than an empty result: the join requires at least one table,
    so a database with no tables produces no rows at all and the caller treats
    that as absent.
    """
    scoped = resolve_accessible_catalog_ids(zone_ids)

    statement = (
        select(
            s.catalog_schema.c.id,
            s.catalog_schema.c.name.label("schema_name"),
            s.catalog_schema.c.owner_id,
            s.catalog_schema.c.description,
            s.catalog_schema.c.created,
            func.count(s.catalog_table.c.id).label("tables_count"),
        )
        .select_from(
            s.catalog_schema.join(
                s.catalog_table, s.catalog_table.c.schema_id == s.catalog_schema.c.id
            )
        )
        .where(s.catalog_schema.c.database_id == db_id)
        .group_by(
            s.catalog_schema.c.id,
            s.catalog_schema.c.name,
            s.catalog_schema.c.owner_id,
            s.catalog_schema.c.description,
            s.catalog_schema.c.created,
        )
        .order_by(s.catalog_schema.c.name)
    )
    if scoped is not None:
        statement = statement.where(
            and_(
                s.catalog_schema.c.id.in_(list(scoped["schema_ids"])),
                s.catalog_table.c.id.in_(list(scoped["table_ids"])),
            )
        )

    rows = store().query_read(statement)
    if not rows:
        return None
    tags = fetch_tags_map(TARGET_SCHEMA, [r["id"] for r in rows])
    return {
        "schemas_count": len(rows),
        "schemas": [
            {
                "id": r["id"],
                "schema_name": r["schema_name"],
                "description": r["description"],
                "owner_id": r["owner_id"],
                "created": r["created"],
                "tables_count": int(r["tables_count"]),
                "tags": tags.get(r["id"], []),
            }
            for r in rows
        ],
    }


def fetch_all_schema_ids() -> list[str]:
    return [r["id"] for r in store().query_read(select(s.catalog_schema.c.id))]


def fetch_schema_ids_for_database(database_name: str) -> list[str]:
    """Scopes a catalog build to one database.

    Without it, schema-name collisions — several SQLite databases all calling
    theirs ``main`` — overwrite each other in the assembled schema map.
    """
    return [
        r["id"]
        for r in store().query_read(
            select(s.catalog_schema.c.id)
            .select_from(
                s.catalog_schema.join(
                    s.catalog_database,
                    s.catalog_schema.c.database_id == s.catalog_database.c.id,
                )
            )
            .where(s.catalog_database.c.name == database_name)
        )
    ]


def fetch_schemas_by_ids(
    relevant_schemas_ids: list | None = None,
) -> list[dict[str, str]]:
    """Flat column rows for the catalog map SQL validation is built from.

    An empty or absent id list means *every* schema, not none. Reading it the
    other way would leave every query unresolvable rather than raising.
    """
    schema_ids = relevant_schemas_ids or []

    statement = select(
        s.catalog_column.c.name.label("column_name"),
        s.catalog_column.c.id.label("column_id"),
        s.catalog_table.c.name.label("table_name"),
        s.catalog_table.c.id.label("table_id"),
        s.catalog_database.c.name.label("database_name"),
        s.catalog_schema.c.name.label("table_schema"),
        s.catalog_column.c.data_type,
    ).select_from(_catalog_join())

    if schema_ids:
        statement = statement.where(s.catalog_schema.c.id.in_(list(schema_ids)))

    return [dict(r) for r in store().query_read(statement)]


# ---------------------------------------------------------------------------
# Table
# ---------------------------------------------------------------------------


def _table_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": row["id"],
        "name": row["name"],
        "schema_name": row["schema_name"],
        "description": row["description"],
        "pk": row["pk"],
    }


def _table_select():
    return select(
        s.catalog_table.c.id,
        s.catalog_table.c.name,
        s.catalog_schema.c.name.label("schema_name"),
        s.catalog_table.c.description,
        s.catalog_table.c.pk,
    ).select_from(
        s.catalog_table.join(
            s.catalog_schema, s.catalog_table.c.schema_id == s.catalog_schema.c.id
        )
    )


def fetch_sorted_tables() -> list[dict[str, Any]]:
    """Every table, busiest first.

    ``name`` breaks ties. Nearly every table has a query count of zero, so
    ordering by count alone would return rows in whatever order the store felt
    like, differing between calls — a function whose name promises an order has
    to impose a total one.
    """
    query_count = (
        select(func.count(s.sql_query__table.c.sql_query_id))
        .where(s.sql_query__table.c.table_id == s.catalog_table.c.id)
        .scalar_subquery()
        .label("query_count")
    )
    rows = store().query_read(
        select(
            s.catalog_table.c.id,
            s.catalog_table.c.name,
            s.catalog_schema.c.name.label("schema_name"),
            s.catalog_table.c.description,
            s.catalog_table.c.pk,
            query_count,
        )
        .select_from(
            s.catalog_table.join(
                s.catalog_schema, s.catalog_table.c.schema_id == s.catalog_schema.c.id
            )
        )
        .order_by(query_count.desc(), s.catalog_table.c.name)
    )
    return [
        {
            "id": r["id"],
            "name": r["name"],
            "schema_name": r["schema_name"],
            "description": r["description"] or "",
            "query_count": int(r["query_count"] or 0),
            "pk": r["pk"] or [],
        }
        for r in rows
    ]


def fetch_table_by_id(table_id: str) -> dict[str, Any] | None:
    rows = store().query_read(_table_select().where(s.catalog_table.c.id == table_id))
    return _table_row(rows[0]) if rows else None


def fetch_table_by_name(name: str) -> dict[str, Any] | None:
    """The first table of that name, in *any* schema or database.

    Ambiguous by construction: a name is not unique across schemas or
    databases. Ordered by id so repeated calls agree with each other — which row
    wins is still arbitrary, but it is the same arbitrary row each time.
    """
    rows = store().query_read(
        _table_select()
        .where(s.catalog_table.c.name == name)
        .order_by(s.catalog_table.c.id)
        .limit(1)
    )
    return _table_row(rows[0]) if rows else None


def fetch_join_neighbors(table_id: str) -> list[dict[str, Any]]:
    """Tables joined to this one, in either direction.

    A join is undirected, so both ends count — hence the union of the two
    columns rather than a single direction.
    """
    other = s.catalog_table.alias("other")
    outgoing = (
        select(other.c.id, other.c.name, other.c.description)
        .select_from(
            s.table__join.join(other, other.c.id == s.table__join.c.target_table_id)
        )
        .where(s.table__join.c.source_table_id == table_id)
    )
    incoming = (
        select(other.c.id, other.c.name, other.c.description)
        .select_from(
            s.table__join.join(other, other.c.id == s.table__join.c.source_table_id)
        )
        .where(s.table__join.c.target_table_id == table_id)
    )
    return [dict(r) for r in store().query_read(outgoing.union(incoming))]


def fetch_join_edges() -> list[dict[str, Any]]:
    source = s.catalog_table.alias("source_table")
    target = s.catalog_table.alias("target_table")
    return [
        dict(r)
        for r in store().query_read(
            select(
                source.c.name.label("source_table"),
                source.c.id.label("source_table_id"),
                target.c.name.label("target_table"),
                target.c.id.label("target_table_id"),
                s.table__join.c.join_columns,
            ).select_from(
                s.table__join.join(
                    source, source.c.id == s.table__join.c.source_table_id
                ).join(target, target.c.id == s.table__join.c.target_table_id)
            )
        )
    ]


# ---------------------------------------------------------------------------
# Column
# ---------------------------------------------------------------------------


def count_columns_for_table(table_id: str) -> int:
    rows = store().query_read(
        select(func.count(s.catalog_column.c.id).label("total")).where(
            s.catalog_column.c.table_id == table_id
        )
    )
    return int(rows[0]["total"]) if rows else 0


def fetch_parent_table_id_for_column(column_id: str) -> str | None:
    rows = store().query_read(
        select(s.catalog_column.c.table_id).where(s.catalog_column.c.id == column_id)
    )
    return rows[0]["table_id"] if rows else None


def fetch_col_table_contexts(col_ids: list[str]) -> dict[str, dict[str, str]]:
    """Column id → its database/schema/table identity (ids + names).

    Ids come back alongside names so a caller that needs to let a client expand
    a Table/Column further (e.g. :func:`auto_ontology.dal.terms.find_term_link_path`'s
    catalog enrichment) can reuse this instead of re-running the same
    database→schema→table→column join itself; a caller that only wants display
    text (e.g. :func:`auto_ontology.dal.attributes.find_join_path`) ignores the extra keys.

    Returns ``{}`` on failure rather than raising: callers use this to decorate
    results, and losing the decoration beats losing the result.
    """
    if not col_ids:
        return {}
    try:
        rows = store().query_read(
            select(
                s.catalog_column.c.id.label("col_id"),
                s.catalog_table.c.id.label("table_id"),
                s.catalog_table.c.name.label("table_name"),
                s.catalog_schema.c.id.label("schema_id"),
                s.catalog_schema.c.name.label("schema_name"),
                s.catalog_database.c.id.label("database_id"),
                s.catalog_database.c.name.label("database_name"),
            )
            .select_from(_catalog_join())
            .where(s.catalog_column.c.id.in_(list(col_ids)))
        )
    except Exception:
        logger.warning("fetch_col_table_contexts: query failed", exc_info=True)
        return {}

    return {
        r["col_id"]: {
            "table_id": r.get("table_id") or "",
            "table_name": r.get("table_name") or "",
            "schema_id": r.get("schema_id") or "",
            "schema_name": r.get("schema_name") or "",
            "database_id": r.get("database_id") or "",
            "database_name": r.get("database_name") or "",
        }
        for r in rows
        if r.get("col_id")
    }


def _set_column_property(table_id: str, values: dict[str, Any], column: str) -> None:
    """Set one property across several of a table's columns, in one statement.

    ``CASE name WHEN 'a' THEN … END`` rather than a statement per column — a
    table can have hundreds of them.
    """
    if not values:
        return

    target = s.catalog_column.c[column]
    store().query_write(
        update(s.catalog_column)
        .where(
            and_(
                s.catalog_column.c.table_id == table_id,
                s.catalog_column.c.name.in_(list(values)),
            )
        )
        .values(
            **{
                column: case(
                    {
                        name: literal(value, target.type)
                        for name, value in values.items()
                    },
                    value=s.catalog_column.c.name,
                    else_=target,
                )
            }
        )
    )


def store_column_sample_values(table_id: str, samples: dict[str, list]) -> None:
    """Write sample values, JSON-encoded, onto a table's columns.

    The values keep the type profiling reported, so a numeric column persists
    as ``[10, 20, 30]`` and readers can tell it from a text column holding
    ``["10", "20", "30"]``. Callers that want display text render it on read,
    through ``stringify_sample_values``.

    A column whose samples are all null is left alone rather than written as an
    empty list — see ``dump_sample_values``.
    """
    if not samples:
        return
    encoded = {
        name: dumped
        for name, values in samples.items()
        if (dumped := dump_sample_values(values)) is not None
    }
    _set_column_property(table_id, encoded, "sample_values")


#: What ``sample_values`` holds for a column profiling proved to have no value.
#: An empty list reads as "this column has no values", where NULL only says it
#: was not profiled (see ``dump_sample_values``, which never writes it).
EMPTY_COLUMN_MARK = "[]"
#: What an unproven column must not keep: the mark, and the list of JSON nulls
#: older versions could store, which decodes to an empty list too.
_READS_AS_EMPTY = (EMPTY_COLUMN_MARK, "[null]")


def _stored_sample_values(raw: str | None) -> list[Any] | None:
    """A column's stored ``sample_values``, with the empty list kept for the mark only.

    ``parse_sample_values`` drops JSON nulls, so a stored ``[null]`` decodes to
    ``[]`` as well, and an empty list is what a reader takes as proof that the
    column holds no value. Only :data:`EMPTY_COLUMN_MARK` is that proof; any
    other text that decodes to nothing says the column was not profiled.
    """
    values = parse_sample_values(raw)
    if values == [] and raw != EMPTY_COLUMN_MARK:
        return None
    return values


def store_empty_column_marks(
    table_id: str, empty: Sequence[str], unproven: Sequence[str]
) -> None:
    """Record which of a table's columns hold no value.

    Each of *empty* gets :data:`EMPTY_COLUMN_MARK` as its ``sample_values``. A
    mark is valid only while the latest compilation proves it, so each of
    *unproven* loses one an earlier compilation left, or a list of JSON nulls;
    its other sample values stay as they are. A column named in neither is left
    alone. The marks and the clearing are written in one transaction, so a
    failure cannot leave the new marks beside the old ones.
    """
    names = list(unproven)
    if not empty and not names:
        return
    with write_transaction():
        _set_column_property(
            table_id, dict.fromkeys(empty, EMPTY_COLUMN_MARK), "sample_values"
        )
        if not names:
            return
        store().query_write(
            update(s.catalog_column)
            .where(
                s.catalog_column.c.table_id == table_id,
                s.catalog_column.c.name.in_(names),
                s.catalog_column.c.sample_values.in_(_READS_AS_EMPTY),
            )
            .values(sample_values=None)
        )


#: The ``catalog_column`` fields profiling derives from a column's values.
VALUE_PROFILE_COLUMNS = (
    "sample_values",
    "sample_values_complete",
    "distinct_values",
    "is_unique",
    "distinct_ratio",
    "format",
    "value_notes",
)


def store_column_value_notes(table_id: str, notes: dict[str, str | None]) -> None:
    """Write each column's value notes; None clears a note an earlier compile left."""
    _set_column_property(table_id, notes, "value_notes")


def clear_column_values(table_id: str, column_names: Sequence[str]) -> None:
    """Null everything profiling derived from the values of columns.

    That is every field in :data:`VALUE_PROFILE_COLUMNS`. The store functions
    above leave a column they are not given untouched, so a profile persisted
    before a column was withheld from sampling would otherwise outlive the
    decision. A stale ``is_unique`` is not harmless: it keeps the column a
    semantic FK target, whose values are probed live when none are stored.
    """
    names = list(column_names)
    if not names:
        return
    with write_transaction():
        store().query_write(
            update(s.catalog_table)
            .where(
                s.catalog_table.c.id == table_id,
                s.catalog_table.c.profiled_key.op("&&")(names),
            )
            .values(profiled_key=None)
        )
        store().query_write(
            update(s.catalog_column)
            .where(
                s.catalog_column.c.table_id == table_id,
                s.catalog_column.c.name.in_(names),
            )
            .values(dict.fromkeys(VALUE_PROFILE_COLUMNS))
        )


def replace_column_descriptions(
    table_id: str, replacements: dict[str, tuple[str, str]]
) -> list[str]:
    """Replace columns' descriptions, each given as ``name: (current, new)``.

    A column is written only while its description still reads *current*, so
    an edit saved in the meantime is never replaced. Certification is not a
    reason to skip one, and is left as it is: a metadata batch certifies the
    source's own documentation (``apply_metadata_batch(certify=True)``), which
    is exactly the text these replacements shorten.
    Returns the names of the columns written.
    """
    names: list[str] = []
    for name, (current, new) in replacements.items():
        rows = store().query_write(
            update(s.catalog_column)
            .where(
                s.catalog_column.c.table_id == table_id,
                s.catalog_column.c.name == name,
                s.catalog_column.c.description == current,
            )
            .values(description=new)
            .returning(s.catalog_column.c.name)
        )
        names.extend(row["name"] for row in rows)
    return names


def begin_profiled_key_refresh(table_id: str) -> str | None:
    """Claim this table's key refresh before reading the source, if it still exists."""
    table = s.catalog_table
    rows = store().query_write(
        update(table)
        .where(table.c.id == table_id)
        .values(profiled_key_refresh_id=func.gen_random_uuid().cast(Text))
        .returning(table.c.profiled_key_refresh_id)
    )
    return rows[0]["profiled_key_refresh_id"] if rows else None


def store_profiled_key(
    table_id: str, names: list[str] | None, *, refresh_id: str
) -> None:
    """Publish or clear a key only if no newer refresh has claimed this table."""
    from auto_ontology.dal.pii import pii_tagged_column_ids

    current = and_(
        s.catalog_table.c.id == table_id,
        s.catalog_table.c.profiled_key_refresh_id == refresh_id,
    )
    with write_transaction():
        if names:
            # Serialize with PII cleanup, then recheck eligibility in a fresh
            # statement. A tag may have been applied while the probe ran.
            members = store().query_read(
                select(s.catalog_column.c.id)
                .join(
                    s.catalog_table, s.catalog_column.c.table_id == s.catalog_table.c.id
                )
                .where(current, s.catalog_column.c.name.in_(names))
                .with_for_update(of=s.catalog_table, key_share=True)
            )
            if len(members) != len(names) or pii_tagged_column_ids(
                [str(row["id"]) for row in members]
            ):
                names = None
        statement = update(s.catalog_table).where(current)
        if not names:
            # A profile without a key is common. Don't rewrite an empty row.
            statement = statement.where(s.catalog_table.c.profiled_key.is_not(None))
        store().query_write(statement.values(profiled_key=names))


def store_column_uniqueness(table_id: str, uniqueness: dict[str, bool]) -> None:
    """Write ``is_unique`` flags onto a table's columns."""
    if not uniqueness:
        return
    _set_column_property(
        table_id,
        {name: bool(flag) for name, flag in uniqueness.items()},
        "is_unique",
    )


def store_column_distinct_values(table_id: str, values: dict[str, list]) -> None:
    """Write each column's lowest distinct values, JSON-encoded.

    An empty list clears the stored one. Omitted columns are unchanged: a caller
    that could not read a column leaves it out, and its earlier list is kept.
    """
    if not values:
        return
    encoded = {name: dump_sample_values(items) for name, items in values.items()}
    _set_column_property(table_id, encoded, "distinct_values")


def store_column_sample_values_complete(
    table_id: str, complete: dict[str, bool]
) -> None:
    """Write whether each column's ``sample_values`` hold all of its values."""
    _set_column_property(
        table_id,
        {name: bool(flag) for name, flag in complete.items()},
        "sample_values_complete",
    )


def store_column_distinct_ratios(table_id: str, ratios: dict[str, float]) -> None:
    """Write the measured share of distinct sampled values onto columns."""
    _set_column_property(
        table_id,
        {name: float(ratio) for name, ratio in ratios.items()},
        "distinct_ratio",
    )


def store_column_descriptions(table_id: str, descriptions: dict[str, str]) -> list[str]:
    """Write generated descriptions onto columns that lack a real one.

    A column counts as lacking one when its description is blank or merely
    repeats its name (case-insensitively). The check runs in the ``UPDATE``
    itself, so a description someone saved in the meantime is never replaced.
    Returns the ids of the columns written.
    """
    if not descriptions:
        return []
    current = func.trim(func.coalesce(s.catalog_column.c.description, ""))
    rows = store().query_write(
        update(s.catalog_column)
        .where(
            s.catalog_column.c.table_id == table_id,
            s.catalog_column.c.name.in_(list(descriptions)),
            s.catalog_column.c.description_certified.is_(False),
            or_(
                current == "",
                func.lower(current) == func.lower(s.catalog_column.c.name),
            ),
        )
        .values(
            description_certified=False,
            description=case(
                {
                    name: literal(text, s.catalog_column.c.description.type)
                    for name, text in descriptions.items()
                },
                value=s.catalog_column.c.name,
                else_=s.catalog_column.c.description,
            ),
        )
        .returning(s.catalog_column.c.id)
    )
    return [row["id"] for row in rows]


def store_column_date_formats(table_id: str, date_formats: dict[str, str]) -> None:
    """Write inferred value notations onto Column ``format``.

    ``format`` is generic storage notation (how values are written), not a
    date-specific property. Today only date inference fills it (``YYMMDD``,
    ``YYYY-MM-DD``, …); an address or id profiler would write the same field.
    The column's type/name/description say *what* the values are.

    A column whose notation could not be inferred is left alone rather than
    written as NULL: the inference declines to guess on a mixed column, and
    that is not a reason to discard what a previous run established.
    """
    _set_column_property(
        table_id,
        {name: str(fmt) for name, fmt in date_formats.items() if fmt},
        "format",
    )


# ---------------------------------------------------------------------------
# Metadata writes
# ---------------------------------------------------------------------------


def mark_table_as_junction(table_id: str) -> None:
    """Promote a catalog table to a junction table without ever clearing it."""
    store().query_write(
        update(s.catalog_table)
        .where(
            s.catalog_table.c.id == table_id,
            ~s.catalog_table.c.is_junction_table,
        )
        .values(is_junction_table=True)
    )


def set_not_useful_columns(table_id: str, names: set[str]) -> None:
    """Flag exactly *names* among the table's columns as not useful."""
    store().query_write(
        update(s.catalog_column)
        .where(s.catalog_column.c.table_id == table_id)
        .values(is_not_useful=s.catalog_column.c.name.in_(sorted(names)))
    )


def _certified_by_metadata(
    incoming: ColumnElement, existing_certified: ColumnElement, certify: bool
) -> ColumnElement:
    """``description_certified`` after a metadata batch writes *incoming*.

    Without *certify* the flag is left as it is. With it, the caller vouches
    for its descriptions as reviewed documentation: one of more than one word
    is certified, and a single word -- often just the column name again -- is
    not. With nothing incoming the existing description is kept, and so is
    its flag.
    """
    if not certify:
        return existing_certified
    words = func.array_length(
        func.regexp_split_to_array(func.trim(incoming), r"\s+"), 1
    )
    return case(
        (incoming.is_(None), existing_certified),
        else_=func.coalesce(words, 0) > 1,
    )


def apply_metadata_batch(
    database_name: str,
    table_rows: list[dict],
    column_rows: list[dict],
    *,
    certify: bool = False,
) -> None:
    """Write descriptions and sample values, **without overwriting existing ones**.

    ``coalesce(new, existing)``, and the direction matters: a curated
    description survives a batch that has nothing to say about it.

    Certification is the caller's to grant: only with *certify* is a written
    description of more than one word marked certified; see
    :func:`_certified_by_metadata`. Off, the batch leaves every flag alone.

    Two statements, both ``UPDATE ... FROM (VALUES ...)``, in one transaction.
    A row-at-a-time loop was one autocommitted round trip per table *and* per
    column -- thousands for a warehouse-sized profiling run, each paying the
    network latency in full, and each leaving a partial batch behind for good
    if the run died halfway. The set-based form also evaluates the
    database-scoping subquery once instead of once per row.

    Note this makes a duplicated key within one batch indeterminate rather than
    last-wins: Postgres updates a target row at most once per statement, so of
    two rows naming the same column, one is applied and the other dropped.
    Callers build these from a catalog read, where the names are already unique.
    """
    with write_transaction():
        if table_rows:
            incoming = sa_values(
                column("table_name", Text),
                column("description", Text),
                name="incoming",
            ).data([(row["table_name"], row.get("description")) for row in table_rows])
            store().query_write(
                update(s.catalog_table)
                .where(
                    and_(
                        s.catalog_table.c.name == incoming.c.table_name,
                        s.catalog_table.c.schema_id.in_(
                            select(s.catalog_schema.c.id)
                            .select_from(
                                s.catalog_schema.join(
                                    s.catalog_database,
                                    s.catalog_schema.c.database_id
                                    == s.catalog_database.c.id,
                                )
                            )
                            .where(s.catalog_database.c.name == database_name)
                        ),
                    )
                )
                .values(
                    description=func.coalesce(
                        incoming.c.description, s.catalog_table.c.description
                    ),
                    description_certified=_certified_by_metadata(
                        incoming.c.description,
                        s.catalog_table.c.description_certified,
                        certify,
                    ),
                )
            )

        if column_rows:
            incoming = sa_values(
                column("table_name", Text),
                column("column_name", Text),
                column("description", Text),
                column("sample_values", Text),
                name="incoming",
            ).data(
                [
                    (
                        row["table_name"],
                        row["column_name"],
                        row.get("description"),
                        row.get("sample_values"),
                    )
                    for row in column_rows
                ]
            )
            store().query_write(
                update(s.catalog_column)
                .where(
                    and_(
                        s.catalog_column.c.name == incoming.c.column_name,
                        s.catalog_column.c.table_id.in_(
                            select(s.catalog_table.c.id)
                            .select_from(_table_join())
                            .where(
                                and_(
                                    s.catalog_database.c.name == database_name,
                                    s.catalog_table.c.name == incoming.c.table_name,
                                )
                            )
                        ),
                    )
                )
                .values(
                    description=func.coalesce(
                        incoming.c.description, s.catalog_column.c.description
                    ),
                    description_certified=_certified_by_metadata(
                        incoming.c.description,
                        s.catalog_column.c.description_certified,
                        certify,
                    ),
                    sample_values=func.coalesce(
                        incoming.c.sample_values, s.catalog_column.c.sample_values
                    ),
                )
            )


# ---------------------------------------------------------------------------
# Any catalog node
# ---------------------------------------------------------------------------


def patch_catalog_node(
    node_id: str,
    properties: dict[str, Any],
) -> dict[str, Any] | None:
    """Write properties onto whichever catalog row carries *node_id*.

    An id can name a database, schema, table or column, so the four tables are
    tried in turn. Properties with no matching column are dropped rather than
    rejected: callers set properties opportunistically, and refusing would fail
    writes that work today.

    ``sample_values`` arrives from a client as a list and is encoded here, so
    an edit lands in the same JSON form profiling writes. A list emptied by
    that becomes NULL — clearing the samples is what an empty patch means.
    """
    for label, table in _NODE_TABLES.items():
        columns = {c.name for c in _NODE_PROPERTIES[label]}
        values = {k: v for k, v in properties.items() if k in columns and k != "id"}
        if isinstance(values.get("sample_values"), list):
            values["sample_values"] = dump_sample_values(values["sample_values"])
        rows = store().query_read(select(table.c.id).where(table.c.id == node_id))
        if not rows:
            continue
        if values:
            store().query_write(
                update(table).where(table.c.id == node_id).values(**values)
            )
        props = dict(
            store().query_read(
                select(*_NODE_PROPERTIES[label]).where(table.c.id == node_id)
            )[0]
        )
        return {"id": node_id, "label": label, "props": props}
    return None


def fetch_node_properties_by_id(id: str, label: str | list[str]) -> dict | None:
    """All of a node's properties plus its label, or ``None``.

    Unknown labels are rejected with a warning rather than an exception — the
    label often arrives straight from a URL.
    """
    labels = label if isinstance(label, list) else [label]
    for candidate in labels:
        if candidate not in _NODE_TABLES:
            logger.warning(
                "Rejecting unknown label %r in fetch_node_properties_by_id", candidate
            )
            return None

    for candidate in labels:
        table = _NODE_TABLES[candidate]
        rows = store().query_read(
            select(*_NODE_PROPERTIES[candidate]).where(table.c.id == id)
        )
        if rows:
            props = dict(rows[0])
            props["label"] = candidate
            return props
    return None


def fetch_item_by_id(item_id: str, label: str | list[str]) -> dict | None:
    """As :func:`fetch_node_properties_by_id`, but logs when nothing matches."""
    result = fetch_node_properties_by_id(item_id, label)
    if result is None:
        logger.error("Required item with id %r not found.", item_id)
    return result


# ---------------------------------------------------------------------------
# Reads that reach the semantic tier
# ---------------------------------------------------------------------------


def _terms_count(table_id: ColumnElement) -> ColumnElement:
    """How many distinct Terms a table is associated with.

    Two routes, and the count is the deduplicated union of both:

    * **directly** — ``REPRESENTS``, the table *is* that business concept;
    * **through its columns** — a column carries a ColumnAttribute (by
      ``HAS_ATTRIBUTE`` or ``SEMANTIC_FK``) and that attribute is a property of
      a Term.

    Counted as "Terms reachable by any route" rather than as a ``UNION`` of the
    three id lists. The union reads more naturally and does not work: wrapping
    it in ``.subquery()`` to count it puts two levels between the leg predicates
    and ``catalog_table``, and SQLAlchemy stops correlating.

    The ``.correlate()`` calls below are load-bearing for the same reason.
    SQLAlchemy auto-correlates a table only against the *immediately* enclosing
    SELECT, and that one selects from ``term`` alone — so left to itself it adds
    a second, unconstrained ``catalog_table`` to each ``EXISTS`` and the count
    stops depending on which table is being counted. Every row then reports the
    same total, which on a fixture where the numbers happen to agree looks
    entirely correct. That is why the test asserts a table with *no* terms
    alongside one with two.
    """
    owner = table_id.table

    def via(link_table):
        return (
            select(literal(1))
            .select_from(
                s.catalog_column.join(
                    link_table, link_table.c.column_id == s.catalog_column.c.id
                ).join(
                    s.column_attribute__term,
                    s.column_attribute__term.c.attribute_id
                    == link_table.c.attribute_id,
                )
            )
            .where(
                s.catalog_column.c.table_id == table_id,
                s.column_attribute__term.c.term_id == s.term.c.id,
            )
            .correlate(owner, s.term)
            .exists()
        )

    direct = (
        select(literal(1))
        .where(
            s.table__term.c.table_id == table_id,
            s.table__term.c.term_id == s.term.c.id,
        )
        .correlate(owner, s.term)
        .exists()
    )
    return (
        select(func.count())
        .select_from(s.term)
        .where(direct | via(s.column__has_attribute) | via(s.column__semantic_fk))
        .correlate(owner)
        .scalar_subquery()
    )


def _count_of(table, predicate) -> ColumnElement:
    return select(func.count()).select_from(table).where(predicate).scalar_subquery()


def fetch_tables_for_schema(
    schema_id: str,
    *,
    database_name: str | None = None,
    zone_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Tables in a schema, with column, SQL, and Term counts.

    *database_name* is accepted and ignored — schema ids are globally unique, so
    it can only ever agree with *schema_id* or contradict it. It stays in the
    signature because callers pass it.
    """
    scoped = resolve_accessible_catalog_ids(zone_ids)

    statement = (
        select(
            s.catalog_table.c.id,
            s.catalog_table.c.name,
            s.catalog_table.c.table_type,
            s.catalog_database.c.name.label("database_name"),
            s.catalog_schema.c.name.label("schema_name"),
            table_description_expr().label("description"),
            s.catalog_table.c.description_certified,
            s.catalog_table.c.owner_id,
            _count_of(
                s.catalog_column, s.catalog_column.c.table_id == s.catalog_table.c.id
            ).label("columns_count"),
            _count_of(
                s.sql_query__table,
                s.sql_query__table.c.table_id == s.catalog_table.c.id,
            ).label("sql_count"),
            _terms_count(s.catalog_table.c.id).label("terms_count"),
        )
        .select_from(_table_join())
        .where(s.catalog_table.c.schema_id == schema_id)
        .order_by(s.catalog_table.c.name)
    )
    if scoped is not None:
        statement = statement.where(s.catalog_table.c.id.in_(list(scoped["table_ids"])))

    rows = [dict(r) for r in store().query_read(statement)]
    # Read here rather than on a table detail read, because there is none: the
    # catalog tree builds a table's page out of the schema's list, so this is
    # where a table's chips have to arrive from.
    tags = fetch_tags_map(TARGET_TABLE, [row["id"] for row in rows])
    for row in rows:
        row["tags"] = tags.get(row["id"], [])
    return rows


def fetch_all_tables_without_term(
    database_name: str | None = None,
) -> list[dict[str, Any]]:
    """Tables not yet assigned a Term — the work list for term compilation.

    Scoped to one database when *database_name* is given. Several databases can
    share a store, and each compile pass tags its embeddings with a database name,
    so an unscoped pass would attribute one database's tables to another.

    Note this reads the table's *own* description, not the fallback: a table
    with no Term has no Term description to fall back to.
    """
    statement = (
        select(
            s.catalog_table.c.id,
            s.catalog_table.c.name,
            s.catalog_table.c.description,
            s.catalog_table.c.pk,
            s.catalog_table.c.profiled_key,
            s.catalog_schema.c.name.label("schema_name"),
        )
        .select_from(_table_join())
        .where(
            ~select(s.table__term.c.term_id)
            .where(s.table__term.c.table_id == s.catalog_table.c.id)
            .exists()
        )
        .order_by(s.catalog_table.c.name)
    )
    if database_name is not None:
        statement = statement.where(s.catalog_database.c.name == database_name)

    return [dict(r) for r in store().query_read(statement)]


def fetch_table_keys(database_name: str) -> list[dict[str, Any]]:
    """Every table of *database_name* with its schema and primary key.

    Unlike ``fetch_all_tables_without_term`` this includes tables that already
    have a Term: foreign key detection names the tables a column may reference,
    and on a recompile those are mostly the compiled ones.
    """
    statement = (
        select(
            s.catalog_table.c.name,
            s.catalog_table.c.pk,
            s.catalog_schema.c.name.label("schema_name"),
        )
        .select_from(_table_join())
        .where(s.catalog_database.c.name == database_name)
        .order_by(s.catalog_schema.c.name, s.catalog_table.c.name)
    )
    return [dict(r) for r in store().query_read(statement)]


def fetch_columns_for_table(
    table_id: str,
    *,
    skip: int = 0,
    limit: int | None = None,
) -> dict[str, Any] | None:
    """A table with its columns nested, or ``None`` if the table is missing.

    Columns come back in ordinal order, so *skip* and *limit* read one page of
    it; pair them with ``count_columns_for_table`` for the total, which no paged
    read can report. Omit *limit* for every column, which is what the catalog
    tree and the text-to-SQL context want.

    **``None`` means the table is missing, never that the page is empty.** That
    is why this runs two queries: the header decides existence, the page decides
    contents. A single join with ``OFFSET`` would lose the table's own fields as
    soon as *skip* ran past the last column, turning "page 3 of a 2-page table"
    into "no such table".
    """
    header = store().query_read(
        select(
            s.catalog_table.c.name.label("table_name"),
            s.catalog_table.c.table_type,
            s.catalog_schema.c.name.label("schema_name"),
            s.catalog_database.c.name.label("database_name"),
        )
        .select_from(_table_join())
        .where(s.catalog_table.c.id == table_id)
        .limit(1)
    )
    if not header:
        return None

    page = (
        select(
            s.catalog_column.c.id,
            s.catalog_column.c.ordinal_position,
            s.catalog_column.c.name.label("column_name"),
            s.catalog_column.c.data_type,
            column_description_expr().label("description"),
            s.catalog_column.c.description_certified,
            s.catalog_column.c.sample_values,
        )
        .where(s.catalog_column.c.table_id == table_id)
        # `ordinal_position` is nullable and not unique, so on its own it is not
        # a stable page order -- two columns sharing a position could swap
        # between page 1 and page 2, showing one twice and the other never. `id`
        # breaks the tie.
        .order_by(s.catalog_column.c.ordinal_position, s.catalog_column.c.id)
        .offset(skip)
    )
    if limit is not None:
        page = page.limit(limit)

    columns = [dict(r) for r in store().query_read(page)]
    tags = fetch_tags_map(TARGET_COLUMN, [column["id"] for column in columns])

    table = dict(header[0])
    table["columns"] = [
        # Rendered, not just decoded: `ColumnSummary.sample_values` is a string
        # list, so the stored types are display text by the time a client sees
        # them.
        {
            **column,
            "sample_values": stringify_sample_values(column["sample_values"]),
            "tags": tags.get(column["id"], []),
        }
        for column in columns
    ]
    return table


def _semantic_fk_target_expr() -> ColumnElement:
    """``schema.table.column`` a catalog column's semantic FK lands on.

    The FK points at an attribute; the column that owns the attribute is the
    target. Correlated on ``catalog_column``.
    """
    semantic_owner = s.column__has_attribute.alias("semantic_fk_owner")
    semantic_target = s.catalog_column.alias("semantic_fk_target")
    semantic_table = s.catalog_table.alias("semantic_fk_table")
    semantic_schema = s.catalog_schema.alias("semantic_fk_schema")
    return (
        select(
            func.concat_ws(
                ".",
                semantic_schema.c.name,
                semantic_table.c.name,
                semantic_target.c.name,
            )
        )
        .select_from(
            s.column__semantic_fk.join(
                semantic_owner,
                semantic_owner.c.attribute_id == s.column__semantic_fk.c.attribute_id,
            )
            .join(
                semantic_target,
                semantic_target.c.id == semantic_owner.c.column_id,
            )
            .join(
                semantic_table,
                semantic_table.c.id == semantic_target.c.table_id,
            )
            .join(
                semantic_schema,
                semantic_schema.c.id == semantic_table.c.schema_id,
            )
        )
        .where(s.column__semantic_fk.c.column_id == s.catalog_column.c.id)
        .correlate(s.catalog_column)
        .order_by(
            semantic_schema.c.name,
            semantic_table.c.name,
            semantic_target.c.name,
        )
        .limit(1)
        .scalar_subquery()
    )


def _joined_descriptions(*texts: str | None) -> str | None:
    """*texts* in order as one description, blanks and repeats left out."""
    parts: list[str] = []
    for text in texts:
        cleaned = (text or "").strip()
        if cleaned and cleaned.casefold() not in {p.casefold() for p in parts}:
            parts.append(cleaned)
    if not parts:
        return None
    return " ".join(p if p.endswith((".", "!", "?")) else f"{p}." for p in parts)


def _shown_description(
    own: str | None,
    own_certified: bool,
    attribute: str | None,
    attribute_certified: bool,
) -> tuple[str | None, bool]:
    """The description a column shows, and whether it is certified.

    A certified description is shown alone, or beside the other when both are
    certified. Without certification the attribute's is shown, and the
    column's own only when there is no attribute description.
    """
    own_certified = own_certified and bool((own or "").strip())
    attribute_certified = attribute_certified and bool((attribute or "").strip())
    if own_certified and attribute_certified:
        return _joined_descriptions(own, attribute), True
    if own_certified:
        return _joined_descriptions(own), True
    if attribute_certified:
        return _joined_descriptions(attribute), True
    return _joined_descriptions(attribute) or _joined_descriptions(own), False


def fetch_tables_by_ids(table_ids: list[str]) -> list[dict[str, Any]]:
    """Tables with catalog column IDs, names, types, descriptions, and samples.

    Returns ``[]`` rather than raising if the query fails: this decorates
    retrieval results, and losing the decoration beats losing the results.

    A table with no columns does not appear at all — the column join is inner.
    Left that way deliberately: a column-less table in the catalog is a symptom
    worth seeing where it originates, not something to paper over here.

    ``sample_values`` is what lets a SQL-generating model write a correct
    ``->``/``->>`` path into a JSONB column instead of guessing a plausible
    sibling key. It was selected here from Aug 2026 until the
    Neo4j-to-Postgres port silently dropped it from this query's rewrite (the
    Neo4j Cypher version had it); restored so a table whose columns arrived
    without sample_values from the vector-index hit can be back-filled. ``is_nullable`` is included
    alongside it so projection rules can tell when a requested item may be
    missing; ``None`` means the connector could not determine it.
    ``is_not_useful`` is the column's flag; text-to-SQL leaves such columns out.
    ``semantic_fk`` resolves the referenced attribute back to its owning column
    and returns that target as ``schema.table.column`` for SQL prompts.
    A column's description is chosen between its own and its attribute's --
    the one it owns, else the one it references -- by certification; see
    :func:`_shown_description`. ``description_certified`` says whether the
    shown description is certified, on tables (their own or their Term's) and
    on columns. ``own_description`` and ``own_description_certified`` are the
    column's alone, for callers that leave attributes out. Its sample values
    are always its own.
    """
    if not table_ids:
        return []
    semantic_fk_target = _semantic_fk_target_expr()
    # A PII label commits before cleanup. Withhold a matching hint even if
    # cleanup has not run yet or failed, in the same snapshot as the columns.
    key = s.catalog_table.c.profiled_key
    member = s.catalog_column.alias("key_member")
    tagged_member = (
        select(literal(1))
        .select_from(
            member.join(s.tag_target, s.tag_target.c.column_id == member.c.id).join(
                s.tag, s.tag.c.id == s.tag_target.c.tag_id
            )
        )
        .where(
            member.c.table_id == s.catalog_table.c.id,
            member.c.name == any_(key),
            func.lower(func.trim(s.tag.c.name)) == PII_TAG_NAME.lower(),
        )
        .exists()
    )
    try:
        rows = store().query_read(
            select(
                s.catalog_table.c.id,
                s.catalog_table.c.name,
                table_description_expr().label("description"),
                table_description_certified_expr().label("description_certified"),
                s.catalog_table.c.pk,
                s.catalog_table.c.partition_columns,
                case((key.is_(None), None), (tagged_member, None), else_=key).label(
                    "profiled_key"
                ),
                s.catalog_database.c.name.label("database_name"),
                s.catalog_schema.c.name.label("schema_name"),
                s.catalog_column.c.id.label("column_id"),
                s.catalog_column.c.name.label("column_name"),
                s.catalog_column.c.data_type,
                s.catalog_column.c.description.label("own_description"),
                s.catalog_column.c.description_certified.label("own_certified"),
                column_attribute_description_expr().label("attribute_description"),
                column_attribute_certified_expr().label("attribute_certified"),
                s.catalog_column.c.format,
                s.catalog_column.c.sample_values,
                s.catalog_column.c.sample_values_complete,
                s.catalog_column.c.value_notes,
                s.catalog_column.c.is_nullable,
                s.catalog_column.c.is_not_useful,
                semantic_fk_target.label("semantic_fk"),
            )
            .select_from(
                _table_join().join(
                    s.catalog_column,
                    s.catalog_column.c.table_id == s.catalog_table.c.id,
                )
            )
            .where(s.catalog_table.c.id.in_(list(table_ids)))
            .order_by(
                s.catalog_table.c.id,
                s.catalog_column.c.ordinal_position,
                s.catalog_column.c.id,
            )
        )
    except Exception:
        logger.warning("fetch_tables_by_ids: query failed", exc_info=True)
        return []

    tables: dict[str, dict[str, Any]] = {}
    for row in rows:
        table = tables.setdefault(
            row["id"],
            {
                "id": row["id"],
                "name": row["name"] or "",
                "description": row["description"] or "",
                "description_certified": bool(row["description_certified"]),
                "database_name": row["database_name"] or "",
                "schema_name": row["schema_name"] or "",
                "label": "Table",
                # The prediction graph keys its entities on this: a table
                # that arrives without a pk reaches KumoRFM with no identity,
                # which costs it every edge and makes it unusable in
                # `FOR EACH`. It has to survive every path to relevant_tables.
                "pk": row.get("pk") or [],
                "profiled_key": row.get("profiled_key"),
                # NULL is "not settled" and stays None; an empty list is
                # "settled, not partitioned". Readers render neither.
                "partition_columns": row.get("partition_columns"),
                "columns": [],
            },
        )
        # `name` is NOT NULL, so this cannot fire today -- kept so the shape
        # stays the same if that ever changes.
        if row["column_name"]:
            description, certified = _shown_description(
                row["own_description"],
                bool(row["own_certified"]),
                row["attribute_description"],
                bool(row["attribute_certified"]),
            )
            table["columns"].append(
                {
                    "id": row["column_id"],
                    "name": row["column_name"],
                    "data_type": row["data_type"],
                    "description": description,
                    "description_certified": certified,
                    "own_description": _joined_descriptions(row["own_description"]),
                    "own_description_certified": bool(row["own_certified"]),
                    "format": row["format"],
                    "sample_values": _stored_sample_values(row["sample_values"]),
                    "sample_values_complete": row.get("sample_values_complete"),
                    "value_notes": row.get("value_notes"),
                    "is_nullable": row["is_nullable"],
                    "is_not_useful": bool(row["is_not_useful"]),
                    "semantic_fk": row["semantic_fk"],
                }
            )
    return list(tables.values())


def fetch_composite_foreign_keys(table_ids: list[str]) -> list[dict[str, Any]]:
    """Declared foreign keys of more than one column touching *table_ids*.

    Each key is ``{table_id, referenced_table_id, referenced_schema,
    referenced_table, pairs}``, where ``pairs`` lists every
    ``{source_column_id, source_column, source_type, target_column_id,
    target_column, target_type}`` of the key in the source table's column
    order. A key is included when either end is in *table_ids*. Its pairs are
    stored as separate rows; the shared constraint name is what groups them,
    so a key whose connector reports no name is never composite here. A pair
    two keys share appears in both, and every pair carries ``shared``: whether
    it belongs to more than one declared key, one-column keys included.

    Returns ``[]`` rather than raising if the query fails, like
    :func:`fetch_tables_by_ids`, whose output it decorates.
    """
    if not table_ids:
        return []
    source = s.catalog_column.alias("fk_source_column")
    target = s.catalog_column.alias("fk_target_column")
    target_table = s.catalog_table.alias("fk_target_table")
    target_schema = s.catalog_schema.alias("fk_target_schema")
    ids = list(table_ids)
    member = s.column__foreign_key_constraint
    try:
        rows = store().query_read(
            select(
                member.c.constraint_name,
                source.c.table_id,
                source.c.id.label("source_column_id"),
                source.c.name.label("source_column"),
                source.c.data_type.label("source_type"),
                target.c.id.label("target_column_id"),
                target.c.name.label("target_column"),
                target.c.data_type.label("target_type"),
                target_table.c.id.label("referenced_table_id"),
                target_table.c.name.label("referenced_table"),
                target_schema.c.name.label("referenced_schema"),
            )
            .select_from(
                member.join(source, source.c.id == member.c.source_column_id)
                .join(target, target.c.id == member.c.target_column_id)
                .join(target_table, target_table.c.id == target.c.table_id)
                .join(target_schema, target_schema.c.id == target_table.c.schema_id)
            )
            .where(or_(source.c.table_id.in_(ids), target.c.table_id.in_(ids)))
            .order_by(
                source.c.table_id,
                member.c.constraint_name,
                source.c.ordinal_position,
                source.c.id,
            )
        )
    except Exception:
        logger.warning("fetch_composite_foreign_keys: query failed", exc_info=True)
        return []

    keys: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in rows:
        key = keys.setdefault(
            (row["table_id"], row["constraint_name"], row["referenced_table_id"]),
            {
                "table_id": row["table_id"],
                "referenced_table_id": row["referenced_table_id"],
                "referenced_schema": row["referenced_schema"] or "",
                "referenced_table": row["referenced_table"] or "",
                "pairs": [],
            },
        )
        key["pairs"].append(
            {
                "source_column_id": row["source_column_id"],
                "source_column": row["source_column"],
                "source_type": row["source_type"],
                "target_column_id": row["target_column_id"],
                "target_column": row["target_column"],
                "target_type": row["target_type"],
            }
        )
    # Counted before one-column keys are dropped: x in both fk_x (x) and
    # fk_xy (x, y) is joined on x alone under fk_x, so it is shared too.
    memberships: dict[tuple[str, str], int] = {}
    for key in keys.values():
        for pair in key["pairs"]:
            ids = (pair["source_column_id"], pair["target_column_id"])
            memberships[ids] = memberships.get(ids, 0) + 1
    composite = [key for key in keys.values() if len(key["pairs"]) > 1]
    for key in composite:
        for pair in key["pairs"]:
            ids = (pair["source_column_id"], pair["target_column_id"])
            pair["shared"] = memberships[ids] > 1
    return composite


def fetch_table_column_names(database_name: str | None) -> list[dict[str, Any]]:
    """Every table in *database_name* (all databases when ``None``) with its
    column names: ``{id, name, schema_name, database_name, columns}``.

    Names only, so a whole catalog is cheap to compare table against table.
    """
    query = select(
        s.catalog_table.c.id,
        s.catalog_table.c.name,
        s.catalog_database.c.name.label("database_name"),
        s.catalog_schema.c.name.label("schema_name"),
        s.catalog_column.c.name.label("column_name"),
    ).select_from(
        _table_join().join(
            s.catalog_column, s.catalog_column.c.table_id == s.catalog_table.c.id
        )
    )
    if database_name:
        query = query.where(s.catalog_database.c.name == database_name)
    rows = store().query_read(
        query.order_by(s.catalog_table.c.id, s.catalog_column.c.ordinal_position)
    )

    tables: dict[str, dict[str, Any]] = {}
    for row in rows:
        table = tables.setdefault(
            str(row["id"]),
            {
                "id": str(row["id"]),
                "name": row["name"] or "",
                "schema_name": row["schema_name"] or "",
                "database_name": row["database_name"] or "",
                "columns": [],
            },
        )
        table["columns"].append(row["column_name"])
    return list(tables.values())


def fetch_table_context(table_id: str) -> dict[str, Any]:
    """``{columns, fks, notes}`` for one table — what the SQL generator is handed.

    ``notes`` are the definitions Supplements give for the table and its
    columns (see :func:`auto_ontology.dal.supplements.fetch_notes_for_tables`),
    which the Term extractor chooses Terms by.

    ``description`` falls back through the column's attributes;
    ``own_description`` is the column's alone.

    ``is_foreign_key_target`` marks a column some *other* column already points
    at; ``auto_ontology.semantic.fk_suggester`` drops those from the columns it offers the
    LLM, so it cannot propose an FK that inverts one the catalog already knows.
    """
    is_fk_target = (
        select(literal(1))
        .select_from(s.column__foreign_key)
        .where(s.column__foreign_key.c.target_column_id == s.catalog_column.c.id)
        .exists()
    )
    columns = [
        {
            "id": r["id"],
            "name": r["name"],
            "data_type": r["data_type"],
            "description": r["description"],
            "own_description": r["own_description"],
            "ordinal_position": r["ordinal_position"],
            "sample_values": r["sample_values"],
            "format": r["format"],
            "is_foreign_key_target": bool(r["is_foreign_key_target"]),
        }
        for r in store().query_read(
            select(
                s.catalog_column.c.id,
                s.catalog_column.c.name,
                s.catalog_column.c.data_type,
                column_description_expr().label("description"),
                s.catalog_column.c.description.label("own_description"),
                s.catalog_column.c.ordinal_position,
                s.catalog_column.c.sample_values,
                s.catalog_column.c.format,
                is_fk_target.label("is_foreign_key_target"),
            )
            .where(s.catalog_column.c.table_id == table_id)
            .order_by(s.catalog_column.c.ordinal_position, s.catalog_column.c.id)
        )
    ]

    source = s.catalog_column.alias("source_column")
    target = s.catalog_column.alias("target_column")
    target_table = s.catalog_table.alias("target_table")
    fks = [
        dict(r)
        for r in store().query_read(
            select(
                source.c.name.label("source_column"),
                target.c.name.label("target_column"),
                target_table.c.name.label("target_table"),
                target_table.c.id.label("target_table_id"),
            )
            .select_from(
                source.join(
                    s.column__foreign_key,
                    s.column__foreign_key.c.source_column_id == source.c.id,
                )
                .join(target, target.c.id == s.column__foreign_key.c.target_column_id)
                .join(target_table, target_table.c.id == target.c.table_id)
            )
            .where(source.c.table_id == table_id)
        )
    ]
    notes = fetch_notes_for_tables([table_id]).get(table_id, [])
    return {"columns": columns, "fks": fks, "notes": notes}


def fetch_tables_and_columns_by_node_ids(
    node_ids: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Table and column frames for ``CatalogEmbeddingRowsOp``.

    *node_ids* mixes table and column ids freely. A table id pulls in all of its
    columns; a column id pulls in only itself. Both frames carry
    ``database_name``, and the third return value is the first one found — the
    caller assumes a single database and there is nothing here that enforces it.
    """
    ids = list(node_ids)
    return _fetch_embedding_frames(
        columns_where=s.catalog_table.c.id.in_(ids) | s.catalog_column.c.id.in_(ids),
        tables_where=s.catalog_table.c.id.in_(ids),
    )


def fetch_tables_and_columns_by_database(
    database_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every table and column of *database_name*, shaped like the by-id fetch.

    What the stored catalog holds -- curated descriptions included -- rather than
    what the source just reported, so the text built from it is the text a
    retrieval hit should be matched against.
    """
    tables_df, columns_df, _ = _fetch_embedding_frames(
        columns_where=s.catalog_database.c.name == database_name,
        tables_where=s.catalog_database.c.name == database_name,
    )
    return tables_df, columns_df


def _fetch_embedding_frames(
    *, columns_where: Any, tables_where: Any
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    conn = store()

    columns_df = pd.DataFrame(
        [
            # ``sample_values`` is stored as a JSON string. It has to be
            # rendered here: the operator downstream slices it to five and
            # renders the result into embedding text, and on a string that
            # takes five *characters* rather than five values.
            {
                **{k: v for k, v in dict(r).items() if k != "ordinal_position"},
                "sample_values": stringify_sample_values(r["sample_values"]),
            }
            for r in conn.query_read(
                select(
                    s.catalog_column.c.id,
                    s.catalog_table.c.name.label("table_name"),
                    s.catalog_schema.c.name.label("table_schema"),
                    s.catalog_column.c.name.label("column_name"),
                    s.catalog_column.c.data_type,
                    column_description_expr().label("description"),
                    s.catalog_column.c.sample_values,
                    s.catalog_database.c.name.label("database_name"),
                    # Selected because DISTINCT requires it for the ORDER BY, and
                    # dropped from the rows below: the recorded output of this
                    # read (dal/tests/golden) has no such key.
                    s.catalog_column.c.ordinal_position,
                )
                .select_from(_catalog_join())
                .where(columns_where)
                .distinct()
                # A table's embedded text lists its columns in this order. Left
                # to the planner it can differ between two reads of the same
                # catalog, which would read as a changed table and re-embed it.
                .order_by(s.catalog_column.c.ordinal_position, s.catalog_column.c.id)
            )
        ]
    )
    tables_df = pd.DataFrame(
        [
            dict(r)
            for r in conn.query_read(
                select(
                    s.catalog_table.c.id,
                    s.catalog_table.c.name.label("table_name"),
                    s.catalog_schema.c.name.label("table_schema"),
                    s.catalog_table.c.table_type,
                    # The table's own description, not the fallback -- unlike
                    # the columns above. Asymmetric on purpose: these frames
                    # feed embeddings, and widening what gets embedded would
                    # shift retrieval results with no test noticing.
                    s.catalog_table.c.description,
                    s.catalog_database.c.name.label("database_name"),
                )
                .select_from(_table_join())
                .where(tables_where)
            )
        ]
    )

    database_name = ""
    for frame in (tables_df, columns_df):
        if not frame.empty:
            database_name = str(frame.iloc[0].get("database_name") or "")
            break
    return tables_df, columns_df, database_name


def fetch_bridge_table_candidates(database_name: str) -> list[dict[str, Any]]:
    """Pure-FK junction tables eligible for a bridge SqlAttribute.

    A table qualifies when **every** column is a foreign key — by a real
    ``FOREIGN_KEY`` or a ``SEMANTIC_FK`` standing in for one — it has at least
    two of them, none of its columns already carries a ColumnAttribute, and no
    bridge SqlAttribute references it yet. Self-referential bridges count:
    ``also_buy(product_id, also_buy_product_id)`` targets one table twice.

    "Every column resolves" is checked twice, and the two are not redundant:
    one asks whether each column has an outgoing key at all, the other whether
    each key actually lands on a column inside a table. A key pointing at a
    column whose table was never ingested passes the first and fails the
    second.
    """
    fk_target = s.catalog_column.alias("fk_target")
    fk_table = s.catalog_table.alias("fk_table")
    fk_schema = s.catalog_schema.alias("fk_schema")
    sem_target = s.catalog_column.alias("sem_target")
    sem_table = s.catalog_table.alias("sem_table")
    sem_schema = s.catalog_schema.alias("sem_schema")

    # Column -> the table/schema/column its FK lands on, by either route.
    # `resolved_count` below counts these rows, so a column with no resolvable
    # target contributes nothing and the size comparison fails -- the second of
    # the two checks described above.
    #
    # The SEMANTIC_FK route is Column -> ColumnAttribute <- Column: the
    # attribute this column references is *owned* by some other column, and that
    # other column is the join target. Reversing it would make every bridge
    # point back at itself.
    sem_owner = s.column__has_attribute.alias("sem_owner")
    resolved = (
        select(
            s.catalog_column.c.id.label("column_id"),
            s.catalog_column.c.table_id.label("owner_table_id"),
            s.catalog_column.c.name.label("source_column"),
            func.coalesce(fk_table.c.name, sem_table.c.name).label("target_table"),
            func.coalesce(fk_schema.c.name, sem_schema.c.name).label("target_schema"),
            func.coalesce(fk_target.c.name, sem_target.c.name).label("target_column"),
            func.coalesce(fk_table.c.id, sem_table.c.id).label("target_table_id"),
        )
        .select_from(
            s.catalog_column.outerjoin(
                s.column__foreign_key,
                s.column__foreign_key.c.source_column_id == s.catalog_column.c.id,
            )
            .outerjoin(
                fk_target, fk_target.c.id == s.column__foreign_key.c.target_column_id
            )
            .outerjoin(fk_table, fk_table.c.id == fk_target.c.table_id)
            .outerjoin(fk_schema, fk_schema.c.id == fk_table.c.schema_id)
            .outerjoin(
                s.column__semantic_fk,
                s.column__semantic_fk.c.column_id == s.catalog_column.c.id,
            )
            .outerjoin(
                sem_owner,
                sem_owner.c.attribute_id == s.column__semantic_fk.c.attribute_id,
            )
            .outerjoin(sem_target, sem_target.c.id == sem_owner.c.column_id)
            .outerjoin(sem_table, sem_table.c.id == sem_target.c.table_id)
            .outerjoin(sem_schema, sem_schema.c.id == sem_table.c.schema_id)
        )
        .where(
            func.coalesce(fk_table.c.id, sem_table.c.id).isnot(None),
            func.coalesce(fk_target.c.id, sem_target.c.id).isnot(None),
        )
        .distinct()
        .subquery("resolved")
    )

    columns_count = _count_of(
        s.catalog_column, s.catalog_column.c.table_id == s.catalog_table.c.id
    )
    # DISTINCT on the *column*, not a row count. `resolved` carries one row per
    # resolvable target, and a column may have several -- two foreign keys, or a
    # SEMANTIC_FK reaching an attribute owned by more than one column. Counting
    # rows lets a table where one column resolves twice and another not at all
    # match `columns_count`, which is exactly the "every column is a key" claim
    # this is supposed to enforce. That is the first of the two checks the
    # docstring describes; the subquery's own WHERE is the second.
    resolved_count = (
        select(func.count(distinct(resolved.c.column_id)))
        .select_from(resolved)
        .where(resolved.c.owner_table_id == s.catalog_table.c.id)
        .scalar_subquery()
    )
    resolved_rows = _count_of(
        resolved, resolved.c.owner_table_id == s.catalog_table.c.id
    )
    has_attribute_anywhere = (
        select(literal(1))
        .select_from(
            s.catalog_column.join(
                s.column__has_attribute,
                s.column__has_attribute.c.column_id == s.catalog_column.c.id,
            )
        )
        .where(s.catalog_column.c.table_id == s.catalog_table.c.id)
        .exists()
    )
    already_bridged = (
        select(literal(1))
        .select_from(
            s.sql_attribute.join(
                s.sql_attribute__sql,
                s.sql_attribute__sql.c.attribute_id == s.sql_attribute.c.id,
            ).join(
                s.sql_query__table,
                s.sql_query__table.c.sql_query_id
                == s.sql_attribute__sql.c.sql_query_id,
            )
        )
        .where(
            s.sql_attribute.c.source == SQL_ATTR_SOURCE_BRIDGE,
            s.sql_query__table.c.table_id == s.catalog_table.c.id,
        )
        .exists()
    )

    candidates = store().query_read(
        select(
            s.catalog_table.c.id.label("table_id"),
            s.catalog_table.c.name.label("table_name"),
            s.catalog_schema.c.name.label("schema_name"),
            s.catalog_table.c.description,
        )
        .select_from(_table_join())
        .where(
            s.catalog_database.c.name == database_name,
            columns_count >= 2,
            ~has_attribute_anywhere,
            ~already_bridged,
            resolved_count == columns_count,
            # Both bounds. The line above says every column resolves; this one
            # says none resolves twice. Without it a 2-column junction whose
            # first column carries two foreign keys still qualifies and hands
            # `_generate_bridge_sql_attribute` three pairs, so the bridge joins
            # a table the junction does not connect.
            resolved_rows == columns_count,
        )
        .order_by(s.catalog_table.c.name)
    )
    if not candidates:
        return []

    pairs: dict[str, list[dict[str, Any]]] = {}
    for row in store().query_read(
        select(
            resolved.c.owner_table_id,
            resolved.c.source_column,
            resolved.c.target_table,
            resolved.c.target_schema,
            resolved.c.target_column,
            resolved.c.target_table_id,
        ).where(resolved.c.owner_table_id.in_([c["table_id"] for c in candidates]))
    ):
        pairs.setdefault(row["owner_table_id"], []).append(
            {
                "source_column": row["source_column"],
                "target_table": row["target_table"],
                "target_schema": row["target_schema"],
                "target_column": row["target_column"],
                "target_table_id": row["target_table_id"],
            }
        )

    return [{**dict(c), "fk_pairs": pairs.get(c["table_id"], [])} for c in candidates]


def find_table_id_by_name(
    table_name: str, database_name: str | None = None
) -> str | None:
    """Resolve a bare table name (from a join-path hop) to its Table id.

    Scoped to *database_name* because an unscoped lookup (e.g.
    :func:`fetch_table_by_name`) risks matching a same-named table in a
    different co-resident database.
    """
    if not table_name:
        return None
    join = s.catalog_table
    where = [func.lower(s.catalog_table.c.name) == table_name.lower()]
    if database_name:
        join = s.catalog_table.join(
            s.catalog_schema, s.catalog_schema.c.id == s.catalog_table.c.schema_id
        ).join(
            s.catalog_database,
            s.catalog_database.c.id == s.catalog_schema.c.database_id,
        )
        where.append(s.catalog_database.c.name == database_name)
        limit = 1
    else:
        limit = 2
    rows = store().query_read(
        select(s.catalog_table.c.id).select_from(join).where(*where).limit(limit)
    )
    if not database_name and len(rows) > 1:
        logger.info(
            "find_table_id_by_name: ambiguous match for %s with no "
            "database_name given — treating as unresolved",
            table_name,
        )
        return None
    return rows[0]["id"] if rows else None


def find_table_key_columns(
    table_name: str, database_name: str | None = None
) -> dict[str, list[str]]:
    """Return ``{"pk": [...], "unique": [...]}`` column names (lowercased) for
    a bare table name, used to detect a vacuous ``GROUP BY``/``PARTITION BY``
    (grouping by a column already unique per row makes the aggregate a no-op).

    Same database-scoping rationale as :func:`find_table_id_by_name` — scope
    to *database_name* when given, since an unscoped lookup risks matching a
    same-named table in a different co-resident database. ``pk`` comes
    from ``catalog_table.pk`` (set at ingestion from the DDL); ``unique`` comes
    from ``catalog_column.is_unique`` (set from observed-data profiling — see
    :func:`store_column_uniqueness`), so it also catches a unique-in-practice
    column with no declared constraint. Only columns whose sample was fully
    distinct count: a column flagged unique at a ``distinct_ratio`` below 1.0
    is mostly distinct, which proves neither claim. Returns ``{"pk": [], "unique": []}``
    (not ``None``) when no match is found.
    """
    empty: dict[str, list[str]] = {"pk": [], "unique": []}
    if not table_name:
        return empty
    join = s.catalog_table
    where = [func.lower(s.catalog_table.c.name) == table_name.lower()]
    if database_name:
        join = s.catalog_table.join(
            s.catalog_schema, s.catalog_schema.c.id == s.catalog_table.c.schema_id
        ).join(
            s.catalog_database,
            s.catalog_database.c.id == s.catalog_schema.c.database_id,
        )
        where.append(s.catalog_database.c.name == database_name)
    rows = store().query_read(
        select(s.catalog_table.c.id, s.catalog_table.c.pk)
        .select_from(join)
        .where(*where)
        .limit(1)
    )
    if not rows:
        return empty
    table_id, pk = rows[0]["id"], rows[0]["pk"]
    pk_cols = [str(c).lower() for c in (pk or [])]
    unique_rows = store().query_read(
        select(s.catalog_column.c.name).where(
            s.catalog_column.c.table_id == table_id,
            s.catalog_column.c.is_unique.is_(True),
            # Callers prove a GROUP BY vacuous or a join 1:1 from this, which
            # mostly-distinct is not.
            or_(
                s.catalog_column.c.distinct_ratio.is_(None),
                s.catalog_column.c.distinct_ratio >= 1.0,
            ),
        )
    )
    unique_cols = list(
        dict.fromkeys(r["name"].lower() for r in unique_rows if r["name"])
    )
    return {"pk": pk_cols, "unique": unique_cols}


def fetch_table_key_profile(table_id: str) -> dict[str, Any] | None:
    """Declared key and profiled uniqueness of one catalog table, by id.

    ``{"pk": [...], "columns": {name: (is_unique, distinct_ratio)}}``, names
    lowercased, or ``None`` when no table has *table_id*. Unlike
    :func:`find_table_key_columns` it keeps the columns that are *not* unique:
    a ``distinct_ratio`` below 1.0 means profiling saw a value repeat, which
    is what proves a join on that column can match several rows.
    """
    rows = store().query_read(
        select(s.catalog_table.c.pk).where(s.catalog_table.c.id == table_id)
    )
    if not rows:
        return None
    column_rows = store().query_read(
        select(
            s.catalog_column.c.name,
            s.catalog_column.c.is_unique,
            s.catalog_column.c.distinct_ratio,
        ).where(s.catalog_column.c.table_id == table_id)
    )
    return {
        "pk": [str(c).lower() for c in (rows[0]["pk"] or [])],
        "columns": {
            r["name"].lower(): (r["is_unique"], r["distinct_ratio"])
            for r in column_rows
            if r["name"]
        },
    }
