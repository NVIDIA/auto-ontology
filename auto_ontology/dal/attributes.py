# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ColumnAttribute and SEMANTIC_FK reads and writes, plus join-path traversal.

``find_join_path`` and ``find_table_bridge`` both project semantic FK/owner
relationships into undirected table edges (``_find_table_join_hops``), then
run BFS over tables while retaining the exact join columns on every edge.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
import itertools
import logging
import math
from typing import Any

from sqlalchemy import (
    ColumnElement,
    FromClause,
    Select,
    and_,
    any_,
    bindparam,
    case,
    delete,
    func,
    literal,
    or_,
    select,
    tuple_,
    update,
)
from sqlalchemy.dialects.postgresql import ARRAY, aggregate_order_by, insert

from auto_ontology.dal import schema as s
from auto_ontology.dal.column_attribute_reviews import review_status, with_review
from auto_ontology.dal.datasources import MAX_BIND_IDS, fetch_col_table_contexts
from auto_ontology.dal.session import IN_QUERY_BATCH, store, write_transaction
from auto_ontology.dal.sql_attribute_reviews import CERTIFIED_STATUSES
from auto_ontology.dal.tags import PII_TAG_NAME
from auto_ontology.dal.term_families import attribute_family_prefix
from auto_ontology.semantic.constants import SEMANTIC_SOURCE
from auto_ontology.semantic.fk_values import is_padded
from auto_ontology.utils.sample_values import (
    parse_sample_values,
    stringify_sample_values,
)

logger = logging.getLogger(__name__)

#: Path length ceiling, in **edges**.
#:
#: It is tempting to lower this on the grounds that real join paths are 2-4
#: hops. That reasoning is wrong, and the depth-bound test catches it: a *hop*
#: here is four edges, not one. Getting from one FK column to the next runs
#: Column -SEMANTIC_FK-> ColumnAttribute -HAS_ATTRIBUTE-> Column -CONTAINS->
#: Table -CONTAINS-> Column, so an n-hop join path is ``4n - 2`` edges. A
#: perfectly ordinary 4-hop path is 14, and a ceiling of 10 would have silently
#: returned "no path" for it.
MAX_PATH_DEPTH = 30


# ---------------------------------------------------------------------------
# ColumnAttribute
# ---------------------------------------------------------------------------


def merge_column_attribute(
    *,
    term_name: str,
    table_id: str,
    source_column: str,
    attr_name: str,
    datatype: str,
    description: str | None = None,
) -> str | None:
    """Upsert a ColumnAttribute and link it to its column and Term.

    Returns ``None`` when the column or the Term does not exist — the guards
    below refuse rather than create an attribute that dangles.

    ``description`` is coalesced, not assigned: a merge that has nothing to say
    about the description must not erase a curated one. A certified attribute
    keeps its description outright, so recompiling its table cannot replace
    meaning a person reviewed (#259). ``datatype`` *is* assigned, as before — it
    describes the column, not the human's opinion of it.
    """
    column = store().query_read(
        select(s.catalog_column.c.id).where(
            s.catalog_column.c.table_id == table_id,
            s.catalog_column.c.name == source_column,
        )
    )
    term = store().query_read(
        select(s.term.c.id).where(
            s.term.c.name == term_name, s.term.c.source == SEMANTIC_SOURCE
        )
    )
    if not column or not term:
        return None
    column_id, term_id = column[0]["id"], term[0]["id"]

    statement = insert(s.column_attribute).values(
        name=attr_name,
        source_column=source_column,
        term_name=term_name,
        table_id=table_id,
        source=SEMANTIC_SOURCE,
        datatype=datatype,
        description=description,
    )
    # One transaction: the attribute and its two links are a single fact. Without
    # this each statement autocommits, so a failure on the second leaves a
    # ColumnAttribute with no link to its column and no link to its Term --
    # visible in the Term's list, uncounted by the certification rollup, and
    # permanent. This runs inside the ingestion thread fan-out against a bounded
    # pool, so a pool timeout mid-way is the realistic trigger, not a crash.
    with write_transaction():
        rows = store().query_write(
            statement.on_conflict_do_update(
                constraint="uq_column_attribute_merge_key",
                set_={
                    "datatype": statement.excluded.datatype,
                    "description": case(
                        (
                            s.column_attribute.c.certified,
                            s.column_attribute.c.description,
                        ),
                        else_=func.coalesce(
                            statement.excluded.description,
                            s.column_attribute.c.description,
                        ),
                    ),
                },
            ).returning(s.column_attribute.c.id)
        )
        attribute_id = rows[0]["id"]

        for table, values in (
            (
                s.column__has_attribute,
                {"column_id": column_id, "attribute_id": attribute_id},
            ),
            (
                s.column_attribute__term,
                {"attribute_id": attribute_id, "term_id": term_id},
            ),
        ):
            store().query_write(insert(table).values(**values).on_conflict_do_nothing())

    return attribute_id


def fetch_column_attribute_column(attr_id: str) -> dict[str, Any] | None:
    """Return ``{id, data_type}`` of the Column owning a ColumnAttribute.

    ``None`` when the attribute is missing or has no owning Column. Read on
    its own, ahead of ``update_column_attribute``, so a sample-value edit can
    be refused against the Column's declared type before any metadata is
    written (see ``auto_ontology.server.terms.service.update_column_attribute``).
    """
    rows = store().query_read(
        select(s.catalog_column.c.id, s.catalog_column.c.data_type)
        .select_from(
            s.catalog_column.join(
                s.column__has_attribute,
                s.column__has_attribute.c.column_id == s.catalog_column.c.id,
            )
        )
        .where(s.column__has_attribute.c.attribute_id == attr_id)
        .limit(1)
    )
    return dict(rows[0]) if rows else None


def update_column_attribute(
    attr_id: str,
    term_id: str,
    *,
    name: str | None = None,
    description: str | None = None,
    certified: bool | None = None,
    modified_by: str | None = None,
    touch: bool = False,
) -> dict[str, Any] | None:
    """Update an attribute's metadata and return the context an embed needs.

    ``None`` when the attribute does not exist *or* is not a property of
    *term_id*. The pairing is the point: the caller has both ids from a URL, and
    accepting a mismatched pair would let one term's request edit another's
    attribute.

    Every field is coalesced, so omitting one leaves it alone rather than
    nulling it — this is a PATCH, not a PUT.

    **A rename can fail.** ``name`` is part of the five-part merge key, which
    is a unique constraint, so renaming onto an existing key raises
    ``IntegrityError``. Left to surface rather than caught: the constraint is
    describing a genuine conflict between two attributes, and swallowing it
    would leave a duplicate no read can choose between.
    """
    owned = (
        select(literal(1))
        .where(
            s.column_attribute__term.c.attribute_id == attr_id,
            s.column_attribute__term.c.term_id == term_id,
        )
        .exists()
    )
    values: dict[str, Any] = {
        "name": func.coalesce(name, s.column_attribute.c.name),
        "description": func.coalesce(description, s.column_attribute.c.description),
        "certified": func.coalesce(certified, s.column_attribute.c.certified),
    }
    if touch:
        values["modified"] = func.now()
        values["modified_by"] = modified_by
    updated = store().query_write(
        update(s.column_attribute)
        .where(s.column_attribute.c.id == attr_id, owned)
        .values(**values)
        .returning(s.column_attribute.c.id)
    )
    if not updated:
        return None

    # An attribute reaches at most one column, but order the pick anyway so
    # repeated calls agree with each other.
    rows = store().query_read(
        select(
            s.column_attribute.c.id,
            s.column_attribute.c.name,
            s.column_attribute.c.description,
            s.column_attribute.c.term_name,
            s.column_attribute.c.source_column,
            review_status().label("review_status"),
            s.catalog_column.c.id.label("column_id"),
            s.catalog_column.c.description.label("column_description"),
            s.catalog_column.c.sample_values,
            attribute_family_prefix(s.column_attribute.c.id).label("family_prefix"),
            s.term.c.id.label("term_id"),
            s.term.c.synonyms.label("term_synonyms"),
            s.catalog_database.c.name.label("database_name"),
        )
        .select_from(
            with_review(
                s.column_attribute.join(
                    s.column_attribute__term,
                    s.column_attribute__term.c.attribute_id == s.column_attribute.c.id,
                )
            )
            .join(s.term, s.term.c.id == s.column_attribute__term.c.term_id)
            .outerjoin(
                s.column__has_attribute,
                s.column__has_attribute.c.attribute_id == s.column_attribute.c.id,
            )
            .outerjoin(
                s.catalog_column,
                s.catalog_column.c.id == s.column__has_attribute.c.column_id,
            )
            .outerjoin(
                s.catalog_table, s.catalog_table.c.id == s.catalog_column.c.table_id
            )
            .outerjoin(
                s.catalog_schema, s.catalog_schema.c.id == s.catalog_table.c.schema_id
            )
            .outerjoin(
                s.catalog_database,
                s.catalog_database.c.id == s.catalog_schema.c.database_id,
            )
        )
        .where(s.column_attribute.c.id == attr_id, s.term.c.id == term_id)
        .order_by(s.catalog_column.c.id)
        .limit(1)
    )
    if not rows:
        return None
    return {**rows[0], "certified": rows[0]["review_status"] in CERTIFIED_STATUSES}


def find_column_attribute_by_column_id(column_id: str) -> str | None:
    """The semantic ColumnAttribute a column carries, if any.

    ``LIMIT 1`` over a genuinely one-to-many link, as before. Ordered by id so
    the arbitrary choice is at least a consistent one.
    """
    rows = store().query_read(
        select(s.column_attribute.c.id)
        .select_from(
            s.column__has_attribute.join(
                s.column_attribute,
                s.column_attribute.c.id == s.column__has_attribute.c.attribute_id,
            )
        )
        .where(
            s.column__has_attribute.c.column_id == column_id,
            s.column_attribute.c.source == SEMANTIC_SOURCE,
        )
        .order_by(s.column_attribute.c.id)
        .limit(1)
    )
    return rows[0]["id"] if rows else None


def _is_pii_tagged_column() -> Any:
    """A correlated predicate for statements selecting catalog columns."""
    return (
        select(literal(1))
        .select_from(s.tag_target.join(s.tag, s.tag.c.id == s.tag_target.c.tag_id))
        .where(
            s.tag_target.c.column_id == s.catalog_column.c.id,
            func.lower(func.trim(s.tag.c.name)) == PII_TAG_NAME.lower(),
        )
        .exists()
    )


def fetch_attr_sample_values(attr_ids: list[str]) -> dict[str, list[str]]:
    """Profiled sample values of each attribute's owning column, keyed by attribute id.

    The owning column is the one linked by ``HAS_ATTRIBUTE``. Values are the
    column's persisted ``sample_values``: the full distinct set for a
    low-cardinality text column, the most common few otherwise, so a value that
    is absent here may still exist in the warehouse. PII-tagged columns and
    empty profiles are left out, including samples stored before a column was
    tagged.

    Returns ``{}`` on failure rather than raising, like its neighbours: this
    only widens what counts as covered.
    """
    if not attr_ids:
        return {}
    statement = (
        select(
            s.column__has_attribute.c.attribute_id,
            s.catalog_column.c.sample_values,
        )
        .select_from(
            s.column__has_attribute.join(
                s.catalog_column,
                s.catalog_column.c.id == s.column__has_attribute.c.column_id,
            )
        )
        .where(s.column__has_attribute.c.attribute_id.in_(list(attr_ids)))
        .where(
            s.catalog_column.c.sample_values.is_not(None),
            ~_is_pii_tagged_column(),
        )
    )
    try:
        rows = store().query_read(statement)
    except Exception:
        logger.warning("fetch_attr_sample_values: query failed", exc_info=True)
        return {}

    result: dict[str, list[str]] = {}
    for row in rows:
        values = stringify_sample_values(row["sample_values"])
        if values:
            result.setdefault(row["attribute_id"], []).extend(values)
    return result


def fetch_attr_column_contexts(
    attr_ids: list[str],
    *,
    database_name: str | None,
) -> dict[str, dict]:
    """Catalog context for each attribute id, keyed by that id.

    **Reads SEMANTIC_FK backwards**, and is the reason the stored direction and
    the traversal direction have to be kept apart: it binds an attribute and
    finds the columns pointing *at* it. ``join_path_edge`` deliberately omits
    that row, so this queries :data:`~auto_ontology.dal.schema.column__semantic_fk`
    directly.

    Returns ``{}`` on failure rather than raising — this decorates results, and
    losing the decoration beats losing the result.

    One entry per attribute even though an attribute may be referenced by many
    columns: **the owning column wins** — the one linked by ``HAS_ATTRIBUTE``
    rather than one merely pointing at the attribute through ``SEMANTIC_FK``.

    That distinction matters. The attribute *describes* its owning column, so
    returning a referencing column's name and table as the attribute's context
    is simply wrong.
    """
    if not attr_ids:
        return {}

    # The database filter lives in the JOIN condition, not the WHERE. In the
    # WHERE it would delete the attribute's row outright when its column belongs
    # to another database. On the join it leaves the attribute in place with a
    # null database, and the empty-string defaults below take over. Callers read
    # these keys directly, so the difference would show up as a missing entry
    # rather than an error.
    database_join = s.catalog_database.c.id == s.catalog_schema.c.database_id
    if database_name is not None:
        database_join = and_(database_join, s.catalog_database.c.name == database_name)

    # 0 for the owning link, 1 for a referencing one -- the sort key that makes
    # "which column describes this attribute" a decision rather than an accident.
    link = (
        select(
            s.column__has_attribute.c.attribute_id,
            s.column__has_attribute.c.column_id,
            literal(0).label("rank"),
        )
        .union(
            select(
                s.column__semantic_fk.c.attribute_id,
                s.column__semantic_fk.c.column_id,
                literal(1).label("rank"),
            )
        )
        .subquery("link")
    )
    statement = (
        select(
            s.column_attribute.c.id.label("attr_id"),
            s.column_attribute.c.name.label("attr_name"),
            s.column_attribute.c.description.label("attr_description"),
            s.column_attribute.c.datatype.label("datatype"),
            s.catalog_column.c.id.label("col_id"),
            s.catalog_column.c.name.label("col_name"),
            s.catalog_table.c.id.label("table_id"),
            s.catalog_table.c.name.label("table_name"),
            s.catalog_table.c.description.label("table_description"),
            s.catalog_schema.c.name.label("schema_name"),
            s.catalog_database.c.name.label("database_name"),
            s.term.c.name.label("term_name"),
        )
        .select_from(
            s.column_attribute.outerjoin(
                link, link.c.attribute_id == s.column_attribute.c.id
            )
            .outerjoin(s.catalog_column, s.catalog_column.c.id == link.c.column_id)
            .outerjoin(
                s.catalog_table, s.catalog_table.c.id == s.catalog_column.c.table_id
            )
            .outerjoin(
                s.catalog_schema, s.catalog_schema.c.id == s.catalog_table.c.schema_id
            )
            .outerjoin(s.catalog_database, database_join)
            .outerjoin(
                s.column_attribute__term,
                s.column_attribute__term.c.attribute_id == s.column_attribute.c.id,
            )
            .outerjoin(s.term, s.term.c.id == s.column_attribute__term.c.term_id)
        )
        .where(s.column_attribute.c.id.in_(list(attr_ids)))
        .order_by(s.column_attribute.c.id, link.c.rank, s.catalog_column.c.id)
    )
    try:
        rows = store().query_read(statement)
    except Exception:
        logger.warning("fetch_attr_column_contexts: query failed", exc_info=True)
        return {}

    # First row per attribute wins, and the ORDER BY above put the owning
    # column first. `setdefault` rather than a comprehension, which would keep
    # the last.
    result: dict[str, dict] = {}
    for row in rows:
        if not row["attr_id"]:
            continue
        result.setdefault(
            row["attr_id"],
            {
                "attr_name": row["attr_name"] or "",
                "attr_description": row["attr_description"] or "",
                "col_id": row["col_id"],
                "col_name": row["col_name"] or "",
                "table_id": row["table_id"],
                "table_name": row["table_name"] or "",
                "table_description": row["table_description"] or "",
                "schema_name": row["schema_name"] or "",
                "database_name": row["database_name"] or "",
                "term_name": row["term_name"] or "",
                "datatype": row["datatype"] or "",
            },
        )
    return result


# ---------------------------------------------------------------------------
# Column lookup by name (for verifying a join predicate already written in SQL)
# ---------------------------------------------------------------------------


def column_participates_in_semantic_fk(col_id: str) -> bool:
    """Whether *col_id* is already known to the FK graph, on either side.

    True if the column is itself an FK-holder (outgoing ``SEMANTIC_FK``) or is
    the referenced/identity side of one (its own ``ColumnAttribute``, via
    ``HAS_ATTRIBUTE``, is the target of some other column's ``SEMANTIC_FK``).
    Used to scope the join-path check to columns ingestion already treats as
    FK-shaped, rather than flagging arbitrary equality joins (date ranges,
    status matches, business logic) the catalog was never meant to model.
    """
    if not col_id:
        return False
    direct = (
        select(literal(1)).where(s.column__semantic_fk.c.column_id == col_id).exists()
    )
    via_attribute = (
        select(literal(1))
        .select_from(
            s.column__has_attribute.join(
                s.column__semantic_fk,
                s.column__semantic_fk.c.attribute_id
                == s.column__has_attribute.c.attribute_id,
            )
        )
        .where(s.column__has_attribute.c.column_id == col_id)
        .exists()
    )
    rows = store().query_read(select(or_(direct, via_attribute).label("participates")))
    return bool(rows and rows[0]["participates"])


# ---------------------------------------------------------------------------
# SEMANTIC_FK
# ---------------------------------------------------------------------------


def find_unlinked_fk_columns(
    database_name: str | None = None,
    *,
    excluded_table_ids: frozenset[str] = frozenset(),
) -> list[dict[str, Any]]:
    """Columns carrying neither a SEMANTIC_FK nor a HAS_ATTRIBUTE link.

    A column flagged ``is_not_useful`` never has an attribute by design, so it
    is left out rather than offered as an FK source or attached later.

    The work list for FK resolution. Scoped to one database when asked, for the
    same reason as ``fetch_all_tables_without_term``: several databases share a
    store, and a compile pass tags its output with one database's name.

    When *database_name* is provided, only columns belonging to that database
    are returned. Multiple databases can be co-resident in the same store, so
    scoping keeps each compile pass' FK-resolution isolated to a single
    database. When omitted, every unlinked FK column is returned.

    Defer columns on excluded tables and columns with any declared FK into
    an excluded table until those tables have had another chance to compile.

    ``fk_target_col_id`` comes from an outer join, so a column with no declared
    foreign key still appears with ``None`` — those are exactly the ones the
    semantic resolver is for.
    """
    statement = (
        select(
            s.catalog_column.c.id,
            s.catalog_column.c.name,
            s.catalog_column.c.description,
            s.catalog_column.c.sample_values,
            s.catalog_column.c.distinct_values,
            s.catalog_column.c.data_type,
            s.catalog_column.c.is_unique,
            s.catalog_table.c.id.label("table_id"),
            s.catalog_table.c.name.label("table_name"),
            s.catalog_schema.c.name.label("schema_name"),
            s.column__foreign_key.c.target_column_id.label("fk_target_col_id"),
        )
        .select_from(
            s.catalog_column.join(
                s.catalog_table, s.catalog_table.c.id == s.catalog_column.c.table_id
            )
            .join(
                s.catalog_schema,
                s.catalog_schema.c.id == s.catalog_table.c.schema_id,
            )
            .outerjoin(
                s.column__foreign_key,
                s.column__foreign_key.c.source_column_id == s.catalog_column.c.id,
            )
        )
        .where(
            ~s.catalog_column.c.is_not_useful,
            ~select(s.column__semantic_fk.c.attribute_id)
            .where(s.column__semantic_fk.c.column_id == s.catalog_column.c.id)
            .exists(),
            ~select(s.column__has_attribute.c.attribute_id)
            .where(s.column__has_attribute.c.column_id == s.catalog_column.c.id)
            .exists(),
        )
    )
    if database_name is not None:
        statement = statement.where(
            s.catalog_schema.c.database_id.in_(
                select(s.catalog_database.c.id).where(
                    s.catalog_database.c.name == database_name
                )
            )
        )

    if excluded_table_ids:
        excluded = any_(
            literal(sorted(excluded_table_ids), ARRAY(s.catalog_column.c.table_id.type))
        )
        declared_fk = s.column__foreign_key.alias("declared_fk_to_excluded_table")
        target = s.catalog_column.alias("excluded_fk_target")
        statement = statement.where(
            ~(s.catalog_column.c.table_id == excluded),
            ~select(literal(1))
            .select_from(
                declared_fk.join(target, declared_fk.c.target_column_id == target.c.id)
            )
            .where(
                declared_fk.c.source_column_id == s.catalog_column.c.id,
                target.c.table_id == excluded,
            )
            .exists(),
        )

    return [dict(r) for r in store().query_read(statement)]


def not_useful_column_ids(column_ids: list[str]) -> set[str]:
    """The subset of *column_ids* flagged ``is_not_useful``."""
    ids = sorted({column_id for column_id in column_ids if column_id})
    flagged: set[str] = set()
    for offset in range(0, len(ids), IN_QUERY_BATCH):
        rows = store().query_read(
            select(s.catalog_column.c.id).where(
                s.catalog_column.c.id.in_(ids[offset : offset + IN_QUERY_BATCH]),
                s.catalog_column.c.is_not_useful,
            )
        )
        flagged.update(row["id"] for row in rows)
    return flagged


def fetch_value_key_candidates(database_name: str) -> list[dict[str, Any]]:
    """Every column of *database_name* a semantic FK may point at.

    The same targets the vector search allows: a column that owns a
    ColumnAttribute and was profiled unique. One row per column, carrying the
    attribute to link to (the lowest id when it owns several) and its stored
    ``distinct_values``, which is ``None`` until a probe has written them.

    A column tagged ``PII`` is never a candidate, whatever its profile says: a
    candidate without stored values gets them probed from the warehouse.

    Rows carry ``attribute_id``, ``column_id``, ``column_name``, ``data_type``,
    ``distinct_values``, ``table_id``, ``table_name`` and ``schema_name``.
    """
    statement = (
        select(
            func.min(s.column__has_attribute.c.attribute_id).label("attribute_id"),
            s.catalog_column.c.id.label("column_id"),
            s.catalog_column.c.name.label("column_name"),
            s.catalog_column.c.data_type,
            s.catalog_column.c.distinct_values,
            s.catalog_table.c.id.label("table_id"),
            s.catalog_table.c.name.label("table_name"),
            s.catalog_schema.c.name.label("schema_name"),
        )
        .select_from(
            s.column__has_attribute.join(
                s.catalog_column,
                s.catalog_column.c.id == s.column__has_attribute.c.column_id,
            )
            .join(s.catalog_table, s.catalog_table.c.id == s.catalog_column.c.table_id)
            .join(
                s.catalog_schema, s.catalog_schema.c.id == s.catalog_table.c.schema_id
            )
            .join(
                s.catalog_database,
                s.catalog_database.c.id == s.catalog_schema.c.database_id,
            )
        )
        .where(
            s.catalog_database.c.name == database_name,
            s.catalog_column.c.is_unique.is_(True),
            ~s.catalog_column.c.is_not_useful,
            ~_is_pii_tagged_column(),
        )
        .group_by(
            s.catalog_column.c.id,
            s.catalog_table.c.id,
            s.catalog_schema.c.name,
        )
        .order_by(s.catalog_table.c.name, s.catalog_column.c.name)
    )
    return [dict(row) for row in store().query_read(statement)]


def _compile_may_delete(attribute: Any) -> Any:
    """A semantic attribute nobody certified or edited."""
    return and_(
        attribute.c.source == SEMANTIC_SOURCE,
        attribute.c.certified.is_(False),
        attribute.c.modified.is_(None),
    )


def fetch_extension_candidates(database_name: str) -> list[dict[str, Any]]:
    """Every Term-bearing table of *database_name* keyed by one attributed column.

    One row per table whose ``pk`` names exactly one column, when that column
    owns a ColumnAttribute and is not the source of a declared foreign key — a
    key that is already a declared FK is resolved as one without help. These
    are the tables extension-table detection compares with one another: any of
    them may be a parent, and one with ``protected`` false may be demoted.

    ``attribute_ids`` lists the column's semantic attributes nobody certified
    or edited. ``protected`` is true when the column owns any other attribute,
    which a compile must not delete. ``key_attribute_id`` is the lowest id of
    all the column's attributes, the one a table extending this one references.
    Rows also carry ``table_id``, ``table_name``, ``schema_id``,
    ``schema_name``, ``description``, ``pk_column_id``, ``pk_column``,
    ``data_type`` and ``distinct_values``.
    """
    attribute = s.column_attribute
    deletable = _compile_may_delete(attribute)
    declared_fk = (
        select(literal(1))
        .where(s.column__foreign_key.c.source_column_id == s.catalog_column.c.id)
        .exists()
    )
    has_term = (
        select(literal(1))
        .where(s.table__term.c.table_id == s.catalog_table.c.id)
        .exists()
    )
    statement = (
        select(
            s.catalog_table.c.id.label("table_id"),
            s.catalog_table.c.name.label("table_name"),
            s.catalog_table.c.schema_id,
            s.catalog_schema.c.name.label("schema_name"),
            s.catalog_table.c.description,
            s.catalog_column.c.id.label("pk_column_id"),
            s.catalog_column.c.name.label("pk_column"),
            s.catalog_column.c.data_type,
            s.catalog_column.c.distinct_values,
            func.coalesce(
                func.array_agg(
                    aggregate_order_by(attribute.c.id, attribute.c.id)
                ).filter(deletable),
                literal([]),
            ).label("attribute_ids"),
            func.bool_or(~deletable).label("protected"),
            func.min(attribute.c.id).label("key_attribute_id"),
        )
        .select_from(
            s.catalog_table.join(
                s.catalog_schema, s.catalog_schema.c.id == s.catalog_table.c.schema_id
            )
            .join(
                s.catalog_database,
                s.catalog_database.c.id == s.catalog_schema.c.database_id,
            )
            .join(
                s.catalog_column,
                and_(
                    s.catalog_column.c.table_id == s.catalog_table.c.id,
                    s.catalog_column.c.name == s.catalog_table.c.pk[1],
                ),
            )
            .join(
                s.column__has_attribute,
                s.column__has_attribute.c.column_id == s.catalog_column.c.id,
            )
            .join(attribute, attribute.c.id == s.column__has_attribute.c.attribute_id)
        )
        .where(
            s.catalog_database.c.name == database_name,
            func.cardinality(s.catalog_table.c.pk) == 1,
            has_term,
            ~declared_fk,
        )
        .group_by(
            s.catalog_table.c.id,
            s.catalog_schema.c.name,
            s.catalog_column.c.id,
        )
        .order_by(s.catalog_table.c.name)
    )
    return [dict(row) for row in store().query_read(statement)]


def delete_column_attributes(column_id: str, attribute_ids: list[str]) -> list[str]:
    """Delete *column_id*'s given ColumnAttributes; return the ids actually deleted.

    The ids are a compile's earlier read, and a person may have certified or
    edited one since. The statement itself checks again: it deletes nothing
    while the column owns any attribute a compile must not delete, so a key
    is never left half-demoted, and otherwise only the ids still deletable.

    The delete cascades to the attribute's ``HAS_ATTRIBUTE`` and Term links and
    to every ``SEMANTIC_FK`` that referenced it, so the columns on either side
    become unlinked and FK resolution picks them up again.
    """
    if not attribute_ids:
        return []
    attribute = s.column_attribute
    owned = s.column_attribute.alias("owned")
    protected = (
        select(literal(1))
        .select_from(
            s.column__has_attribute.join(
                owned, owned.c.id == s.column__has_attribute.c.attribute_id
            )
        )
        .where(
            s.column__has_attribute.c.column_id == column_id,
            ~_compile_may_delete(owned),
        )
        .exists()
    )
    rows = store().query_write(
        delete(attribute)
        .where(
            attribute.c.id.in_(list(attribute_ids)),
            _compile_may_delete(attribute),
            ~protected,
        )
        .returning(attribute.c.id)
    )
    return [row["id"] for row in rows]


def demote_extension_key(
    column_id: str,
    attribute_ids: list[str],
    parent_attribute_id: str,
    *,
    rationale: str | None = None,
) -> list[str]:
    """Make the key *column_id* a foreign key to *parent_attribute_id*.

    Deletes the key's *attribute_ids* as :func:`delete_column_attributes`
    does, and in the same transaction points the column at the parent's key
    attribute with a ``SEMANTIC_FK``, stored as ``extension_key`` with the
    model's *rationale*. Returns the ids deleted; when none are, no edge is
    written either. Raises ``ValueError``, deleting nothing, when the edge is
    refused.
    """
    evidence = SemanticFkEvidence(method="extension_key", rationale=rationale)
    with write_transaction():
        deleted = delete_column_attributes(column_id, attribute_ids)
        if deleted and not merge_semantic_fk(column_id, parent_attribute_id, evidence):
            raise ValueError(
                f"{column_id} cannot reference {parent_attribute_id}: "
                "different databases"
            )
    return deleted


def fetch_attributes_to_describe(database_name: str) -> list[dict[str, Any]]:
    """Every semantic ColumnAttribute of *database_name* with no description yet.

    One row per attribute, joined to its owning column, table and Term, with
    everything a description is written from: ``attribute_id``,
    ``attribute_name``, ``term_name``, ``term_description``, ``table_id``,
    ``table_name``, ``table_description``, ``column_id``, ``column_name``,
    ``column_description``, ``data_type``, ``sample_values``, ``format`` and
    ``family_prefix``.
    """
    blank = func.trim(func.coalesce(s.column_attribute.c.description, "")) == ""
    statement = (
        select(
            s.column_attribute.c.id.label("attribute_id"),
            s.column_attribute.c.name.label("attribute_name"),
            s.term.c.name.label("term_name"),
            s.term.c.description.label("term_description"),
            s.catalog_table.c.id.label("table_id"),
            s.catalog_table.c.name.label("table_name"),
            s.catalog_table.c.description.label("table_description"),
            s.catalog_column.c.id.label("column_id"),
            s.catalog_column.c.name.label("column_name"),
            s.catalog_column.c.description.label("column_description"),
            s.catalog_column.c.data_type,
            s.catalog_column.c.sample_values,
            s.catalog_column.c.format,
            attribute_family_prefix(s.column_attribute.c.id).label("family_prefix"),
        )
        .select_from(
            s.column_attribute.join(
                s.column__has_attribute,
                s.column__has_attribute.c.attribute_id == s.column_attribute.c.id,
            )
            .join(
                s.catalog_column,
                s.catalog_column.c.id == s.column__has_attribute.c.column_id,
            )
            .join(s.catalog_table, s.catalog_table.c.id == s.catalog_column.c.table_id)
            .join(
                s.catalog_schema, s.catalog_schema.c.id == s.catalog_table.c.schema_id
            )
            .join(
                s.catalog_database,
                s.catalog_database.c.id == s.catalog_schema.c.database_id,
            )
            .join(
                s.column_attribute__term,
                s.column_attribute__term.c.attribute_id == s.column_attribute.c.id,
            )
            .join(s.term, s.term.c.id == s.column_attribute__term.c.term_id)
        )
        .where(
            s.catalog_database.c.name == database_name,
            s.column_attribute.c.source == SEMANTIC_SOURCE,
            blank,
        )
        .order_by(s.catalog_table.c.name, s.catalog_column.c.ordinal_position)
    )
    return [dict(row) for row in store().query_read(statement)]


def fetch_semantic_fk_ends(database_name: str) -> list[dict[str, Any]]:
    """Both ends of every SEMANTIC_FK whose source column is in *database_name*.

    Rows carry ``source_column_id``, ``source_table_name``,
    ``source_column_name``, ``target_attribute_id``, ``target_table_name`` and
    ``target_column_name`` — the target being the column that owns the
    referenced attribute.
    """
    source_column = s.catalog_column.alias("fk_end_source_column")
    source_table = s.catalog_table.alias("fk_end_source_table")
    source_schema = s.catalog_schema.alias("fk_end_source_schema")
    target_column = s.catalog_column.alias("fk_end_target_column")
    target_table = s.catalog_table.alias("fk_end_target_table")
    statement = (
        select(
            source_column.c.id.label("source_column_id"),
            source_table.c.name.label("source_table_name"),
            source_column.c.name.label("source_column_name"),
            s.column__semantic_fk.c.attribute_id.label("target_attribute_id"),
            target_table.c.name.label("target_table_name"),
            target_column.c.name.label("target_column_name"),
        )
        .select_from(
            s.column__semantic_fk.join(
                source_column, source_column.c.id == s.column__semantic_fk.c.column_id
            )
            .join(source_table, source_table.c.id == source_column.c.table_id)
            .join(source_schema, source_schema.c.id == source_table.c.schema_id)
            .join(
                s.catalog_database,
                s.catalog_database.c.id == source_schema.c.database_id,
            )
            .join(
                s.column__has_attribute,
                s.column__has_attribute.c.attribute_id
                == s.column__semantic_fk.c.attribute_id,
            )
            .join(
                target_column,
                target_column.c.id == s.column__has_attribute.c.column_id,
            )
            .join(target_table, target_table.c.id == target_column.c.table_id)
        )
        .where(s.catalog_database.c.name == database_name)
        .order_by(source_table.c.name, source_column.c.name)
    )
    return [dict(row) for row in store().query_read(statement)]


def store_attribute_descriptions(descriptions: dict[str, str]) -> int:
    """Write descriptions onto attributes that still have none.

    Keyed by attribute id. An attribute described in the meantime — by a person
    editing it while a compile runs — keeps its description. Returns the number
    of attributes written.
    """
    if not descriptions:
        return 0
    attribute = s.column_attribute
    rows = store().query_write(
        update(attribute)
        .where(
            attribute.c.id.in_(list(descriptions)),
            func.trim(func.coalesce(attribute.c.description, "")) == "",
        )
        .values(
            description=case(
                {
                    attr_id: literal(text, attribute.c.description.type)
                    for attr_id, text in descriptions.items()
                },
                value=attribute.c.id,
                else_=attribute.c.description,
            )
        )
        .returning(attribute.c.id)
    )
    return len(rows)


def _same_database(src_column_id: str, tgt_attr_id: str) -> bool:
    """Whether *src_column_id* and *tgt_attr_id* belong to the same database."""
    col_ctx = fetch_col_table_contexts([src_column_id])
    attr_ctx = fetch_attr_column_contexts([tgt_attr_id], database_name=None)
    col_db = col_ctx.get(src_column_id, {}).get("database_name")
    attr_db = attr_ctx.get(tgt_attr_id, {}).get("database_name")
    return bool(col_db) and col_db == attr_db


def _involves_not_useful_column(src_column_id: str, tgt_attr_id: str) -> bool:
    """Whether the source column or a column of the target attribute is not useful."""
    target_columns = select(s.column__has_attribute.c.column_id).where(
        s.column__has_attribute.c.attribute_id == tgt_attr_id
    )
    statement = (
        select(literal(1))
        .select_from(s.catalog_column)
        .where(
            s.catalog_column.c.is_not_useful,
            or_(
                s.catalog_column.c.id == src_column_id,
                s.catalog_column.c.id.in_(target_columns),
            ),
        )
        .limit(1)
    )
    return bool(store().query_read(statement))


@dataclass(frozen=True)
class SemanticFkEvidence:
    """How a SEMANTIC_FK edge was arrived at, stored on the edge.

    ``method`` is one of ``declared`` (a database constraint), ``llm_pick``
    (the model's pick among vector-search hits, not checked against values),
    ``value_confirmed`` (a vector-search hit whose key holds the FK's values),
    ``value_match`` (the model's pick among keys found by values alone),
    ``meaning_judged`` (the key holds nearly every value in the FK's range, so
    its values prove nothing, and the model judged names and descriptions
    alone; ``rationale`` is that judgement's reason) or ``extension_key`` (the
    model judged the column's table an extension of the target's, and
    :func:`demote_extension_key` made its key reference the target's).
    The other fields are whatever that method measured; ``None`` means it
    measured nothing of that kind. ``join_verified`` is ``True`` when joining
    the two columns in the warehouse returned a row, and ``None`` when that
    check did not run; an edge whose join returns nothing is never stored.
    """

    method: str
    containment: float | None = None
    vector_distance: float | None = None
    join_verified: bool | None = None
    rationale: str | None = None


#: SEMANTIC_FK methods, best supported first. An edge with no recorded method,
#: written before methods were, ranks after all of them.
SEMANTIC_FK_METHOD_ORDER = (
    "declared",
    "extension_key",
    "value_confirmed",
    "value_match",
    "meaning_judged",
    "llm_pick",
)

SemanticFkRank = tuple[int, bool, float, float]

_DATA_BACKED_SEMANTIC_FK_METHODS = frozenset(
    {"declared", "extension_key", "value_confirmed", "value_match"}
)


def semantic_fk_is_data_backed(method: str | None) -> bool:
    """Whether the data backs a SEMANTIC_FK edge found by *method*.

    A declared key, a shared primary key, or values the referenced key holds
    do. A meaning judgement over values that proved nothing does not, nor a
    model's pick whose values were never compared, even when its join
    returned a row (``join_verified``): one shared value is not a key
    relationship. Nor does an edge stored before methods were recorded.
    """
    return method in _DATA_BACKED_SEMANTIC_FK_METHODS


def semantic_fk_rank(
    method: str | None,
    containment: float | None = None,
    vector_distance: float | None = None,
    join_verified: bool | None = None,
) -> SemanticFkRank:
    """How well a SEMANTIC_FK edge's evidence supports it, as a sort key.

    Lower is better. Edges order by method (:data:`SEMANTIC_FK_METHOD_ORDER`),
    then a checked join before an unchecked one, then higher containment, then
    smaller vector distance. A measure an edge lacks sorts after every value of
    it.
    """
    try:
        tier = SEMANTIC_FK_METHOD_ORDER.index(method or "")
    except ValueError:
        tier = len(SEMANTIC_FK_METHOD_ORDER)
    return (
        tier,
        join_verified is not True,
        -containment if containment is not None else 1.0,
        vector_distance if vector_distance is not None else math.inf,
    )


def merge_semantic_fk(
    src_column_id: str,
    tgt_attr_id: str,
    evidence: SemanticFkEvidence | None = None,
) -> bool:
    """Point a column at the attribute it references. Idempotent.

    Refuses — writes nothing, returns ``False`` — when the two belong to
    different ingested databases. This is the one place a ``SEMANTIC_FK``
    edge is created, so it is the one place that has to enforce that it never
    crosses a database boundary: a path built from such an edge would later
    name a table that doesn't exist in the query's target database. Enforcing
    it here, rather than in each caller, means every writer — compilation,
    test fixtures, dev tooling — gets the guarantee for free instead of having
    to remember to check first.

    Refuses as well when either end is a column flagged ``is_not_useful``.

    *evidence* is stored with a new edge only; an existing edge keeps the
    evidence it was written with.
    """
    if not _same_database(src_column_id, tgt_attr_id):
        logger.warning(
            "merge_semantic_fk: refusing cross-database edge %s -> %s",
            src_column_id,
            tgt_attr_id,
        )
        return False
    if _involves_not_useful_column(src_column_id, tgt_attr_id):
        logger.info(
            "merge_semantic_fk: refusing edge %s -> %s on a not-useful column",
            src_column_id,
            tgt_attr_id,
        )
        return False
    store().query_write(
        insert(s.column__semantic_fk)
        .values(
            column_id=src_column_id,
            attribute_id=tgt_attr_id,
            **(asdict(evidence) if evidence else {}),
        )
        .on_conflict_do_nothing()
    )
    return True


def fetch_semantic_fk_join_groups(database_name: str) -> list[dict[str, Any]]:
    """Return semantic FKs with the context needed to choose one join default."""
    source_column = s.catalog_column.alias("join_default_source_column")
    source_table = s.catalog_table.alias("join_default_source_table")
    source_schema = s.catalog_schema.alias("join_default_source_schema")
    source_database = s.catalog_database.alias("join_default_source_database")
    target_column = s.catalog_column.alias("join_default_target_column")
    target_table = s.catalog_table.alias("join_default_target_table")
    target_schema = s.catalog_schema.alias("join_default_target_schema")

    statement = (
        select(
            source_table.c.id.label("source_table_id"),
            source_table.c.name.label("source_table_name"),
            source_table.c.description.label("source_table_description"),
            source_schema.c.name.label("source_schema_name"),
            source_column.c.id.label("source_column_id"),
            source_column.c.name.label("source_column_name"),
            source_column.c.description.label("source_column_description"),
            s.column__semantic_fk.c.attribute_id.label("target_attribute_id"),
            s.column_attribute.c.name.label("target_attribute_name"),
            s.column_attribute.c.description.label("target_attribute_description"),
            target_table.c.id.label("target_table_id"),
            target_table.c.name.label("target_table_name"),
            target_table.c.description.label("target_table_description"),
            target_schema.c.name.label("target_schema_name"),
            target_column.c.id.label("target_column_id"),
            target_column.c.name.label("target_column_name"),
            target_column.c.description.label("target_column_description"),
            s.column__semantic_fk.c.use_in_join_paths,
            select(literal(1))
            .where(
                s.column__foreign_key.c.source_column_id == source_column.c.id,
                s.column__foreign_key.c.target_column_id == target_column.c.id,
            )
            .exists()
            .label("is_declared_fk"),
        )
        .select_from(
            s.column__semantic_fk.join(
                source_column,
                source_column.c.id == s.column__semantic_fk.c.column_id,
            )
            .join(source_table, source_table.c.id == source_column.c.table_id)
            .join(source_schema, source_schema.c.id == source_table.c.schema_id)
            .join(
                source_database,
                source_database.c.id == source_schema.c.database_id,
            )
            .join(
                s.column_attribute,
                s.column_attribute.c.id == s.column__semantic_fk.c.attribute_id,
            )
            .join(
                s.column__has_attribute,
                s.column__has_attribute.c.attribute_id
                == s.column__semantic_fk.c.attribute_id,
            )
            .join(
                target_column,
                target_column.c.id == s.column__has_attribute.c.column_id,
            )
            .join(target_table, target_table.c.id == target_column.c.table_id)
            .join(target_schema, target_schema.c.id == target_table.c.schema_id)
        )
        .where(source_database.c.name == database_name)
        .order_by(
            source_table.c.id,
            s.column__semantic_fk.c.attribute_id,
            func.lower(source_column.c.name),
            source_column.c.id,
        )
    )
    return [dict(row) for row in store().query_read(statement)]


def set_semantic_fk_join_defaults(
    edges: list[tuple[str, str]],
    enabled: set[tuple[str, str]],
) -> None:
    """Atomically enable exactly *enabled* among the ``(column_id, attribute_id)`` *edges*."""
    if not enabled <= set(edges):
        raise ValueError("Enabled semantic FKs must be among the edges being set")
    if not edges:
        return
    edge_key = tuple_(
        s.column__semantic_fk.c.column_id, s.column__semantic_fk.c.attribute_id
    )
    statement = (
        update(s.column__semantic_fk)
        .where(edge_key.in_(sorted(set(edges))))
        .values(
            use_in_join_paths=(
                edge_key.in_(sorted(enabled)) if enabled else literal(False)
            )
        )
    )
    with write_transaction():
        store().query_write(statement)


def _column_path_select(link_table):
    """Column with its full catalog path, joined through *link_table*."""
    return select(
        link_table.c.attribute_id.label("attr_id"),
        s.catalog_column.c.id,
        s.catalog_column.c.name.label("column_name"),
        s.catalog_table.c.id.label("table_id"),
        s.catalog_table.c.name.label("table_name"),
        s.catalog_schema.c.id.label("schema_id"),
        s.catalog_database.c.id.label("db_id"),
    ).select_from(
        link_table.join(
            s.catalog_column, s.catalog_column.c.id == link_table.c.column_id
        )
        .join(s.catalog_table, s.catalog_table.c.id == s.catalog_column.c.table_id)
        .join(s.catalog_schema, s.catalog_schema.c.id == s.catalog_table.c.schema_id)
        .join(
            s.catalog_database,
            s.catalog_database.c.id == s.catalog_schema.c.database_id,
        )
    )


def _column_path_dict(row: dict[str, Any]) -> dict[str, Any]:
    """The API's column-ref shape: path ids for navigation, names for display."""
    return {
        "id": row["id"],
        "column_name": row["column_name"],
        "table_id": row["table_id"],
        "table_name": row["table_name"],
        "schema_id": row["schema_id"],
        "db_id": row["db_id"],
    }


def fetch_column_attribute_columns_map(
    attr_ids: list[str],
) -> dict[str, dict[str, Any]]:
    """``attr_id -> {primary_column, referenced_columns}``.

    The primary column *has* the attribute; the referenced columns point at it.
    Every requested id gets an entry, defaulted rather than omitted, so callers
    need no ``.get`` dance.

    ``primary_column`` keeps the **first** row and ignores later ones, ordered
    by column id so "first" is the same first each time.
    """
    if not attr_ids:
        return {}

    ids = list(attr_ids)
    primary = store().query_read(
        _column_path_select(s.column__has_attribute)
        .where(s.column__has_attribute.c.attribute_id.in_(ids))
        .order_by(s.catalog_column.c.id)
    )
    referenced = store().query_read(
        _column_path_select(s.column__semantic_fk)
        .where(s.column__semantic_fk.c.attribute_id.in_(ids))
        .order_by(s.catalog_table.c.name, s.catalog_column.c.name)
    )

    result: dict[str, dict[str, Any]] = {
        attr_id: {"primary_column": None, "referenced_columns": []} for attr_id in ids
    }
    for row in primary:
        entry = result.get(row["attr_id"])
        if entry is not None and entry["primary_column"] is None:
            entry["primary_column"] = _column_path_dict(row)
    for row in referenced:
        entry = result.get(row["attr_id"])
        if entry is not None:
            entry["referenced_columns"].append(_column_path_dict(row))
    return result


# ---------------------------------------------------------------------------
# Join path traversal
# ---------------------------------------------------------------------------

_fk_column = s.catalog_column.alias("join_fk_column")
_fk_table = s.catalog_table.alias("join_fk_table")
_fk_schema = s.catalog_schema.alias("join_fk_schema")
_owner_column = s.catalog_column.alias("join_owner_column")
_owner_table = s.catalog_table.alias("join_owner_table")
_owner_schema = s.catalog_schema.alias("join_owner_schema")


def _identifies_rows(column: FromClause, table: FromClause) -> ColumnElement[bool]:
    """Whether *column*'s value names one row of *table*.

    True for a column of the table's declared primary key, and for a column
    profiled unique whose sample repeated no value (``distinct_ratio`` of 1).
    ``is_unique`` alone is not enough: profiling can set it on a column whose
    sample later showed a repeat, and the ratio is the measured fact.
    """
    return or_(
        column.c.name == any_(table.c.pk),
        and_(column.c.is_unique.is_(True), column.c.distinct_ratio >= 1.0),
    )


_SEMANTIC_TABLE_EDGES = (
    select(
        _fk_table.c.id.label("fk_table_id"),
        _fk_column.c.id.label("fk_column_id"),
        _owner_table.c.id.label("owner_table_id"),
        _owner_column.c.id.label("owner_column_id"),
        _identifies_rows(_owner_column, _owner_table).label("owner_is_key"),
        s.column__semantic_fk.c.method,
        s.column__semantic_fk.c.containment,
        s.column__semantic_fk.c.vector_distance,
        s.column__semantic_fk.c.join_verified,
    )
    .select_from(
        s.column__semantic_fk.join(
            _fk_column,
            _fk_column.c.id == s.column__semantic_fk.c.column_id,
        )
        .join(_fk_table, _fk_table.c.id == _fk_column.c.table_id)
        .join(_fk_schema, _fk_schema.c.id == _fk_table.c.schema_id)
        .join(
            s.column__has_attribute,
            s.column__has_attribute.c.attribute_id
            == s.column__semantic_fk.c.attribute_id,
        )
        .join(
            _owner_column,
            _owner_column.c.id == s.column__has_attribute.c.column_id,
        )
        .join(_owner_table, _owner_table.c.id == _owner_column.c.table_id)
        .join(_owner_schema, _owner_schema.c.id == _owner_table.c.schema_id)
    )
    .where(
        _fk_schema.c.database_id == bindparam("database_id"),
        _owner_schema.c.database_id == bindparam("database_id"),
        s.column__semantic_fk.c.use_in_join_paths.is_(True),
    )
    .distinct()
)


def _find_table_join_hops(
    anchor_table_id: str,
    dest_table_id: str,
    database_id: str,
) -> list[tuple[str, str, str | None]]:
    """Find table-to-table joins, oriented from anchor table to destination.

    Each hop is ``(source_column_id, target_column_id, method)``, the method
    being how the crossed edge was found.

    Each semantic relationship becomes a table edge whose payload is the
    actual FK/owner column pair, letting input column choice be irrelevant.
    The FK -> owner direction is always a real join (that is what a foreign
    key means) and is added both ways. The reverse, owner -> FK, is only
    added when the owner column identifies the owner table's rows: its
    declared primary key, or a column profiled unique with no repeated value
    (:func:`_identifies_rows`), such as a ``uuid`` or natural ``code`` beside
    a surrogate ``id`` key — i.e. a genuine identity, not just any attribute
    two unrelated FK columns happen to share. Without that check, two FK
    columns referencing the same non-identity attribute (e.g. two different
    tables' FKs into a shared status-code column) would read as joinable to
    each other through it, which is a fabricated join: the columns merely
    reference the same thing, not each other. See
    :func:`find_shared_hub_bridge`, which applies the identical discipline
    for the one case this still can't reach (both endpoints are FK columns
    *into* the same identity hub, so there's no forward edge on either side
    to start from).

    Of the shortest routes, the one whose weakest edge is best supported
    (:func:`semantic_fk_rank`) wins. Each table on the way keeps the best
    supported of its shortest routes, so where two routes meet and then share
    their weakest edge, the one better supported before they met wins. When
    every edge ranks alike, the first route found in id order wins, as before
    edges carried evidence.
    """
    rows = store().query_read(
        _SEMANTIC_TABLE_EDGES,
        {"database_id": database_id},
    )
    adjacency: dict[str, list[tuple[str, str, str, SemanticFkRank, str | None]]] = (
        defaultdict(list)
    )
    for row in rows:
        fk_table_id = row["fk_table_id"]
        owner_table_id = row["owner_table_id"]
        if fk_table_id == owner_table_id:
            continue
        rank = semantic_fk_rank(
            row["method"],
            row["containment"],
            row["vector_distance"],
            row["join_verified"],
        )
        method = row["method"]
        adjacency[fk_table_id].append(
            (owner_table_id, row["fk_column_id"], row["owner_column_id"], rank, method)
        )
        if row["owner_is_key"]:
            adjacency[owner_table_id].append(
                (fk_table_id, row["owner_column_id"], row["fk_column_id"], rank, method)
            )
    for edges in adjacency.values():
        # The method can be None beside a str, which don't compare.
        edges.sort(key=lambda edge: edge[:4])

    # Layer by layer, so every shortest route to a table is weighed before the
    # next layer starts from it. A table's entry is its route's weakest edge
    # rank and its hops; ``()`` sorts before every rank.
    Hop = tuple[str, str, str | None]
    best: dict[str, tuple[SemanticFkRank | tuple[()], list[Hop]]] = {
        anchor_table_id: ((), [])
    }
    layer = [anchor_table_id]
    for _ in range((MAX_PATH_DEPTH + 2) // 4):
        reached: dict[str, tuple[SemanticFkRank, list[Hop]]] = {}
        for table_id in layer:
            weakest, hops = best[table_id]
            for (
                next_table_id,
                source_col_id,
                target_col_id,
                rank,
                method,
            ) in adjacency.get(table_id, []):
                if next_table_id in best:
                    continue
                route_weakest = max(weakest, rank)
                if (
                    next_table_id not in reached
                    or route_weakest < reached[next_table_id][0]
                ):
                    reached[next_table_id] = (
                        route_weakest,
                        [*hops, (source_col_id, target_col_id, method)],
                    )
        if dest_table_id in reached:
            return reached[dest_table_id][1]
        if not reached:
            return []
        best.update(reached)
        # Insertion order is discovery order, which the tie-break relies on.
        layer = list(reached)
    return []


class _LazyJoinRoutes:
    """Join routes over one read of the semantic edges, found without ranking the whole graph.

    ``query`` returns what :func:`_find_table_join_hops` returns for the same
    rows. It searches from both ends to find the tables on some shortest
    route (never stepping onto a table with a single incident edge, which no
    route between two other tables passes through), then walks only those
    tables, level by level, ranking and sorting a table's edges when the walk
    first leaves it. The edges stay ranked for later queries on the instance.
    """

    def __init__(self, rows: list[dict]) -> None:
        self._incident: dict[str, list[dict]] = {}
        for row in rows:
            if row["fk_table_id"] != row["owner_table_id"]:
                self._incident.setdefault(row["fk_table_id"], []).append(row)
                self._incident.setdefault(row["owner_table_id"], []).append(row)
        self._edges: dict[
            str, list[tuple[str, str, str, SemanticFkRank, str | None]]
        ] = {}

    def _step(self, table_id: str, forward: bool, endpoint: str) -> list[str]:
        """Tables one edge after (*forward*) or before *table_id*; a table with a
        single incident edge is left out unless it is *endpoint*."""
        found = []
        for row in self._incident[table_id]:
            fk_side = row["fk_table_id"] == table_id
            if fk_side == forward:
                other = row["owner_table_id"] if forward else row["fk_table_id"]
            elif row["owner_is_key"]:
                other = row["fk_table_id"] if forward else row["owner_table_id"]
            else:
                continue
            if other == endpoint or len(self._incident[other]) > 1:
                found.append(other)
        return found

    def _levels(self, source: str, target: str, fuel: int) -> list[list[str]] | None:
        """The tables at each distance on the shortest routes of at most *fuel*
        edges from *source* to *target*, or ``None`` when there is none."""
        dist_from, dist_to = {source: 0}, {target: 0}
        front, back = [source], [target]
        ahead = behind = 0
        while ahead + behind < fuel and front and back:
            forward = len(front) <= len(back)
            seen, other_seen = (dist_from, dist_to) if forward else (dist_to, dist_from)
            level = ahead + 1 if forward else behind + 1
            step = []
            for table_id in front if forward else back:
                for other in self._step(
                    table_id, forward, target if forward else source
                ):
                    if other not in seen:
                        seen[other] = level
                        step.append(other)
            if forward:
                ahead, front = level, step
            else:
                behind, back = level, step
            meet = [table_id for table_id in step if table_id in other_seen]
            if meet:
                break
        else:
            return None
        levels: list[list[str]] = [[] for _ in range(ahead + behind + 1)]
        levels[ahead] = middle = meet
        level = middle
        for k in range(ahead, 0, -1):
            level = list(
                {
                    other: None
                    for table_id in level
                    for other in self._step(table_id, False, source)
                    if dist_from.get(other) == k - 1
                }
            )
            levels[k - 1] = level
        level = middle
        for k in range(behind, 0, -1):
            level = list(
                {
                    other: None
                    for table_id in level
                    for other in self._step(table_id, True, target)
                    if dist_to.get(other) == k - 1
                }
            )
            levels[ahead + behind - k + 1] = level
        return levels

    def _edges_from(
        self, table_id: str
    ) -> list[tuple[str, str, str, SemanticFkRank, str | None]]:
        """*table_id*'s edges, ranked and sorted as in :func:`_find_table_join_hops`."""
        edges = self._edges.get(table_id)
        if edges is None:
            edges = []
            for row in self._incident[table_id]:
                if row["fk_table_id"] == table_id:
                    other = row["owner_table_id"]
                    source_id, target_id = row["fk_column_id"], row["owner_column_id"]
                elif row["owner_is_key"]:
                    other = row["fk_table_id"]
                    source_id, target_id = row["owner_column_id"], row["fk_column_id"]
                else:
                    continue
                rank = semantic_fk_rank(
                    row["method"],
                    row["containment"],
                    row["vector_distance"],
                    row["join_verified"],
                )
                edges.append((other, source_id, target_id, rank, row["method"]))
            # The method can be None beside a str, which don't compare.
            edges.sort(key=lambda edge: edge[:4])
            self._edges[table_id] = edges
        return edges

    def query(
        self, anchor_table_id: str, dest_table_id: str
    ) -> list[tuple[str, str, str | None]]:
        """Table-to-table joins from anchor to destination, as :func:`_find_table_join_hops`."""
        if (
            anchor_table_id == dest_table_id
            or anchor_table_id not in self._incident
            or dest_table_id not in self._incident
        ):
            return []
        levels = self._levels(anchor_table_id, dest_table_id, (MAX_PATH_DEPTH + 2) // 4)
        if levels is None:
            return []
        # The layer walk of _find_table_join_hops, each layer confined to the
        # tables of the next level.
        best: dict[str, tuple[SemanticFkRank | tuple[()], list]] = {
            anchor_table_id: ((), [])
        }
        layer = [anchor_table_id]
        for level in levels[1:]:
            allowed = set(level)
            reached: dict[str, tuple[SemanticFkRank, list]] = {}
            for table_id in layer:
                weakest, hops = best[table_id]
                for next_id, source_id, target_id, rank, method in self._edges_from(
                    table_id
                ):
                    route_weakest = max(weakest, rank)
                    if next_id in allowed and (
                        next_id not in reached or route_weakest < reached[next_id][0]
                    ):
                        reached[next_id] = (
                            route_weakest,
                            [*hops, (source_id, target_id, method)],
                        )
            best.update(reached)
            layer = list(reached)
        return best[dest_table_id][1]


def _table_database_id(table_id: str) -> str | None:
    """The database a table belongs to, for scoping :func:`_find_table_join_hops`."""
    rows = store().query_read(
        select(s.catalog_schema.c.database_id)
        .select_from(
            s.catalog_table.join(
                s.catalog_schema, s.catalog_table.c.schema_id == s.catalog_schema.c.id
            )
        )
        .where(s.catalog_table.c.id == table_id)
    )
    return rows[0]["database_id"] if rows else None


def _name_columns(node_ids: list[str]) -> dict[str, str]:
    if not node_ids:
        return {}
    return {
        r["id"]: r["name"]
        for r in store().query_read(
            select(s.catalog_column.c.id, s.catalog_column.c.name).where(
                s.catalog_column.c.id.in_(node_ids)
            )
        )
    }


def _join_columns(
    node_ids: list[str],
) -> tuple[dict[str, str], dict[str, str], set[str]]:
    """The join columns' names and data types, and those whose values are padded.

    A join on a column whose stored values carry surrounding spaces matches
    only when both sides are trimmed, as ``resolve_semantic_fks`` compared
    them when it confirmed the edge.
    """
    if not node_ids:
        return {}, {}, set()
    rows = []
    for start in range(0, len(node_ids), MAX_BIND_IDS):
        rows += store().query_read(
            select(
                s.catalog_column.c.id,
                s.catalog_column.c.name,
                s.catalog_column.c.data_type,
                s.catalog_column.c.distinct_values,
                s.catalog_column.c.sample_values,
            ).where(s.catalog_column.c.id.in_(node_ids[start : start + MAX_BIND_IDS]))
        )
    names = {r["id"]: r["name"] for r in rows}
    types = {r["id"]: r["data_type"] or "" for r in rows}
    padded = {
        r["id"]
        for r in rows
        if is_padded(parse_sample_values(r["distinct_values"]))
        or is_padded(parse_sample_values(r["sample_values"]))
    }
    return names, types, padded


def _name_tables(node_ids: list[str]) -> dict[str, str]:
    if not node_ids:
        return {}
    return {
        r["id"]: r["name"]
        for r in store().query_read(
            select(s.catalog_table.c.id, s.catalog_table.c.name).where(
                s.catalog_table.c.id.in_(node_ids)
            )
        )
    }


def find_connected_junction_tables(
    table_ids: list[str],
) -> tuple[list[dict], list[list[dict]]]:
    """Return junction tables with a one-hop FK into any supplied table.

    Both declared ``FOREIGN_KEY`` edges and inferred ``SEMANTIC_FK`` edges
    count. Each returned hop contains the exact source and target columns so
    callers can safely expose the added table to SQL generation.
    """
    kept_ids = list(dict.fromkeys(table_id for table_id in table_ids if table_id))
    if not kept_ids:
        return [], []

    junction_column = s.catalog_column.alias("connected_junction_column")
    junction_table = s.catalog_table.alias("connected_junction_table")
    junction_schema = s.catalog_schema.alias("connected_junction_schema")
    target_column = s.catalog_column.alias("connected_target_column")
    target_table = s.catalog_table.alias("connected_target_table")
    target_schema = s.catalog_schema.alias("connected_target_schema")

    declared = (
        select(
            junction_table.c.id.label("junction_table_id"),
            junction_table.c.name.label("junction_table_name"),
            junction_column.c.id.label("source_column_id"),
            target_column.c.id.label("target_column_id"),
        )
        .select_from(
            s.column__foreign_key.join(
                junction_column,
                junction_column.c.id == s.column__foreign_key.c.source_column_id,
            )
            .join(junction_table, junction_table.c.id == junction_column.c.table_id)
            .join(junction_schema, junction_schema.c.id == junction_table.c.schema_id)
            .join(
                target_column,
                target_column.c.id == s.column__foreign_key.c.target_column_id,
            )
            .join(target_table, target_table.c.id == target_column.c.table_id)
            .join(target_schema, target_schema.c.id == target_table.c.schema_id)
        )
        .where(
            junction_table.c.is_junction_table,
            target_table.c.id.in_(kept_ids),
            junction_table.c.id != target_table.c.id,
            junction_schema.c.database_id == target_schema.c.database_id,
        )
    )

    semantic_owner = s.column__has_attribute.alias("connected_semantic_owner")
    semantic = (
        select(
            junction_table.c.id.label("junction_table_id"),
            junction_table.c.name.label("junction_table_name"),
            junction_column.c.id.label("source_column_id"),
            target_column.c.id.label("target_column_id"),
        )
        .select_from(
            s.column__semantic_fk.join(
                junction_column,
                junction_column.c.id == s.column__semantic_fk.c.column_id,
            )
            .join(junction_table, junction_table.c.id == junction_column.c.table_id)
            .join(junction_schema, junction_schema.c.id == junction_table.c.schema_id)
            .join(
                semantic_owner,
                semantic_owner.c.attribute_id == s.column__semantic_fk.c.attribute_id,
            )
            .join(target_column, target_column.c.id == semantic_owner.c.column_id)
            .join(target_table, target_table.c.id == target_column.c.table_id)
            .join(target_schema, target_schema.c.id == target_table.c.schema_id)
        )
        .where(
            junction_table.c.is_junction_table,
            target_table.c.id.in_(kept_ids),
            junction_table.c.id != target_table.c.id,
            junction_schema.c.database_id == target_schema.c.database_id,
            s.column__semantic_fk.c.use_in_join_paths.is_(True),
        )
    )

    try:
        rows = store().query_read(declared.union(semantic))
    except Exception:
        logger.warning(
            "find_connected_junction_tables: query failed for %d table(s)",
            len(kept_ids),
            exc_info=True,
        )
        return [], []

    rows.sort(
        key=lambda row: (
            row["junction_table_name"] or "",
            row["junction_table_id"] or "",
            row["source_column_id"] or "",
            row["target_column_id"] or "",
        )
    )
    column_ids = list(
        dict.fromkeys(
            column_id
            for row in rows
            for column_id in (row["source_column_id"], row["target_column_id"])
        )
    )
    names = _name_columns(column_ids)
    contexts = fetch_col_table_contexts(column_ids)
    junctions: dict[str, dict] = {}
    paths: list[list[dict]] = []
    for row in rows:
        junction_id = row["junction_table_id"]
        source_id = row["source_column_id"]
        target_id = row["target_column_id"]
        source = contexts.get(source_id, {})
        target = contexts.get(target_id, {})
        if not junction_id or not source or not target:
            continue
        junctions.setdefault(
            junction_id,
            {"id": junction_id, "name": row["junction_table_name"] or ""},
        )
        paths.append(
            [
                {
                    "source_database": source.get("database_name", ""),
                    "source_schema": source.get("schema_name", ""),
                    "source_table": source.get("table_name", ""),
                    "source_column": names.get(source_id, ""),
                    "target_database": target.get("database_name", ""),
                    "target_schema": target.get("schema_name", ""),
                    "target_table": target.get("table_name", ""),
                    "target_column": names.get(target_id, ""),
                }
            ]
        )
    return list(junctions.values()), paths


def find_join_path(anchor_col_id: str, dest_col_id: str) -> list[dict]:
    """The shortest semantic join route between the columns' tables.

    The endpoint columns identify the tables to connect; they do not have to be
    the join columns. Returned hops contain the actual columns for each
    adjacent table crossing, and the ``method`` that found its edge.

    ``[]`` when both columns belong to the same table, no semantic route exists,
    either endpoint is missing, or the endpoints belong to different databases.
    """
    return find_join_paths([(anchor_col_id, dest_col_id)])[0]


def find_join_paths(pairs: list[tuple[str, str]]) -> list[list[dict]]:
    """:func:`find_join_path` for each ``(anchor_col_id, dest_col_id)``, in order.

    The endpoints' contexts are fetched once, the semantic edges once per
    database, and the columns of every route are looked up together, so the
    statement count does not grow with the number of pairs. If a database's
    edge read fails, its pairs get ``[]``; a pair whose search fails gets
    ``[]`` alone.
    """
    out: list[list[dict]] = [[] for _ in pairs]
    ids = [col_id for pair in pairs if pair[0] != pair[1] for col_id in pair]
    contexts = fetch_col_table_contexts(list(dict.fromkeys(ids))) if ids else {}
    by_database: dict[str, list[tuple[int, str, str]]] = {}
    for i, (anchor_col_id, dest_col_id) in enumerate(pairs):
        anchor_context = contexts.get(anchor_col_id)
        dest_context = contexts.get(dest_col_id)
        if anchor_col_id == dest_col_id or not anchor_context or not dest_context:
            continue
        if anchor_context["table_id"] == dest_context["table_id"]:
            continue
        if anchor_context["database_id"] != dest_context["database_id"]:
            logger.warning(
                "find_join_path: rejected cross-database path %s -> %s",
                anchor_col_id,
                dest_col_id,
            )
            continue
        by_database.setdefault(anchor_context["database_id"], []).append(
            (i, anchor_context["table_id"], dest_context["table_id"])
        )

    routes: list[tuple[int, list[tuple[str, str, str | None]]]] = []
    for database_id, items in by_database.items():
        try:
            rows = store().query_read(
                _SEMANTIC_TABLE_EDGES, {"database_id": database_id}
            )
            search = _LazyJoinRoutes(rows)
        except Exception:
            logger.warning(
                "find_join_path: query failed for database %s",
                database_id,
                exc_info=True,
            )
            continue
        for i, anchor, dest in items:
            try:
                hop_pairs = search.query(anchor, dest)
            except Exception:
                logger.warning(
                    "find_join_path: query failed for %s -> %s",
                    anchor,
                    dest,
                    exc_info=True,
                )
                continue
            if hop_pairs:
                routes.append((i, hop_pairs))
    if not routes:
        return out

    col_ids = list(
        dict.fromkeys(
            col_id for _, hop_pairs in routes for hop in hop_pairs for col_id in hop[:2]
        )
    )
    names, types, padded = _join_columns(col_ids)
    contexts = fetch_col_table_contexts(col_ids)

    for i, hop_pairs in routes:
        route_contexts = contexts
        if not contexts and len(routes) > 1:
            # The shared read failed; read this route's own, as before batching.
            route_contexts = fetch_col_table_contexts(
                list(dict.fromkeys(col_id for hop in hop_pairs for col_id in hop[:2]))
            )
        for source_id, target_id, method in hop_pairs:
            source_context = route_contexts.get(source_id, {})
            target_context = route_contexts.get(target_id, {})
            out[i].append(
                {
                    "source_database": source_context.get("database_name", ""),
                    "source_schema": source_context.get("schema_name", ""),
                    "source_table": source_context.get("table_name", ""),
                    "source_column": names.get(source_id, ""),
                    "source_type": types.get(source_id, ""),
                    "target_database": target_context.get("database_name", ""),
                    "target_schema": target_context.get("schema_name", ""),
                    "target_table": target_context.get("table_name", ""),
                    "target_column": names.get(target_id, ""),
                    "target_type": types.get(target_id, ""),
                    "trim": source_id in padded or target_id in padded,
                    "method": method,
                }
            )
    return out


def fetch_direct_join_edges(table_ids: list[str]) -> list[dict[str, str]]:
    """Every one-hop join between two of *table_ids*, declared or semantic.

    One row per column pair, so two tables joined by more than one key (an
    order's billing and shipping customer) come back as several rows. Only
    semantic FKs marked ``use_in_join_paths`` count. Returns ``[]`` on failure.
    """
    ids = list(dict.fromkeys(table_ids))
    if len(ids) < 2:
        return []

    def _edge_select(
        kind: str,
        edges: FromClause,
        fk_col_id: ColumnElement[str],
        owner_col_id: ColumnElement[str],
    ) -> Select[Any]:
        return (
            select(
                literal(kind).label("kind"),
                _fk_table.c.id.label("source_table_id"),
                _fk_table.c.name.label("source_table"),
                _fk_column.c.name.label("source_column"),
                _owner_table.c.id.label("target_table_id"),
                _owner_table.c.name.label("target_table"),
                _owner_column.c.name.label("target_column"),
            )
            .select_from(
                edges.join(_fk_column, _fk_column.c.id == fk_col_id)
                .join(_fk_table, _fk_table.c.id == _fk_column.c.table_id)
                .join(_owner_column, _owner_column.c.id == owner_col_id)
                .join(_owner_table, _owner_table.c.id == _owner_column.c.table_id)
            )
            .where(
                _fk_table.c.id.in_(ids),
                _owner_table.c.id.in_(ids),
                _fk_table.c.id != _owner_table.c.id,
            )
        )

    declared = _edge_select(
        "declared",
        s.column__foreign_key,
        s.column__foreign_key.c.source_column_id,
        s.column__foreign_key.c.target_column_id,
    )
    semantic = _edge_select(
        "semantic",
        s.column__semantic_fk.join(
            s.column__has_attribute,
            s.column__has_attribute.c.attribute_id
            == s.column__semantic_fk.c.attribute_id,
        ),
        s.column__semantic_fk.c.column_id,
        s.column__has_attribute.c.column_id,
    ).where(s.column__semantic_fk.c.use_in_join_paths.is_(True))
    statement = declared.union(semantic)
    try:
        rows = store().query_read(statement)
    except Exception:
        logger.warning("fetch_direct_join_edges: query failed", exc_info=True)
        return []
    # A key both declared and inferred is one join, not two.
    edges: dict[tuple[str, str, str, str], dict[str, str]] = {}
    for row in sorted(
        (dict(row) for row in rows), key=lambda r: r["kind"] != "declared"
    ):
        pair = (
            row["source_table_id"],
            row["source_column"],
            row["target_table_id"],
            row["target_column"],
        )
        edges.setdefault(pair, row)
    return sorted(
        edges.values(),
        key=lambda r: (r["source_table"], r["source_column"], r["target_column"]),
    )


def find_shared_hub_bridge(col_a_id: str, col_b_id: str) -> dict:
    """Find a genuine shared-identity hub connecting two FK columns that
    :func:`find_join_path` cannot reach.

    ``find_join_path``'s forward-only ``SEMANTIC_FK`` traversal is a
    deliberate guard: two unrelated FK columns that merely reference the
    same target (e.g. two ``person_id`` columns for different roles) must
    never be reported as directly joined by walking the edge backwards.
    But that guard also blocks a *legitimate* case with the identical shape
    — two spokes of the same real identity hub (e.g. ``robot_details`` and
    ``actuation_data`` both referencing ``robot_record`` via its own primary
    key) — from ever being discovered, since neither spoke has anything
    pointing *out* toward the other.

    This is intentionally much narrower than lifting the forward-only guard
    in general: it only reports a bridge when BOTH columns independently
    hold a *forward* ``SEMANTIC_FK`` edge to the exact same
    ``ColumnAttribute``, AND that attribute's defining column identifies the
    rows of its own table: its declared primary key, or a column profiled
    unique with no repeated value (:func:`_identifies_rows`), the same rule
    :func:`_find_table_join_hops` uses to step from a hub back to its spokes.
    Requiring the shared target to be a genuine identity column (not just
    any attribute two FK columns happen to share) is what keeps this from
    reopening the "two unrelated FK columns, coincidentally shared target"
    fabrication risk the forward-only design exists to prevent.

    Returns ``{"hub_table", "hub_column"}`` (schema-unqualified — callers
    already have the written table/column names and schema from the SQL
    itself, so this only needs to supply the hub side), or ``{}`` if no such
    shared, PK-anchored hub exists.
    """
    if col_a_id == col_b_id:
        return {}

    fk_a = s.column__semantic_fk.alias("fk_a")
    fk_b = s.column__semantic_fk.alias("fk_b")
    statement = (
        select(
            s.catalog_column.c.name.label("hub_column"),
            s.catalog_table.c.name.label("hub_table"),
        )
        .select_from(
            fk_a.join(fk_b, fk_b.c.attribute_id == fk_a.c.attribute_id)
            .join(
                s.column__has_attribute,
                s.column__has_attribute.c.attribute_id == fk_a.c.attribute_id,
            )
            .join(
                s.catalog_column,
                s.catalog_column.c.id == s.column__has_attribute.c.column_id,
            )
            .join(s.catalog_table, s.catalog_table.c.id == s.catalog_column.c.table_id)
        )
        .where(
            fk_a.c.column_id == col_a_id,
            fk_b.c.column_id == col_b_id,
            fk_a.c.use_in_join_paths.is_(True),
            fk_b.c.use_in_join_paths.is_(True),
            # The shared target must identify the hub table's rows, not be
            # just any attribute the two columns happen to share -- see the
            # docstring above.
            _identifies_rows(s.catalog_column, s.catalog_table),
        )
        .limit(1)
    )
    try:
        rows = store().query_read(statement)
    except Exception:
        logger.warning(
            "find_shared_hub_bridge: query failed for %s / %s",
            col_a_id,
            col_b_id,
            exc_info=True,
        )
        return {}
    if not rows:
        return {}
    return {
        "hub_table": rows[0]["hub_table"] or "",
        "hub_column": rows[0]["hub_column"] or "",
    }


def find_anchor_hub_siblings(
    anchor_table_id: str, max_siblings: int | None = 6
) -> tuple[list[dict], int]:
    """Find tables that share a hub table with *anchor_table_id* via FK.

    Looser than :func:`find_join_path` on purpose: it takes ONE step backward
    through a hub table's real, DB-declared primary key (verified against
    ``Table.pk``, not just any ColumnAttribute) — starting only from the
    anchor table's own outgoing SEMANTIC_FK edges, never from every
    candidate table's PK. This finds sibling tables (e.g. two tables that
    both reference the same parent) that :func:`find_join_path`'s
    forward-only traversal structurally cannot reach, without risking the
    false-positive fan-out find_join_path guards against.

    Includes the hub table itself (not just its siblings) — a question can
    need the hub as its own base/pivot table (e.g. to count every row even
    when a sibling has no matching data), and the hub is cheap and safe to
    add: exactly one verified, single-hop forward FK per distinct hub, not
    proportional to how many siblings reference it.

    Sibling count is capped at *max_siblings* per hub, applied here in
    DB-return order (arbitrary — no relevance signal). *max_siblings=None*
    skips capping entirely and returns every sibling; callers that want a
    relevance-ranked cap (e.g. embedding similarity to the question) should
    pass ``None`` here and rank+truncate themselves — see
    ``CandidatePreparationAgent._rank_and_cap_hub_siblings`` for the ranked
    version used in production, which replaced a blind order-based cap after
    an audit found it was silently dropping the one relevant sibling in
    ~30% of truncation events. This function's own cap stays as a safety-net
    default for any other/future caller that doesn't rank — measured against
    the live graph, most hubs have few siblings (median 2), but some are
    genuine mega-hubs (up to 20), and an uncapped expansion would dump a
    large, low-precision batch of tables into the candidate set for those.

    This is a discovery/relevance signal, not a verified join path — it
    does NOT claim the anchor and sibling should be joined directly (they
    usually should each join the shared hub instead). Callers must not feed
    this into SQL-generation join instructions; it exists only to stop the
    relevance filter from dropping a structurally-connected table it has no
    other way to recognize.

    Returns ``(results, truncated_count)``. Each result dict has
    ``{source_table, target_table, id, hub_table, is_hub}`` — the first two
    keys match :func:`find_join_path`'s hop shape for prompt rendering: for
    hub entries ``target_table`` is the hub name, for sibling entries it's
    the sibling name. ``truncated_count`` is how many sibling tables were
    dropped by the cap (0 if none were).
    """
    fk_col = s.catalog_column.alias("fk_col")
    hub_col = s.catalog_column.alias("hub_col")
    hub_table = s.catalog_table.alias("hub_table")
    sibling_fk = s.column__semantic_fk.alias("sibling_fk")
    sibling_col = s.catalog_column.alias("sibling_col")
    sibling_table = s.catalog_table.alias("sibling_table")

    statement = (
        select(
            sibling_table.c.id.label("sibling_id"),
            sibling_table.c.name.label("sibling_table"),
            hub_table.c.id.label("hub_id"),
            hub_table.c.name.label("hub_table"),
            s.catalog_table.c.name.label("anchor_table"),
        )
        .distinct()
        .select_from(
            s.catalog_table.join(fk_col, fk_col.c.table_id == s.catalog_table.c.id)
            .join(
                s.column__semantic_fk,
                s.column__semantic_fk.c.column_id == fk_col.c.id,
            )
            .join(
                s.column__has_attribute,
                s.column__has_attribute.c.attribute_id
                == s.column__semantic_fk.c.attribute_id,
            )
            .join(hub_col, hub_col.c.id == s.column__has_attribute.c.column_id)
            .join(hub_table, hub_table.c.id == hub_col.c.table_id)
            .join(
                sibling_fk,
                sibling_fk.c.attribute_id == s.column__semantic_fk.c.attribute_id,
            )
            .join(sibling_col, sibling_col.c.id == sibling_fk.c.column_id)
            .join(sibling_table, sibling_table.c.id == sibling_col.c.table_id)
        )
        .where(
            s.catalog_table.c.id == anchor_table_id,
            s.column__semantic_fk.c.use_in_join_paths.is_(True),
            sibling_fk.c.use_in_join_paths.is_(True),
            # The hub column must be the hub table's own declared PK -- the
            # same discipline find_shared_hub_bridge applies.
            hub_col.c.name == any_(hub_table.c.pk),
            sibling_table.c.id != s.catalog_table.c.id,
        )
    )
    try:
        rows = store().query_read(statement)
    except Exception:
        logger.warning(
            "find_anchor_hub_siblings: query failed for table %s",
            anchor_table_id,
            exc_info=True,
        )
        return [], 0

    anchor_name = ""
    hubs: dict[str, str] = {}  # hub_id -> hub_name
    siblings_by_hub: dict[str, list[dict]] = {}
    for row in rows:
        anchor_name = row["anchor_table"] or anchor_name
        hub_id, hub_name = row["hub_id"], row["hub_table"]
        if not hub_id:
            continue
        hubs[hub_id] = hub_name or ""
        sib_id, sib_name = row["sibling_id"], row["sibling_table"]
        if sib_id:
            siblings_by_hub.setdefault(hub_id, []).append(
                {"id": sib_id, "name": sib_name or ""}
            )

    results: list[dict] = []
    truncated = 0
    for hub_id, hub_name in hubs.items():
        results.append(
            {
                "source_table": anchor_name,
                "target_table": hub_name,
                "id": hub_id,
                "hub_table": hub_name,
                "is_hub": True,
            }
        )
        sibs = siblings_by_hub.get(hub_id, [])
        if max_siblings is not None and len(sibs) > max_siblings:
            truncated += len(sibs) - max_siblings
            sibs = sibs[:max_siblings]
        for sib in sibs:
            results.append(
                {
                    "source_table": anchor_name,
                    "target_table": sib["name"],
                    "id": sib["id"],
                    "hub_table": hub_name,
                    "is_hub": False,
                }
            )
    return results, truncated


def find_table_bridge(
    table_a_id: str,
    table_b_id: str,
    allowed_table_ids: set[str] | None = None,
) -> tuple[list[dict], list[dict]]:
    """Find bridge tables AND their join hops (if any) needed to connect two tables.

    Delegates to :func:`_find_table_join_hops`, the same table-level
    traversal :func:`find_join_path` uses — table_a and table_b are already
    table IDs, so there's no need for find_join_path's column-to-table
    resolution step.

    Tried in both directions, same as before: the traversal isn't fully
    symmetric even now. A real outgoing FK (table_a -> owner) is always a
    legitimate step; entering a table from its *owner* side only works when
    that table's own declared PK is the shared attribute (see
    ``_find_table_join_hops``'s docstring) — so a table reachable as the
    anchor isn't guaranteed reachable as the destination, or vice versa.

    IMPORTANT: an unrestricted traversal can find a real but coincidental
    path through a table that was never presented to (or judged by) the
    relevance filter at all — e.g. two tables that both happen to FK into an
    unrelated "preferences" table for reasons having nothing to do with the
    actual question. That's not "the filter missed a bridge it should have
    kept", it's introducing information the filter never had a chance to
    accept or reject. So when *allowed_table_ids* is given, a found path is
    only returned if every intermediate table on it is a member of that set
    (typically: the tables that were candidates *before* the relevance
    filter ran) — this keeps the function to "restore a bridge the filter
    had and dropped", never "discover a new one".

    Returns ``(bridge_tables, hops)``:
      - ``bridge_tables``: ``{id, name}`` dicts for every distinct table
        strictly between table_a and table_b on the shortest path found —
        excludes the two endpoint tables themselves.
      - ``hops``: join hop dicts in the same shape :func:`find_join_path`
        produces (``{source_schema, source_table, source_column,
        target_schema, target_table, target_column, method}``), describing the
        actual FK columns connecting table_a -> ... -> table_b. Without
        this, callers only learn a bridge table's *name*, not how to join
        it — earlier versions of this function returned table names alone
        and downstream SQL-gen had to guess the join, which produced a
        fabricated join between two unrelated PK columns.

    Both empty if the tables aren't in the same database, no path exists in
    either direction, or the only path found steps outside
    *allowed_table_ids*.
    """
    for src, dst in ((table_a_id, table_b_id), (table_b_id, table_a_id)):
        database_id = _table_database_id(src)
        if not database_id:
            continue
        try:
            hop_pairs = _find_table_join_hops(src, dst, database_id)
        except Exception:
            logger.warning(
                "find_table_bridge: query failed for %s -> %s",
                src,
                dst,
                exc_info=True,
            )
            continue
        if not hop_pairs:
            continue

        col_ids = list(dict.fromkeys(cid for hop in hop_pairs for cid in hop[:2]))
        names, types, padded = _join_columns(col_ids)
        col_ctx = fetch_col_table_contexts(col_ids)

        # Every hop's target table is the next table on the path; the last
        # hop's target is dst itself, so everything before it is a bridge.
        bridge_ids = list(
            dict.fromkeys(
                col_ctx.get(target_id, {}).get("table_id")
                for _, target_id, _ in hop_pairs[:-1]
            )
        )
        bridge_ids = [tid for tid in bridge_ids if tid]
        if not bridge_ids:
            continue
        if allowed_table_ids is not None and not set(bridge_ids).issubset(
            allowed_table_ids
        ):
            logger.info(
                "find_table_bridge: discarding path %s -> %s — bridge table(s) "
                "were never a candidate, not just restoring a dropped one",
                src,
                dst,
            )
            continue

        hops: list[dict] = []
        for source_id, target_id, method in hop_pairs:
            source_context = col_ctx.get(source_id, {})
            target_context = col_ctx.get(target_id, {})
            hops.append(
                {
                    "source_schema": source_context.get("schema_name", ""),
                    "source_table": source_context.get("table_name", ""),
                    "source_column": names.get(source_id, ""),
                    "source_type": types.get(source_id, ""),
                    "target_schema": target_context.get("schema_name", ""),
                    "target_table": target_context.get("table_name", ""),
                    "target_column": names.get(target_id, ""),
                    "target_type": types.get(target_id, ""),
                    "trim": source_id in padded or target_id in padded,
                    "method": method,
                }
            )
        table_names = _name_tables(bridge_ids)
        bridge_tables = [
            {"id": tid, "name": table_names.get(tid, "")} for tid in bridge_ids
        ]
        return bridge_tables, hops
    return [], []


def find_kept_table_bridges(
    table_ids: list[str],
    allowed_table_ids: set[str] | None = None,
    max_bridge_tables: int = 5,
) -> tuple[list[dict], list[list[dict]], int]:
    """Find bridge tables AND their join hops needed to connect pairs of
    already-kept tables.

    Runs *after* the relevance filter has already narrowed candidates down
    — kept sets are consistently small in practice (2-4 tables), so
    checking every pair is cheap by construction. Stops early once
    *max_bridge_tables* distinct bridge tables have been found regardless,
    as a hard safety cap for the rare case a kept set is larger than usual.

    *allowed_table_ids*, if given, is passed through to
    :func:`find_table_bridge` to restrict results to tables that were
    already candidates before the relevance filter ran — see its docstring
    for why this matters.

    If the LLM already kept a genuine bridge table C alongside A and B, the
    A-C and C-B pairs would otherwise "rediscover" C as if it were new,
    burning cap budget on a table that was never missing — so any table
    already present in *table_ids* is excluded from counting as a found
    bridge (it needs no restoring; it's already there). Join hops for such
    a pair are still collected — even an already-kept table needs its join
    condition surfaced, or SQL-gen has the table but not the join, same
    failure this whole function exists to prevent.

    Returns ``(bridge_tables, bridge_paths, skipped_pairs)``:
      - ``bridge_tables``: ``{id, name}`` dicts (deduped across all pairs,
        excluding tables already in *table_ids*).
      - ``bridge_paths``: one hop-list per pair that found a bridge (each
        hop shaped like :func:`find_join_path`'s output) — meant to be
        appended to ``attribute_join_paths`` as ``{"path": hops}`` entries
        so SQL-gen actually learns how to join the bridge table in, not
        just that it exists.
      - ``skipped_pairs``: how many remaining pairs were never checked
        because the cap was already hit.
    """
    if len(table_ids) < 2:
        return [], [], 0

    already_kept = set(table_ids)
    pairs = list(itertools.combinations(table_ids, 2))
    found: dict[str, dict] = {}
    bridge_paths: list[list[dict]] = []
    checked = 0
    for a_id, b_id in pairs:
        if len(found) >= max_bridge_tables:
            break
        checked += 1
        bridge_tables, hops = find_table_bridge(a_id, b_id, allowed_table_ids)
        for t in bridge_tables:
            if t["id"] in already_kept:
                continue
            found.setdefault(t["id"], t)
        if bridge_tables and hops:
            bridge_paths.append(hops)

    skipped = len(pairs) - checked
    if skipped:
        logger.info(
            "find_kept_table_bridges: cap of %d bridge table(s) hit — "
            "skipped %d/%d remaining pair(s)",
            max_bridge_tables,
            skipped,
            len(pairs),
        )
    return list(found.values()), bridge_paths, skipped
