# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Storing parsed SQL statements and what they reference.

``get_sql_counters`` and ``get_candidate_sql_ids`` are pure and live in
:mod:`auto_ontology.catalog.query_stats`, re-exported here.

Two things this deliberately does not do:

**Per-month counters are not written.** A ``count_{month}_{year}`` value used
to be stored per month a statement was seen. No reader has ever been able to
parse those names — every one matches
``count_monthly_YYYY_MM`` — so they hold no information anything can use, and
reproducing them would mean reviving dynamic property names in a relational
store to store data nothing reads. ``total_counter`` is kept and is what a fix
would use — see ``sql_attribute_suggester._usage_score``.

**The ``deleted`` filter is dropped.** Both reads used to guard with
``coalesce(node.deleted, false) = false``, but nothing in Auto Ontology writes ``deleted``
— verified across the codebase. The guard is always true, so omitting it
preserves behaviour exactly, and carrying a column no writer sets would leave a
permanent puzzle.
"""

from __future__ import annotations

from collections.abc import Iterable
import logging

import pandas as pd
from sqlalchemy import Text, cast, distinct, func, literal, select, update
from sqlalchemy.dialects.postgresql import ARRAY, insert

from auto_ontology.catalog.constants import Edges, Props
from auto_ontology.catalog.model import CatalogNode, Query

# Pure, so it lives outside this module rather than being reimplemented.
from auto_ontology.catalog.query_stats import (  # noqa: F401
    get_candidate_sql_ids,
    get_sql_counters,
)
from auto_ontology.catalog.store import registry
from auto_ontology.catalog.store.rows import upsert_row
from auto_ontology.dal import schema as s
from auto_ontology.dal.session import store, write_transaction

logger = logging.getLogger(__name__)

_EMPTY_SQLS_COLUMNS = [
    "sql_id",
    "tbls",
    "cols",
    "nodes_count",
    "join_count",
    "union_count",
    "sql_full_query",
]


# ---------------------------------------------------------------------------
# Writing a statement and what it references
# ---------------------------------------------------------------------------
#
# ``sql_parse`` hands over pairs of endpoints plus the properties of the
# relationship between them, four kinds in all: a statement to a table, a
# statement to a column, and column-to-column ``JOIN`` / ``UNION``. Each pair
# becomes two upserted rows and one association row.


#: Link properties that **accumulate** on conflict instead of overwriting.
#:
#: Each statement joining two columns adds its own reference, so the link
#: records *how often and where* the join was observed. Overwriting would
#: leave only the most recent statement and make the history meaningless.
_ACCUMULATING = frozenset({"refs"})


def _link_kind(properties: dict) -> str:
    """Which relationship a set of link properties describes.

    The kind is inferred from the properties rather than passed alongside
    them, because that is the shape ``sql_parse`` produces.
    """
    if Props.JOIN in properties:
        return Edges.JOIN
    if Props.UNION in properties:
        return Edges.UNION
    if Props.SQL_ID in properties:
        return Edges.SQL
    if Props.ANALYSIS_ID in properties:
        return Edges.HAS_SQL
    return next(iter(properties))


def _reject_nested(properties: dict) -> None:
    """Reject nested property values.

    These become scalar columns. Postgres would take nested JSON in a jsonb
    column, but not here — failing with the offending key named beats the
    insert's own message.
    """
    for key, value in properties.items():
        nested = isinstance(value, dict) or (
            isinstance(value, list)
            and any(isinstance(item, (list, dict)) for item in value)
        )
        if nested:
            raise ValueError(
                f"Invalid property name: {key}\nThe property value: {value}"
            )


def add_query(edges: Iterable[tuple[CatalogNode, CatalogNode, dict]]) -> None:
    """Publish the statement and all its links together so a retry is safe."""
    with write_transaction():
        for source, target, properties in edges:
            _write_link(source, target, properties)


def add_history_query(query: Query) -> None:
    """Claim the unique SQL text before publishing a new history entry.

    Another ingest may have inserted it since the parser checked. Never let
    a racing upsert replace its counts or join unrelated sources to that row.
    """
    node = query.sql_node
    values = registry.projected(node.get_label(), node.get_properties())
    with write_transaction():
        inserted = store().query_write(
            insert(s.sql_query)
            .values(**values)
            .on_conflict_do_nothing()
            .returning(s.sql_query.c.id)
        )
        if inserted:
            add_query(query.get_edges())
            return
        existing = get_sql_by_full_query(values["sql_full_query"], query)
        if existing is None:
            raise ValueError("Could not resolve the conflicting history entry")
        update_counters_and_timestamps_for_query_and_affected_data(existing, node)


def _write_link(source: CatalogNode, target: CatalogNode, properties: dict) -> None:
    """Upsert both endpoint rows and the association between them.

    All three writes are one unit. Committed separately, a failure on the
    association leaves two endpoint rows with nothing joining them -- which no
    reader here can detect, because every read starts from the link and a
    missing one is indistinguishable from a statement that never referenced
    that table.
    """
    for endpoint in (source, target):
        _reject_nested(endpoint.get_properties())
        if endpoint.get_override_existing_props():
            _reject_nested(endpoint.get_override_existing_props())
    _reject_nested(properties)

    spec = registry.link_spec(
        _link_kind(properties), source.get_label(), target.get_label()
    )

    with write_transaction():
        source_id = upsert_row(
            source.get_label(),
            source.get_match_props(),
            source.get_properties(),
            on_match=source.get_override_existing_props() or {},
        )
        # For a foreign key link the child's row *carries* the relationship, so
        # the parent id goes in with the child rather than as a separate write.
        target_id = upsert_row(
            target.get_label(),
            target.get_match_props(),
            target.get_properties(),
            parent_id=source_id if spec.is_parent_link else None,
            on_match=target.get_override_existing_props() or {},
        )

        if spec.is_parent_link:
            return

        values = {spec.source_column: source_id, spec.target_column: target_id}
        payload = {k: v for k, v in properties.items() if k in spec.property_columns}
        values.update(payload)

        statement = insert(spec.table).values(**values)
        conflict = [spec.source_column, spec.target_column]
        if not payload:
            statement = statement.on_conflict_do_nothing(index_elements=conflict)
        else:
            updates = {}
            for key, value in payload.items():
                column = spec.table.c[key]
                if key in _ACCUMULATING:
                    # Append, then de-duplicate: re-ingesting the same statement
                    # must not grow the array without bound.
                    updates[key] = _dedupe(column + getattr(statement.excluded, key))
                else:
                    updates[key] = getattr(statement.excluded, key)
            statement = statement.on_conflict_do_update(
                index_elements=conflict, set_=updates
            )
        store().query_write(statement)


def _dedupe(array):
    """Distinct elements of a text[], order not preserved.

    The graph did not de-duplicate and would append the same reference on every
    re-ingest of the same statement; that is a leak rather than a behaviour
    worth reproducing, and the readers treat the array as a set.

    ``column_valued`` is what makes this legal: ``unnest`` is a set-returning
    function and has to sit in ``FROM``, not in the select list. Calling it
    inline instead makes SQLAlchemy infer the FROM from the array expression
    and emit ``FROM column__union, column__union AS excluded``, which Postgres
    rejects.

    The ``coalesce`` guards a case that is unreachable today but cheap to hold
    shut. ``array_agg`` over *zero* rows returns ``NULL``, not ``'{}'``, and
    ``refs`` is ``NOT NULL``, so an empty accumulated array would abort the
    ingest on the *second* pass over a link -- the first inserts, only the
    second reaches ON CONFLICT:

        null value in column "refs" of relation "column__join"
        violates not-null constraint

    Nothing produces an empty one now: both writers are in ``sql_parse`` and
    each emits exactly one ``"<sql id>|<condition>"``. But that is a property
    of a caller two modules away, it is not checked anywhere, and the cost of
    not relying on it is one ``coalesce``.

    Only the aggregate needs guarding. ``refs`` is ``NOT NULL`` on both tables
    that have it, so the concatenation's operands cannot be ``NULL`` and
    ``NULL || anything`` never arises.
    """
    return select(
        func.coalesce(
            func.array_agg(distinct(func.unnest(array).column_valued("ref"))),
            cast(literal([]), ARRAY(Text)),
        )
    ).scalar_subquery()


def get_sql_by_full_query(
    sql_full_query: str, query: Query | None = None
) -> str | None:
    """The statement's id, or None. History can only reuse the same bindings.

    Matched through ``md5`` on both sides so the ``uq_sql_query_text_md5``
    expression index applies; comparing the column directly is a sequential
    scan. See ``registry.EntitySpec.key_expressions``.
    """
    statement = select(s.sql_query.c.id).where(
        func.md5(s.sql_query.c.sql_full_query)
        == func.md5(literal(sql_full_query, Text))
    )
    if query is not None:
        for link, key in (
            (s.sql_query__table, "table_id"),
            (s.sql_query__column, "column_id"),
        ):
            statement = statement.add_columns(
                select(func.array_agg(link.c[key]))
                .where(link.c.sql_query_id == s.sql_query.c.id)
                .scalar_subquery()
                .label(key)
            )
    rows = store().query_read(statement)
    if not rows:
        return None
    row = rows[0]
    # The store has one row per text, shared with SQL attributes and analyses.
    # Report conflicts for retry instead of mixing two databases' lineage.
    if query is not None and (
        set(row["table_id"] or ()) != set(query.get_tables_ids())
        or set(row["column_id"] or ()) != set(query.get_column_ids())
    ):
        raise ValueError(
            "The same SQL text is already bound to different tables or columns"
        )
    return row["id"]


def update_counters_and_timestamps_for_query_and_affected_data(
    identical_sql_id: str,
    sql_node: CatalogNode,
    update_data_last_query_timestamp: bool = True,
):
    """Add this sighting's count to the stored statement, and stamp the time.

    The per-month counters ``get_sql_counters`` also returns are ignored — see
    the module docstring.
    """
    latest_timestamp = sql_node.get_properties()["last_query_timestamp"]
    total_counter, _unreadable_month_counters = get_sql_counters(sql_node)

    store().query_write(
        update(s.sql_query)
        .where(s.sql_query.c.id == identical_sql_id)
        .values(
            last_query_timestamp=latest_timestamp,
            total_counter=s.sql_query.c.total_counter + total_counter,
        )
    )

    if not update_data_last_query_timestamp:
        return

    # A statement references both tables and columns, through two association
    # tables -- so two updates.
    for association, target, key in (
        (s.sql_query__table, s.catalog_table, "table_id"),
        (s.sql_query__column, s.catalog_column, "column_id"),
    ):
        if "last_query_timestamp" not in target.c:
            # Only statements carry a last-query timestamp; the catalog tier
            # has no column for one, and nothing reads it there.
            continue
        store().query_write(
            update(target)
            .where(
                target.c.id.in_(
                    select(association.c[key]).where(
                        association.c.sql_query_id == identical_sql_id
                    )
                )
            )
            .values(last_query_timestamp=latest_timestamp)
        )


def load_sqls_to_tables() -> pd.DataFrame:
    """Every stored statement with the table and column ids it references."""
    rows = store().query_read(
        select(
            s.sql_query.c.id.label("sql_id"),
            s.sql_query.c.nodes_count,
            s.sql_query.c.join_count,
            s.sql_query.c.union_count,
            s.sql_query.c.sql_full_query,
        )
    )
    if not rows:
        return pd.DataFrame(columns=_EMPTY_SQLS_COLUMNS)

    tables: dict[str, list[str]] = {}
    for row in store().query_read(select(s.sql_query__table)):
        tables.setdefault(row["sql_query_id"], []).append(row["table_id"])

    columns: dict[str, list[str]] = {}
    for row in store().query_read(select(s.sql_query__column)):
        columns.setdefault(row["sql_query_id"], []).append(row["column_id"])

    return pd.DataFrame(
        [
            {
                "sql_id": row["sql_id"],
                "tbls": tables.get(row["sql_id"], []),
                "cols": columns.get(row["sql_id"], []),
                "nodes_count": row["nodes_count"],
                "join_count": row["join_count"] or 0,
                "union_count": row["union_count"] or 0,
                "sql_full_query": row["sql_full_query"],
            }
            for row in rows
        ]
    )
