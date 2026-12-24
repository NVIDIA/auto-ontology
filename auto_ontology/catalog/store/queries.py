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

from collections import defaultdict
from collections.abc import Iterable
import logging
import uuid

import pandas as pd
from sqlalchemy import (
    ColumnElement,
    Text,
    cast,
    distinct,
    func,
    literal,
    select,
    update,
)
from sqlalchemy.dialects.postgresql import ARRAY, insert

from auto_ontology.catalog.constants import Edges, Labels, Props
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


class SqlBindingConflict(ValueError):
    """A shared SQL row cannot safely represent these catalog bindings."""


def _database_name(
    table_ids: set[str], column_ids: set[str], *, lock_source: bool = False
) -> str | None:
    """Resolve physical IDs, including the parents of any remaining column links."""
    table, column = s.catalog_table, s.catalog_column
    statement = (
        select(table.c.id, column.c.id.label("column_id"), s.catalog_database.c.name)
        .select_from(
            table.join(s.catalog_schema)
            .join(s.catalog_database)
            .outerjoin(
                column, (column.c.table_id == table.c.id) & column.c.id.in_(column_ids)
            )
        )
        .where(table.c.id.in_(table_ids))
    )
    if lock_source:
        # Hold the source through commit, including sightings that only write
        # deferred usage. A reset locks it before taking its candidate snapshot.
        statement = statement.order_by(s.catalog_database.c.id).with_for_update(
            of=s.catalog_database, read=True, key_share=True
        )
    rows = store().query_read(statement)
    if {r["id"] for r in rows} != table_ids or {
        r["column_id"] for r in rows if r["column_id"] is not None
    } != column_ids:
        raise SqlBindingConflict("SQL refers to missing or unrelated catalog IDs")
    names = {r["name"] for r in rows}
    return names.pop() if len(names) == 1 else None


def _recover_source(sql_id: str, sql: str) -> str | None:
    """Recover an unshared legacy writer's source or a reviewed definition."""
    review, link = s.sql_attribute_review, s.sql_attribute__sql
    table = s.sql_query__table
    names = store().query_read(
        select(s.catalog_database.c.name)
        .select_from(
            table.join(s.catalog_table).join(s.catalog_schema).join(s.catalog_database)
        )
        .where(table.c.sql_query_id == sql_id)
        .distinct()
    )
    physical = {r["name"] for r in names}
    if len(physical) > 1:
        return None
    # A surviving artifact may have supplied all the remaining links itself.
    # Only an exact saved review can corroborate its historical source.
    if store().query_read(
        select(s.custom_analysis__sql.c.analysis_id)
        .where(s.custom_analysis__sql.c.sql_query_id == sql_id)
        .limit(1)
    ):
        return None
    reviews = store().query_read(
        select(review.c.database_name)
        .select_from(
            link.outerjoin(
                review,
                (link.c.attribute_id == review.c.attribute_id)
                & (review.c.expression == sql),
            )
        )
        .where(link.c.sql_query_id == sql_id)
    )
    physical.update(r["database_name"] for r in reviews)
    return physical.pop() if len(physical) == 1 else None


def _can_relink_definition(query: Query, database: str, *, restoring: bool) -> bool:
    """Check the owner itself because an edit detaches its SQL link first."""
    owners = [
        source for source, target, _ in query.get_edges() if target is query.sql_node
    ]
    if len(owners) != 1 or query.unresolved_tables:
        return False
    owner = owners[0]
    if owner.get_label() == Labels.CUSTOM_ANALYSIS:
        # An analysis has no review to prove its source after a reset.
        analysis = s.custom_analysis
        return not restoring and bool(
            store().query_read(
                select(analysis.c.id).where(analysis.c.id == owner.get_id())
            )
        )
    if owner.get_label() != registry.LABEL_SQL_ATTRIBUTE:
        return False
    attr, review = s.sql_attribute, s.sql_attribute_review
    sql = query.sql_node.get_properties()["sql_full_query"]
    verified = (review.c.database_name == database) & (review.c.expression == sql)
    if not restoring:
        verified = verified | review.c.attribute_id.is_(None)
    return bool(
        store().query_read(
            select(attr.c.id)
            .select_from(attr.outerjoin(review, attr.c.id == review.c.attribute_id))
            .where(attr.c.id == owner.get_id(), attr.c.expression == sql, verified)
        )
    )


def _defer_usage(sql_id: str, database: str, values: dict) -> None:
    """Keep the observation without crediting unrelated or missing bindings."""
    usage = s.sql_query__deferred_usage
    statement = insert(usage).values(
        sql_query_id=sql_id,
        database_name=database,
        total_counter=values["total_counter"],
        last_query_timestamp=values["last_query_timestamp"],
    )
    store().query_write(
        statement.on_conflict_do_update(
            index_elements=[usage.c.sql_query_id, usage.c.database_name],
            set_={
                "total_counter": usage.c.total_counter
                + statement.excluded.total_counter,
                "last_query_timestamp": func.greatest(
                    usage.c.last_query_timestamp,
                    statement.excluded.last_query_timestamp,
                ),
            },
        )
    )
    logger.warning("Deferred SQL history for statement %s from %s", sql_id, database)


def _remove_old_links(sql_id: str, tables: set[str], columns: set[str]) -> None:
    """Remove stale bindings for this statement without deleting other references."""
    for link, key, ids in (
        (s.sql_query__table, "table_id", tables),
        (s.sql_query__column, "column_id", columns),
    ):
        if ids:
            store().query_write(
                link.delete().where(link.c.sql_query_id == sql_id, link.c[key].in_(ids))
            )


def _write_pairs(query: Query, prior_tables: set[str] | None = None) -> bool:
    """Reconcile exact history references in the same lock order as fresh writes."""
    sql_id = query.sql_node.get_id()
    changed = False
    for kind, link in ((Props.JOIN, s.column__join), (Props.UNION, s.column__union)):
        wanted, previous = defaultdict(set), defaultdict(set)
        endpoints = {}
        for source, target, props in query.get_edges():
            if kind in props:
                key = source.id, target.id
                endpoints[key] = source, target
                wanted[key].update(
                    f"{sql_id}|{ref.partition('|')[2]}" for ref in props["refs"]
                )

        left, right = link.c.source_column_id, link.c.target_column_id
        if prior_tables:
            # A pair's endpoints need not have direct SQL-to-column links.
            sources = select(s.catalog_column.c.id).where(
                s.catalog_column.c.table_id.in_(prior_tables)
            )
            ref = func.unnest(link.c.refs).column_valued("ref", joins_implicitly=True)
            rows = store().query_read(
                select(left, right, ref).where(
                    left.in_(sources), func.split_part(ref, "|", 1) == sql_id
                )
            )
            for row in rows:
                previous[row["source_column_id"], row["target_column_id"]].add(
                    row["ref"]
                )

        # The statement lock protects our references. Lock shared rows only
        # in pair order and retain other statements' latest committed refs.
        for key in sorted(previous.keys() | wanted.keys()):
            if previous[key] == wanted[key]:
                continue
            changed = True
            if previous[key]:
                pair = (left == key[0]) & (right == key[1])
                rows = store().query_read(
                    select(link.c.refs).where(pair).with_for_update()
                )
                if rows:
                    refs = (set(rows[0]["refs"]) - previous[key]) | wanted[key]
                    statement = (
                        link.update().values(refs=sorted(refs))
                        if refs
                        else link.delete()
                    )
                    store().query_write(statement.where(pair))
                    continue
            if wanted[key]:
                _write_link(*endpoints[key], {kind: True, "refs": sorted(wanted[key])})
    return changed


def add_artifact_query(query: Query) -> None:
    """Save a definition without inventing a history sighting."""
    _store_query(query, history=False)


def add_history_query(query: Query, *, equivalent_id: str | None = None) -> bool:
    """Write a sighting and report if its stored bindings changed."""
    return _store_query(query, history=True, equivalent_id=equivalent_id)


def _claim_statement(values: dict, owner: str | None, scope: str) -> tuple[dict, bool]:
    """Lock or create the text in one scope. The index arbitrates first writers."""
    statement = s.sql_query
    inserted = store().query_write(
        insert(statement)
        .values(**values, source_database_name=owner, history_scope=scope)
        .on_conflict_do_nothing()
        .returning(statement)
    )
    if inserted:
        return inserted[0], True

    rows = store().query_read(
        select(statement)
        .where(_same_text(values["sql_full_query"]), statement.c.history_scope == scope)
        .with_for_update()
    )
    if not rows:
        raise SqlBindingConflict("Could not resolve the conflicting SQL statement")
    return rows[0], False


def _scoped_history(sql: str, database: str) -> dict | None:
    rows = store().query_read(
        select(s.sql_query)
        .where(_same_text(sql), s.sql_query.c.history_scope == database)
        .with_for_update()
    )
    return rows[0] if rows else None


def _store_query(
    query: Query, *, history: bool, equivalent_id: str | None = None
) -> bool:
    """Lock the statement before inspecting or changing its physical bindings."""
    node = query.sql_node
    values = registry.projected(node.get_label(), node.get_properties())
    tables, columns = set(query.get_tables_ids()), set(query.get_column_ids())
    statement = s.sql_query
    with write_transaction():
        owner = _database_name(tables, columns, lock_source=history)
        if history and not owner:
            raise SqlBindingConflict("History requires a single source database")
        if not history:
            values.update(total_counter=0, last_query_timestamp=None)
        if equivalent_id is not None:
            rows = store().query_read(
                select(statement)
                .where(statement.c.id == equivalent_id)
                .with_for_update()
            )
            if not rows:
                raise SqlBindingConflict("The structural match has disappeared")
            row, fresh = rows[0], False
        else:
            # A statement shared by definitions can outlive its original owner.
            # Prefer an existing isolated history even if the definitions are gone.
            sql = values["sql_full_query"]
            scoped = _scoped_history(sql, owner) if history else None
            row, fresh = (
                (scoped, False) if scoped else _claim_statement(values, owner, "")
            )
            if history and not fresh and not scoped and query.unresolved_tables:
                # A complete writer could have published the scope while we
                # waited for the shared row. Defer where it will read next.
                row = _scoped_history(sql, owner) or row
        sql_id = row["id"]
        pending_id = sql_id
        if history and query.unresolved_tables:
            if equivalent_id is not None:
                raise SqlBindingConflict("Partial SQL cannot match another statement")
            if row["source_database_name"] not in (None, owner):
                raise SqlBindingConflict("Partial SQL belongs to a different source")
            if fresh:
                store().query_write(
                    statement.update()
                    .where(statement.c.id == sql_id)
                    .values(total_counter=0, last_query_timestamp=None)
                )
            _defer_usage(sql_id, owner, values)
            return False
        if fresh:
            node.match_props = {"id": sql_id}
            add_query(edge for edge in query.get_edges() if "refs" not in edge[2])
            _write_pairs(query)
            return True

        # Old writers could attach several sources to one statement. Never
        # transfer its counters to the source whose links survived a reset.
        if history and row["source_database_name"] is None:
            previous = (
                None
                if row["source_ambiguous"]
                else _recover_source(sql_id, row["sql_full_query"])
            )
            if previous is None:
                if equivalent_id is not None:
                    raise SqlBindingConflict("Unverified structural match")
                row, fresh = _claim_statement(
                    {
                        **values,
                        "id": str(uuid.uuid4()),
                        "total_counter": 0,
                        "last_query_timestamp": None,
                    },
                    owner,
                    owner,
                )
                sql_id = row["id"]
                previous = row["source_database_name"]
        else:
            previous = row["source_database_name"]

        prior_tables, prior_columns = (
            {
                r[key]
                for r in store().query_read(
                    select(link.c[key]).where(link.c.sql_query_id == sql_id)
                )
            }
            for link, key in (
                (s.sql_query__table, "table_id"),
                (s.sql_query__column, "column_id"),
            )
        )
        changed = prior_tables != tables or prior_columns != columns
        observed = row["total_counter"] > 0 or row["last_query_timestamp"] is not None
        if not history and observed and previous is None:
            # Re-saving a definition can restore reviewed links, but it
            # cannot establish the origin of an older history count.
            if (
                not owner
                or (changed and (prior_tables or prior_columns))
                or not _can_relink_definition(query, owner, restoring=changed)
            ):
                raise SqlBindingConflict("SQL has unverified historical bindings")
            owner = None
        elif history or observed:
            if not owner or previous != owner:
                raise SqlBindingConflict(
                    "SQL is already bound to a different or unknown source"
                )
            if changed:
                # Only an exact history sighting may revise existing bindings.
                # A saved definition can restore an entirely reset source.
                if equivalent_id is not None or (
                    not history and (prior_tables or prior_columns)
                ):
                    raise SqlBindingConflict("SQL has different physical bindings")
                if prior_tables - tables or prior_columns - columns:
                    if query.unresolved_tables or (
                        _database_name(tables | prior_tables, columns | prior_columns)
                        != owner
                    ):
                        raise SqlBindingConflict("SQL has different physical bindings")
                if history:
                    _remove_old_links(
                        sql_id, prior_tables - tables, prior_columns - columns
                    )
        elif previous != owner:
            # Definitions may share text across databases until history owns the row.
            owner = None

        node.replace_id(sql_id)
        node.match_props = {"id": sql_id}
        if not history or changed:
            add_query(edge for edge in query.get_edges() if "refs" not in edge[2])
        if equivalent_id is None:
            pairs_changed = _write_pairs(query, prior_tables if history else None)
            changed = changed or pairs_changed
        updates = {"source_database_name": owner}
        if owner is None:
            updates["source_ambiguous"] = True
        if history:
            # Claim only the confirmed source's counts. A failed write rolls
            # the claim back along with the new links and the current sighting.
            usage = s.sql_query__deferred_usage
            pending = store().query_write(
                usage.delete()
                .where(
                    usage.c.sql_query_id == pending_id, usage.c.database_name == owner
                )
                .returning(usage.c.total_counter, usage.c.last_query_timestamp)
            )
            count = values["total_counter"]
            latest = values["last_query_timestamp"]
            if pending:
                count += pending[0]["total_counter"]
                latest = func.greatest(latest, pending[0]["last_query_timestamp"])
            updates.update(
                total_counter=s.sql_query.c.total_counter + count,
                last_query_timestamp=func.greatest(
                    s.sql_query.c.last_query_timestamp, latest
                ),
            )
            if changed:
                updates.update(
                    nodes_count=query.get_nodes_counter(),
                    join_count=query.get_join_count(),
                    union_count=query.get_union_count(),
                )
        store().query_write(
            update(s.sql_query).where(s.sql_query.c.id == sql_id).values(**updates)
        )

        return changed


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


def _same_text(sql: str) -> ColumnElement[bool]:
    """Use the expression index, then confirm the original text."""
    return (func.md5(s.sql_query.c.sql_full_query) == func.md5(literal(sql, Text))) & (
        s.sql_query.c.sql_full_query == sql
    )


def get_sql_by_full_query(sql_full_query: str) -> str | None:
    """Find a possible match. The writer checks bindings after locking it."""
    rows = store().query_read(
        select(s.sql_query.c.id)
        .where(_same_text(sql_full_query))
        .order_by(s.sql_query.c.history_scope)
        .limit(1)
    )
    return rows[0]["id"] if rows else None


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
