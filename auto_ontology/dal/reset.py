# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-database reset: drop a database's catalog rows and pgvector embeddings.

The single source of truth for wiping one database's ingested data.

**This module is where the schema pays for itself.** Containment is a parent
foreign key, so deleting one database row removes the whole catalog tier by
``ON DELETE CASCADE`` — no traversal, no batching, and no way for a newly added
child table to be missed.

Two consequences worth knowing:

* **Deletes never cross a database.** Foreign keys point downward within one
  database, so resetting one cannot reach another's data — including through a
  Term the two share, which survives.
* **A scoped semantic reset does not reach ``PqlAnalysis``.** Nothing connects
  one to a database, so there is no scope to match it by. A scoped reset
  silently deleting every predictive analysis in the deployment would be a
  worse surprise than the gap.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from sqlalchemy import delete, select, union

from auto_ontology.dal import schema as s
from auto_ontology.dal.column_attribute_reviews import (
    mark_column_reviews_of_deleted_sources,
)
from auto_ontology.dal.scope_lock import hold_scope
from auto_ontology.dal.session import store, write_transaction
from auto_ontology.dal.sql_attribute_reviews import (
    flag_untracked_of_sources,
    mark_reviews_of_deleted_sources,
)
from auto_ontology.vdb import (
    get_conversation_semantic_vdb,
    get_conversation_vdb,
    get_data_vdb,
    get_one_hop_path_vdb,
    get_semantic_vdb,
)

logger = logging.getLogger(__name__)


@dataclass
class ResetResult:
    """Summary of what a :func:`delete_all_data` call removed."""

    #: ``None`` when the reset covered every database, matching
    #: ``delete_all_data``'s own optional argument.
    database_name: str | None
    data_rows: int
    semantic_rows: int


def _table_ids(database_name: str):
    """The tables of one database, as a subquery."""
    return (
        select(s.catalog_table.c.id)
        .select_from(
            s.catalog_table.join(
                s.catalog_schema, s.catalog_schema.c.id == s.catalog_table.c.schema_id
            ).join(
                s.catalog_database,
                s.catalog_database.c.id == s.catalog_schema.c.database_id,
            )
        )
        .where(s.catalog_database.c.name == database_name)
    )


def _delete_scoped_semantic(database_name: str) -> tuple[int, list[str]]:
    """Delete one database's semantic rows, returning the count and deleted Term ids.

    "Belonging" is resolved per entity, because each reaches a database by a
    different path:

    * a **TermFamily** through its schema;
    * a **Term** through the tables that represent it;
    * a **ColumnAttribute** through its ``table_id``;
    * a **SqlAttribute** and a **CustomAnalysis** through the tables their SQL
      references.

    Each is deleted only when **every** table it touches belongs to this
    database — the same all-or-nothing shape the zone reads use, and for the
    same reason inverted: a Term shared with another database is that other
    database's data too, and a reset of this one must not take it.

    ``PqlAnalysis``, ``TextAttribute`` and ``Analysis`` are absent here on
    purpose: nothing connects them to a database, so there is no scope that
    would select them.
    """
    tables = _table_ids(database_name)
    deleted = 0

    # TermFamily: scoped by schema. Deleting its Terms only cascades the links,
    # which would leave the families standing empty.
    deleted += len(
        store().query_write(
            delete(s.term_family)
            .where(
                s.term_family.c.schema_id.in_(
                    select(s.catalog_schema.c.id)
                    .join(
                        s.catalog_database,
                        s.catalog_database.c.id == s.catalog_schema.c.database_id,
                    )
                    .where(s.catalog_database.c.name == database_name)
                )
            )
            .returning(s.term_family.c.id)
        )
    )

    def only_ours(link_table, owner_column, table_column):
        """Rows whose links all land inside this database, and at least one does."""
        inside = (
            select(owner_column)
            .where(table_column.in_(tables))
            .distinct()
            .scalar_subquery()
        )
        outside = (
            select(owner_column)
            .where(table_column.notin_(tables))
            .distinct()
            .scalar_subquery()
        )
        return owner_column.in_(inside) & owner_column.notin_(outside)

    # Term: reached through table__term.
    term_ids = select(s.table__term.c.term_id).where(
        only_ours(s.table__term, s.table__term.c.term_id, s.table__term.c.table_id)
    )
    deleted_term_ids = [
        row["id"]
        for row in store().query_write(
            delete(s.term).where(s.term.c.id.in_(term_ids)).returning(s.term.c.id)
        )
    ]
    deleted += len(deleted_term_ids)

    # ColumnAttribute: owned outright by exactly one table.
    deleted += len(
        store().query_write(
            delete(s.column_attribute)
            .where(s.column_attribute.c.table_id.in_(tables))
            .returning(s.column_attribute.c.id)
        )
    )

    # SqlAttribute and CustomAnalysis: reached through the tables their SQL hits.
    for owner_table, link_table, owner_column in (
        (s.sql_attribute, s.sql_attribute__sql, s.sql_attribute__sql.c.attribute_id),
        (
            s.custom_analysis,
            s.custom_analysis__sql,
            s.custom_analysis__sql.c.analysis_id,
        ),
    ):
        touched = (
            select(owner_column, s.sql_query__table.c.table_id)
            .select_from(
                link_table.join(
                    s.sql_query__table,
                    s.sql_query__table.c.sql_query_id == link_table.c.sql_query_id,
                )
            )
            .subquery("touched")
        )
        inside = (
            select(touched.c[owner_column.name])
            .where(touched.c.table_id.in_(tables))
            .distinct()
        )
        outside = (
            select(touched.c[owner_column.name])
            .where(touched.c.table_id.notin_(tables))
            .distinct()
        )
        deleted += len(
            store().query_write(
                delete(owner_table)
                .where(
                    owner_table.c.id.in_(inside),
                    owner_table.c.id.notin_(outside),
                )
                .returning(owner_table.c.id)
            )
        )
    return deleted, deleted_term_ids


def _delete_all_semantic() -> int:
    """Delete every semantic row, in every database.

    Unscoped, so ``PqlAnalysis``, ``TextAttribute`` and ``Analysis`` *are*
    included — nothing has to connect them to a database for this to reach
    them.
    """
    deleted = 0
    for table in (
        s.term_family,
        s.term,
        s.column_attribute,
        s.sql_attribute,
        s.text_attribute,
        s.analysis,
        s.pql_analysis,
        s.custom_analysis,
    ):
        deleted += len(store().query_write(delete(table).returning(table.c.id)))
    return deleted


def delete_semantic_layer(database_name: str | None = None) -> int:
    """Delete semantic rows and their pgvector embeddings. Catalog rows survive.

    Custom analyses, SQL and predictive alike, are part of what goes: they are
    user-authored, so nothing recompiles them afterwards.

    Returns the number of **pgvector rows** deleted, not database rows — the
    caller reports it as "embeddings removed". The row count is logged.
    """
    with write_transaction():
        deleted_term_ids = _delete_semantic_rows(database_name)
    return _delete_semantic_vectors(database_name, deleted_term_ids)


def _delete_semantic_rows(database_name: str | None) -> list[str]:
    """Return Term ids needing scoped vector cleanup after commit."""
    if database_name is None:
        deleted = _delete_all_semantic()
        deleted_term_ids = []
    else:
        deleted, deleted_term_ids = _delete_scoped_semantic(database_name)
    logger.info(
        "delete_semantic_layer: removed %d semantic rows for database %s",
        deleted,
        database_name or "<all>",
    )
    return deleted_term_ids


def _delete_semantic_vectors(
    database_name: str | None, deleted_term_ids: list[str]
) -> int:
    """The non-transactional half.

    pgvector lives in its own schema behind ``langchain_postgres``, on its own
    connection, so it cannot join the DAL's transaction. Run after the rows
    commit rather than before: a vector whose row is gone is dead weight the
    next embed pass overwrites, whereas a row whose vector is gone is a hit
    retrieval can no longer explain.
    """
    semantic_vdb = get_semantic_vdb()
    if database_name is None:
        semantic_deleted = semantic_vdb.delete_all()
    else:
        # Spare the vectors of rows the scoped delete left standing: a Term
        # shared with another database survives, and dropping its only vector
        # here left it unsearchable, since recompiling skips a table that
        # still has its Term (#499).
        candidates = semantic_vdb.metadata_ids_for_database(database_name)
        surviving = _surviving_semantic_ids(
            list(set(candidates).union(deleted_term_ids))
        )
        semantic_deleted = len(
            semantic_vdb.delete_by_database_keeping(database_name, surviving)
            if surviving
            else semantic_vdb.delete_by_database(database_name)
        )
        # A previously shared Term may still be tagged with the first database
        # reset. Once its last table goes, remove any remaining vectors by id.
        orphaned = [term for term in deleted_term_ids if term not in surviving]
        if orphaned:
            semantic_deleted += semantic_vdb.delete_by_ids(orphaned)

    logger.info(
        "delete_semantic_layer: removed %d semantic pgvector rows for database %s",
        semantic_deleted,
        database_name or "<all>",
    )
    return semantic_deleted


#: Semantic tables whose rows the semantic collection embeds.
_EMBEDDED_SEMANTIC_TABLES = (
    s.term,
    s.column_attribute,
    s.sql_attribute,
    s.custom_analysis,
    s.pql_analysis,
)


def _surviving_semantic_ids(candidate_ids: list[str]) -> set[str]:
    """Which of *candidate_ids* still have a semantic row."""
    surviving: set[str] = set()
    for start in range(0, len(candidate_ids), 1000):
        chunk = candidate_ids[start : start + 1000]
        for table in _EMBEDDED_SEMANTIC_TABLES:
            surviving.update(
                row["id"]
                for row in store().query_read(
                    select(table.c.id).where(table.c.id.in_(chunk))
                )
            )
    return surviving


def _delete_orphaned_statements(candidate_ids: list[str] | None = None) -> int:
    """Delete ``sql_query`` rows nothing references any more.

    "Orphan" is defined as having no link left in *any* of the four tables that
    point at a statement, not just the two the catalog cascade emptied. A
    statement can also be owned by a SqlAttribute or a CustomAnalysis, and those
    survive a data-layer reset — deleting on the catalog links alone would take
    the semantic tier's statements with it.

    *candidate_ids* narrows the sweep to statements the caller just unlinked.
    Without it this is a **global** delete of every unreferenced statement, and
    a statement is unreferenced for a moment during any ingest: ``add_query``
    inserts the ``sql_query`` row before its links, so a scoped reset running
    concurrently with an ingest of a *different* database would delete that
    in-flight row and the ingest would fail on a vanished foreign key. Scoped,
    the sweep can only touch rows the reset itself orphaned.

    ``None`` keeps the global behaviour, which is what a whole-store reset
    wants — there is no other database left to race with.
    """
    referenced = union(
        select(s.sql_query__table.c.sql_query_id),
        select(s.sql_query__column.c.sql_query_id),
        select(s.sql_attribute__sql.c.sql_query_id),
        select(s.custom_analysis__sql.c.sql_query_id),
    )
    statement = delete(s.sql_query).where(s.sql_query.c.id.not_in(referenced))
    if candidate_ids is not None:
        if not candidate_ids:
            return 0
        statement = statement.where(s.sql_query.c.id.in_(candidate_ids))
    removed = len(store().query_write(statement.returning(s.sql_query.c.id)))
    if removed:
        logger.info("delete_data_layer: removed %d orphaned statement rows", removed)
    return removed


def delete_data_layer(database_name: str | None = None) -> int:
    """Delete a database's catalog rows and its pgvector embeddings.

    Returns the number of pgvector rows deleted. The row deletes run as one
    transaction; the embeddings follow it, for the reason given on
    :func:`_delete_semantic_vectors`.
    """
    with write_transaction():
        _delete_data_rows(database_name)
    return _delete_data_vectors(database_name)


def _delete_data_rows(database_name: str | None = None) -> int:
    """The transactional half: catalog rows and the statements they orphaned.

    One ``DELETE`` on ``catalog_database``. Schemas, tables, columns, foreign
    keys, joins, statement links and zone targets all follow by cascade — which
    is the point of modelling ``CONTAINS`` as a parent FK rather than an edge
    table, and means a child table added later cannot be forgotten here.

    Statements are the exception and need the second delete below: ``sql_query``
    has no foreign key into the catalog, so the cascade takes its *links* and
    leaves the rows. Left behind they are invisible but not harmless — dedup
    matches on ``md5(sql_full_query)``, so the next ingest merges into the old
    row and ``total_counter`` accumulates across resets.

    Returns the number of pgvector rows deleted.
    """
    # The statements this database's tables reference, captured *before* the
    # cascade removes those links — afterwards there is no way back to them.
    candidates: list[str] | None = None
    if database_name is not None:
        candidates = [
            row["sql_query_id"]
            for row in store().query_read(
                select(s.sql_query__table.c.sql_query_id)
                .select_from(
                    s.sql_query__table.join(
                        s.catalog_table,
                        s.catalog_table.c.id == s.sql_query__table.c.table_id,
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
                .where(s.catalog_database.c.name == database_name)
                .distinct()
            )
        ]

    flag_untracked_of_sources(database_name)
    statement = delete(s.catalog_database)
    if database_name is not None:
        statement = statement.where(s.catalog_database.c.name == database_name)
    deleted_ids = [
        row["id"]
        for row in store().query_write(statement.returning(s.catalog_database.c.id))
    ]
    mark_reviews_of_deleted_sources(deleted_ids)
    mark_column_reviews_of_deleted_sources(deleted_ids)
    deleted = len(deleted_ids)
    logger.info(
        "delete_data_layer: removed %d database rows for database %s",
        deleted,
        database_name or "<all>",
    )
    _delete_orphaned_statements(candidates)
    return deleted


def _delete_data_vectors(database_name: str | None) -> int:
    """The non-transactional half — see :func:`_delete_semantic_vectors`.

    Covers every data-tier collection: the catalog's, the conversation turns',
    and the conversation graph's nodes and paths. Their rows are swept by the
    cascade off ``catalog_database``, but vectors are not foreign keys and
    nothing removes them implicitly -- a collection left out here would keep
    answering searches for rows that are gone.
    """
    data_deleted = 0
    for vdb in (
        get_data_vdb(),
        get_conversation_vdb(),
        get_conversation_semantic_vdb(),
        get_one_hop_path_vdb(),
    ):
        if database_name is None:
            data_deleted += vdb.delete_all()
        else:
            data_deleted += len(vdb.delete_by_database(database_name))

    logger.info(
        "delete_data_layer: removed %d data pgvector rows for database %s",
        data_deleted,
        database_name or "<all>",
    )
    return data_deleted


def delete_all_data(database_name: str | None = None) -> ResetResult:
    """Delete every trace of a database, both layers included.

    **Order matters**: the semantic rows are identified *through* the catalog — a Term by the tables that
    represent it, a SqlAttribute by the tables its SQL hits. Delete the catalog
    first and those links are already gone, so the semantic pass would find
    nothing to scope and leave every Term behind.

    The scope is held across both halves (:func:`hold_scope`), so an upload
    cannot recreate it between the commit and the vector deletes and lose its
    vectors to the second half.
    """
    with hold_scope(database_name):
        # Both layers in one transaction. Previously each delete autocommitted,
        # so a failure part-way through left the semantic layer gone and the
        # catalog intact -- and the semantic layer is user-authored, so nothing
        # recompiles it. That is exactly the half-state this function's
        # ordering rule exists to avoid, and the ordering alone could not
        # prevent it.
        with write_transaction():
            deleted_term_ids = _delete_semantic_rows(database_name)
            _delete_data_rows(database_name)

        # Outside the transaction on purpose: pgvector is reached over its own
        # connection and cannot be rolled back with the rows. Doing it after
        # the commit means a crash here leaves orphaned vectors, which the next
        # embed pass overwrites -- the tolerable direction of the two.
        semantic_rows = _delete_semantic_vectors(database_name, deleted_term_ids)
        data_rows = _delete_data_vectors(database_name)

    result = ResetResult(
        database_name=database_name,
        data_rows=data_rows,
        semantic_rows=semantic_rows,
    )
    logger.info(
        "delete_all_data: removed %d pgvector rows for database %s "
        "(%d data, %d semantic)",
        result.data_rows + result.semantic_rows,
        database_name,
        result.data_rows,
        result.semantic_rows,
    )
    return result
