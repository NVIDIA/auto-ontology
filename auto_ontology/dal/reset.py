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

import json
import logging
from contextlib import nullcontext
from dataclasses import dataclass

from sqlalchemy import delete, select, union, update

from auto_ontology.connectors.file_database import is_file_database
from auto_ontology.connectors.vault import delete_secrets, is_vault_configured
from auto_ontology.dal import schema as s
from auto_ontology.dal.column_attribute_reviews import (
    mark_column_reviews_of_deleted_sources,
)
from auto_ontology.dal.scope_lock import hold_scope, try_lock_scope_for_reset
from auto_ontology.dal.session import store, write_transaction
from auto_ontology.dal.sql_attribute_reviews import (
    flag_untracked_of_sources,
    mark_reviews_of_deleted_sources,
)
from auto_ontology.infra.connection_work import ConnectionWorkBusy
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


def _delete_scoped_semantic(database_name: str) -> int:
    """Delete the semantic rows belonging to one database.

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
    deleted += len(
        store().query_write(
            delete(s.term).where(s.term.c.id.in_(term_ids)).returning(s.term.c.id)
        )
    )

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
    return deleted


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
        _delete_semantic_rows(database_name)
    return _delete_semantic_vectors(database_name)


def _delete_semantic_rows(database_name: str | None) -> int:
    """The transactional half: semantic rows only, no embeddings."""
    if database_name is None:
        deleted = _delete_all_semantic()
    else:
        deleted = _delete_scoped_semantic(database_name)
    logger.info(
        "delete_semantic_layer: removed %d semantic rows for database %s",
        deleted,
        database_name or "<all>",
    )
    return deleted


def _delete_semantic_vectors(database_name: str | None) -> int:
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
        semantic_deleted = len(semantic_vdb.delete_by_database(database_name))

    logger.info(
        "delete_semantic_layer: removed %d semantic pgvector rows for database %s",
        semantic_deleted,
        database_name or "<all>",
    )
    return semantic_deleted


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


# A detached row can retain this non-secret cleanup instruction until Vault
# acknowledges deletion. The catalog row lock serializes it with name reuse.
PENDING_VAULT_DELETE = {"_pending_vault_delete": True}
VAULT_DELETE_CONFIRMED = {"_vault_delete_confirmed": True}


def _delete_named_vault_secret(database_name: str) -> None:
    if not database_name or not database_name.strip():
        raise ValueError("A database name is required for credential removal.")
    if not is_vault_configured():
        raise RuntimeError(
            "Vault is required to finish the pending credential removal."
        )
    delete_secrets(database_name)


def finish_pending_vault_delete(database_name: str) -> None:
    table = s.catalog_database
    with write_transaction():
        marked = (
            (table.c.name == database_name)
            & table.c.connection_reset_pending
            & (table.c.connection == PENDING_VAULT_DELETE)
        )
        if store().query_read(select(table.c.id).where(marked).with_for_update()):
            _delete_named_vault_secret(database_name)
            store().query_write(
                update(table).where(marked).values(connection=VAULT_DELETE_CONFIRMED)
            )


def reset_connection_data(database_name: str, *, only_if_detached: bool) -> ResetResult:
    """Complete a service reset while saves of the same catalog row wait.

    Settings records a pending removal when it detaches the connection. Every
    save clears that marker, including credential-only Vault connections.
    """
    if not database_name:
        raise ValueError("A database name is required for a connection reset.")
    # Manual resets can have a post-commit vector sweep. Detached-only cleanup
    # lives inside one transaction and only needs the scope when it finds work.
    with nullcontext() if only_if_detached else hold_scope(database_name):
        with write_transaction():
            rows = store().query_read(
                select(
                    s.catalog_database.c.connection_reset_pending,
                    s.catalog_database.c.file_revision,
                    s.catalog_database.c.connection,
                )
                .where(s.catalog_database.c.name == database_name)
                .with_for_update()
            )
            if not only_if_detached and not (
                rows and rows[0]["connection_reset_pending"]
            ):
                from auto_ontology.connectors.registry import environment_file_revision

                if environment_file_revision(database_name):
                    logger.info(
                        "Skipping reset of configured file source %s", database_name
                    )
                    return ResetResult(database_name, 0, 0)

            if not rows:
                # A completed Settings reset has already cleared every vector. A manual
                # reset can also sweep older orphaned vectors. The worker serializes
                # that sweep with file ingestion, and never touches a newly inserted row.
                if only_if_detached:
                    return ResetResult(database_name, 0, 0)
                return ResetResult(
                    database_name,
                    _delete_data_vectors(database_name),
                    _delete_semantic_vectors(database_name),
                )

            row = rows[0]
            if only_if_detached and not row["connection_reset_pending"]:
                return ResetResult(database_name, 0, 0)
            settings = row["connection"]
            if isinstance(settings, str) and settings:
                settings = json.loads(settings)
            if row["connection_reset_pending"] and (
                row["file_revision"]
                or settings not in (None, PENDING_VAULT_DELETE, VAULT_DELETE_CONFIRMED)
            ):
                # Preserve a replacement already written before the SQL fence was installed.
                raise ConnectionWorkBusy(
                    "A pending removal contains active settings. Reconcile the connection before cleanup or name reuse."
                )
            if row["file_revision"] or (
                settings and is_file_database(settings.get("type"))
            ):
                logger.info(
                    "Skipping reset of active managed file connection %s", database_name
                )
                return ResetResult(database_name, 0, 0)

            if row["connection_reset_pending"]:
                # Settings may already hold the catalog row in an outer save transaction.
                # A transcript holding the scope could need that row to finish. Never
                # wait for its lock here. Roll back and leave the marker for a retry.
                if only_if_detached and not try_lock_scope_for_reset(database_name):
                    raise ConnectionWorkBusy(
                        f"Connection {database_name!r} is busy with a transcript or reset. Please retry cleanup."
                    )
                if settings in (PENDING_VAULT_DELETE, VAULT_DELETE_CONFIRMED):
                    # An older API may have written to Vault before its catalog
                    # upsert was refused. Erase again before releasing the name.
                    _delete_named_vault_secret(database_name)
            _delete_semantic_rows(database_name)
            _delete_data_rows(database_name)
            if row["connection_reset_pending"]:
                # A vector failure rolls back the row deletion and keeps the retry marker.
                return _delete_all_vectors(database_name)
        # Manual resets commit the rows before the non-transactional vector deletes.
        return _delete_all_vectors(database_name)


def delete_all_data(database_name: str | None = None) -> ResetResult:
    """Delete every trace of a database, both layers included.

    **Order matters**: the semantic rows are identified *through* the catalog — a Term by the tables that
    represent it, a SqlAttribute by the tables its SQL hits. Delete the catalog
    first and those links are already gone, so the semantic pass would find
    nothing to scope and leave every Term behind.
    """
    # Hold transcript writers out until both their rows and vectors are gone.
    with hold_scope(database_name):
        with write_transaction():
            _delete_semantic_rows(database_name)
            _delete_data_rows(database_name)
        return _delete_all_vectors(database_name)


def _delete_all_vectors(database_name: str | None) -> ResetResult:
    # pgvector uses separate connections. A direct reset commits its catalog
    # changes above. The Settings worker holds an outer transaction until the
    # vector calls return so a failed cleanup keeps its pending marker.
    semantic_rows = _delete_semantic_vectors(database_name)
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
