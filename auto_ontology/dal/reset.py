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
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from sqlalchemy import delete, select, union

from auto_ontology.dal import schema as s
from auto_ontology.dal.column_attribute_reviews import (
    mark_column_reviews_of_deleted_sources,
)
from auto_ontology.dal.scope_lock import hold_operator_reset, hold_scope
from auto_ontology.dal.session import WriteTransaction, store, write_transaction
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

_NO_IDENTITY_ROW = object()
_VECTOR_ATTEMPTS = 3
_VECTOR_RETRY_BACKOFF_S = 1.0


class ResetMode(StrEnum):
    """Why a reset is running.

    ``DELETE_CLEANUP``: queued by a connection delete; the successor
    guard applies, because a same-name connection created since the
    delete owns the graph now. ``OPERATOR_RESET``: an operator asked
    to wipe this database's ingested data (``POST /ingest/delete``);
    no guard, and the connection identity row/secret are preserved.
    """

    DELETE_CLEANUP = "delete_cleanup"
    OPERATOR_RESET = "operator_reset"


@dataclass
class ResetResult:
    """Summary of what a :func:`delete_all_data` call removed."""

    #: ``None`` when the reset covered every database, matching
    #: ``delete_all_data``'s own optional argument.
    database_name: str | None
    data_rows: int
    semantic_rows: int
    #: ``"deleted"``, ``"skipped_successor"`` when delete-cleanup
    #: stood down for a proven successor, ``"vectors_pending"`` or
    #: ``"commit_unknown"`` for the typed partial errors --
    #: distinguishable from a reset that ran and found nothing, so
    #: "202 but kept everything" is observable.
    status: str = "deleted"


class ResetVectorsPendingError(RuntimeError):
    """Relational wipe committed; vector cleanup did not finish.

    Terminal for callers' retry loops: re-running the whole reset
    would issue a second relational wipe by name and could delete
    data written after the first commit. Orphaned vectors are the
    documented tolerable direction; the next embed pass overwrites
    them. ``result`` carries status ``"vectors_pending"``.
    """

    def __init__(self, result: ResetResult) -> None:
        super().__init__(
            f"reset of {result.database_name!r} committed its rows but "
            "vector cleanup did not finish"
        )
        self.result = result


class ResetCommitUnknownError(RuntimeError):
    """The relational commit was attempted and its outcome is unknown.

    The commit may have landed with only its acknowledgment lost,
    so the wipe may already have happened. Terminal for callers'
    retry loops, like :class:`ResetVectorsPendingError`: re-running
    the reset by name could delete data written since. Vector
    cleanup is not attempted either, since deleting vectors for
    rows that may have survived is the bad direction. ``result``
    carries status ``"commit_unknown"``; operator reset is the
    recovery once the target is re-verified.
    """

    def __init__(self, result: ResetResult) -> None:
        super().__init__(
            f"reset of {result.database_name!r} attempted its commit "
            "and the outcome is unknown; not retrying the wipe"
        )
        self.result = result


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


def _delete_data_vectors(
    database_name: str | None, done: dict[int, int] | None = None
) -> int:
    """The non-transactional half — see :func:`_delete_semantic_vectors`.

    Covers every data-tier collection: the catalog's, the conversation turns',
    and the conversation graph's nodes and paths. Their rows are swept by the
    cascade off ``catalog_database``, but vectors are not foreign keys and
    nothing removes them implicitly -- a collection left out here would keep
    answering searches for rows that are gone.
    """
    # Per-collection ledger: a retry after a later collection failed
    # must neither recount nor lose the collections already emptied.
    ledger = done if done is not None else {}
    for index, factory in enumerate(
        (
            get_data_vdb,
            get_conversation_vdb,
            get_conversation_semantic_vdb,
            get_one_hop_path_vdb,
        )
    ):
        if index in ledger:
            continue
        vdb = factory()
        if database_name is None:
            ledger[index] = vdb.delete_all()
        else:
            ledger[index] = len(vdb.delete_by_database(database_name))
    data_deleted = sum(ledger.values())

    logger.info(
        "delete_data_layer: removed %d data pgvector rows for database %s",
        data_deleted,
        database_name or "<all>",
    )
    return data_deleted


def _successor_exists(
    database_name: str, preexisting_identities: list[str] | None
) -> bool:
    """Whether a successor identity appeared since the delete.

    Without a delete-time snapshot (``None``), any live connection in
    the equivalence class counts, as before. With one, only an
    identity outside the snapshot is a successor: a sibling that
    already existed at delete time does not veto cleanup of the
    detached exact name, while the deleted name reappearing (never
    in its own snapshot) or a new variant does. An unreadable
    record with no stored payload outside the snapshot raises:
    unknown is not a successor (standing down would lose the
    cleanup forever) and not absent either, so the caller retries
    bounded. Inside the snapshot it is ignored, and a corrupt or
    stored-payload record is a proven successor.
    """
    from auto_ontology.dal.connections import (
        connection_exists,
        live_connection_identities,
    )

    if preexisting_identities is None:
        return connection_exists(database_name)
    snapshot = set(preexisting_identities)
    return bool(live_connection_identities(database_name, snapshot) - snapshot)


def delete_all_data(
    database_name: str | None = None,
    mode: ResetMode = ResetMode.DELETE_CLEANUP,
    preexisting_identities: list[str] | None = None,
    env_successor_check: Callable[[], bool] | None = None,
) -> ResetResult:
    """Delete every trace of a database, both layers included.

    **Order matters**: the semantic rows are identified *through* the catalog — a Term by the tables that
    represent it, a SqlAttribute by the tables its SQL hits. Delete the catalog
    first and those links are already gone, so the semantic pass would find
    nothing to scope and leave every Term behind.

    The scope is held across both halves (:func:`hold_scope`), so an upload
    cannot recreate it between the commit and the vector deletes and lose its
    vectors to the second half.

    *mode* says why this reset is running (see :class:`ResetMode`).
    Delete-cleanup is guarded: a proven same-name successor stands it
    down, and a failed successor check raises (unknown is not
    successor) so the caller can retry instead of losing the cleanup
    forever. Operator reset is unguarded and preserves the connection
    identity row/secret. Residual risk, by design: there is no durable
    cleanup tombstone, so a process restart between delete and
    cleanup, or recreating the name before cleanup runs, can still
    orphan the old graph; operator reset is the recovery, since an
    empty catalog row alone is not evidence of a prior detach (an
    ingested env database is exactly such a row). The delete path
    snapshots the other live identities in the name's equivalence
    class and travels them with the queued reset, so a distinct
    variant sibling that already existed at delete time does not
    veto cleanup; only an identity appearing since stands it down.
    Residuals the snapshot cannot close: a sibling deleted and
    recreated under the same exact spelling inside the queue
    window is indistinguishable by name (no incarnation id), and
    if two siblings' backends report the same exact graph name,
    their graphs were already merged and the exact reset wipes the
    merged graph. Both need a surrogate identity/generation, a
    maintainer schema decision. A commit whose acknowledgment is
    lost raises :class:`ResetCommitUnknownError` and is never
    auto-retried; that cleanup may be lost until an operator
    re-verifies and resets.
    """
    mode = ResetMode(mode)
    if mode is ResetMode.OPERATOR_RESET and database_name is None:
        raise ValueError("operator reset requires a database_name")
    lock = (
        hold_operator_reset(database_name)
        if mode is ResetMode.OPERATOR_RESET and database_name is not None
        else hold_scope(database_name)
    )
    with lock:
        if database_name is not None and mode is ResetMode.DELETE_CLEANUP:
            # The reset is queued by name alone, so by the time it runs
            # a same-name successor may already exist and be ingested.
            # Writers share the scope across their row+Vault halves, so
            # under the exclusive scope lock this check is atomic
            # against create: a live connection (row JSON or Vault
            # secret, corrupt included) means the reset's incarnation
            # is gone and the successor's graph must not be erased.
            # Tri-state: absent -> proceed, proven successor -> stand
            # down, check failure -> raise for a bounded retry. The
            # old code collapsed unknown into successor and dropped
            # the cleanup forever, with no supported way to resubmit.
            # Env ownership is evaluated here, under the same lock,
            # so eligibility and the probe read the instant the wipe
            # is authorized; the callback keeps dal free of an
            # ingestion_service import.
            if _successor_exists(database_name, preexisting_identities) or (
                env_successor_check is not None and env_successor_check()
            ):
                logger.info(
                    "delete_all_data: a live connection named %s exists; "
                    "skipping the queued reset",
                    database_name,
                )
                return ResetResult(
                    database_name=database_name,
                    data_rows=0,
                    semantic_rows=0,
                    status="skipped_successor",
                )
        # Both layers in one transaction. Previously each delete autocommitted,
        # so a failure part-way through left the semantic layer gone and the
        # catalog intact -- and the semantic layer is user-authored, so nothing
        # recompiles it. That is exactly the half-state this function's
        # ordering rule exists to avoid, and the ordering alone could not
        # prevent it.
        # Phase-typed failure: pre-commit, nothing wiped and the
        # caller may retry bounded; post-commit-attempt, the wipe
        # may already have landed, so convert to the typed terminal
        # error instead of letting a retry wipe by name again.
        txn: WriteTransaction | None = None
        try:
            with write_transaction() as txn:
                identity = (
                    _capture_identity_row(database_name)
                    if mode is ResetMode.OPERATOR_RESET and database_name is not None
                    else _NO_IDENTITY_ROW
                )
                _delete_semantic_rows(database_name)
                _delete_data_rows(database_name)
                if database_name is not None:
                    _restore_identity_row(database_name, identity)
        except Exception:
            if getattr(txn, "commit_attempted", False):
                raise ResetCommitUnknownError(
                    ResetResult(
                        database_name=database_name,
                        data_rows=0,
                        semantic_rows=0,
                        status="commit_unknown",
                    )
                ) from None
            raise

        # Outside the transaction on purpose: pgvector is reached over its own
        # connection and cannot be rolled back with the rows. Doing it after
        # the commit means a crash here leaves orphaned vectors, which the next
        # embed pass overwrites -- the tolerable direction of the two.
        # Retry the vector phase here, still holding the scope lock,
        # so writers stay out across the backoff and no caller retry
        # ever re-runs the relational wipe above. Exhaustion raises
        # the typed partial error: terminal, never a second wipe.
        delay = _VECTOR_RETRY_BACKOFF_S
        # Phase ledger: completed phases are skipped on retry and
        # their counts kept, so the result reports every row this
        # call removed, including in the vectors-pending partial.
        semantic_rows = 0
        semantic_done = False
        data_ledger: dict[int, int] = {}
        data_rows = 0
        for attempt in range(1, _VECTOR_ATTEMPTS + 1):
            try:
                if not semantic_done:
                    semantic_rows = _delete_semantic_vectors(database_name)
                    semantic_done = True
                data_rows = _delete_data_vectors(database_name, data_ledger)
                break
            except Exception:
                data_rows = sum(data_ledger.values())
                if attempt >= _VECTOR_ATTEMPTS:
                    raise ResetVectorsPendingError(
                        ResetResult(
                            database_name=database_name,
                            data_rows=data_rows,
                            semantic_rows=semantic_rows,
                            status="vectors_pending",
                        )
                    ) from None
                logger.exception(
                    "Vector cleanup attempt %d/%d failed for database %s; "
                    "retrying under the scope lock",
                    attempt,
                    _VECTOR_ATTEMPTS,
                    database_name,
                )
                time.sleep(delay)
                delay *= 2

    result = ResetResult(
        database_name=database_name,
        data_rows=data_rows,
        semantic_rows=semantic_rows,
        status="deleted",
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


def _capture_identity_row(database_name: str) -> object:
    """The catalog row's stored connection value, exactly as stored.

    Operator reset deletes the row itself (cascade), which is where
    legacy connection JSON lives; capturing the value first is what
    lets the identity survive the wipe. The sentinel means no row
    existed at all, distinct from every stored JSON value -- SQL
    NULL (Vault-backed), a bare string, false, 0, [] and {} are all
    preserved as themselves, corrupt included.
    """
    rows = store().query_read(
        select(s.catalog_database.c.connection).where(
            s.catalog_database.c.name == database_name
        )
    )
    if not rows:
        return _NO_IDENTITY_ROW
    return rows[0]["connection"]


def _restore_identity_row(database_name: str, identity: object) -> None:
    """Re-insert the identity row an operator reset just deleted.

    The Vault secret is untouched throughout; for a Vault-backed
    connection the payload is empty and the row alone is the
    identity listing iterates. Runs inside the reset transaction,
    under the operator lock, so no edit can interleave.
    """
    from auto_ontology.dal.connections import insert_connection

    if identity is _NO_IDENTITY_ROW:
        return
    # "" is insert_connection's spelling of SQL NULL; every other
    # stored value round-trips through json.dumps, strings included,
    # so a bare-string payload is not handed to json.loads raw and
    # falsey values are not laundered into an empty row.
    payload = "" if identity is None else json.dumps(identity)
    insert_connection(connection=payload, database_name=database_name)
