# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bring a database's Table/Column VDB rows in line with its stored catalog.

Re-ingesting used to delete every row of the database and embed the whole
catalog again, though a re-ingest typically changes a handful of tables. This
builds the text each row *should* have from the stored catalog, compares it with
the text each stored row was embedded from, and embeds only the difference:

* a row with no stored counterpart is new -- embed it;
* a row whose stored text differs is changed -- embed it and replace the old one;
* a stored row with no counterpart is gone -- delete it;
* anything else is untouched.

Comparing text is what makes the rules fall out without being listed. A table's
text lists its columns, so a column added, dropped, retyped or re-described
changes its table's text and the table is re-embedded with it; a table
description appears only in the table's own text and nothing else moves.

Known limitation: sample values churn. A column's text includes its first five
sample values, and those are refreshed from the source on every ingest
(``_SOURCE_OWNED`` in ``catalog/store/schemas.py``). A source that returns them
in a different order, or a different sample, on each run makes every such
column's text differ, so those columns -- and nothing else -- are re-embedded on
each ingest even though the schema has not moved. Nothing here normalises them,
deliberately: sample values are part of what retrieval matches on, so which ones
count as "the same" is a decision to take on evidence. On a real unchanged
database, check the ``Catalog embeddings for <db>: N new or changed, ...`` log
line; a steady non-zero N on an unchanged schema is this. The fix, if needed, is
to sort the values (or drop them) before they are compared, in
:func:`diff_rows`, not to loosen the comparison for the whole text.

A row stamped with a different embedding model than the current one counts as
changed, since its text matching says nothing about its vector. A row with no
stamp is taken to be current, which is a blind spot: rows written before the
stamp existed carry none, so after a model switch they are not re-embedded.
Rebuild them under the new model with ``python -m
auto_ontology.utils.rebuild_catalog_embeddings <database_name> --force``, which re-embeds
every Table/Column row and touches nothing else. (The ingest delete is not that:
it removes the catalog and the user-authored semantic layer too.) Every writer of catalog rows must call
:func:`~auto_ontology.utils.embedding.stamp_embed_model`, or it hides the next
model change the same way.

The catalog and vector diff are read under the source's refresh lock. The
lock is released during remote embedding and reacquired for each chunk.
If a newer (even unfinished) publication took over, the old sync discards
its remaining work rather than restoring or replacing obsolete vectors.

A changed row is replaced without a gap: the new row is written first (upsert),
and only then are the older copies of that node deleted, so a crash between the
two leaves a duplicate -- which the next run replaces -- rather than a missing
node.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from auto_ontology.catalog.constants import Labels
from auto_ontology.dal.catalog_refreshes import (
    CatalogRefreshBusy,
    catalog_publication_state,
    confirmed_empty_catalog,
    ensure_lock_held,
    lock_refresh,
    unreadable_catalog_relations,
)
from auto_ontology.dal.datasources import fetch_tables_and_columns_by_database
from auto_ontology.utils.embedding import (
    EmbedParams,
    batch_embed_chunks,
    stamp_embed_model,
)
from auto_ontology.utils.embedding_rows import CatalogEmbeddingRowsOp
from auto_ontology.vdb import get_data_vdb
from auto_ontology.vdb.records import to_vdb_records

logger = logging.getLogger(__name__)

_LABELS = [Labels.TABLE, Labels.COLUMN]

# Databases already warned about unstamped rows, so a long-lived scheduler
# says it once per process rather than on every ingest.
_warned_unstamped: set[str] = set()


@dataclass(frozen=True)
class EmbedDiff:
    to_embed: list[dict[str, Any]]
    #: Changed nodes, mapped to the ids of the stored rows that were read for
    #: them: exactly the rows to delete once the replacement is written.
    replaced: dict[str, list[str]]
    #: Ids of rows whose node is no longer in the catalog.
    removed: set[str]
    unchanged: int


def _row_id(row: dict[str, Any]) -> str | None:
    node_id = (row.get("metadata") or {}).get("id")
    return str(node_id) if node_id else None


def diff_rows(
    wanted: list[dict[str, Any]],
    stored: dict[str, list[tuple[str, str | None, str]]],
    embed_model: str,
    *,
    force: bool = False,
) -> EmbedDiff:
    """Split *wanted* rows against *stored* ones into embed / replace / remove.

    With *force* every wanted row is embedded, and replaces its stored one.
    """
    to_embed: list[dict[str, Any]] = []
    replaced: dict[str, list[str]] = {}
    unchanged = 0
    seen: set[str] = set()

    for row in wanted:
        node_id = _row_id(row)
        if node_id is None:
            continue
        seen.add(node_id)
        existing = stored.get(node_id)
        if not existing:
            to_embed.append(row)
            continue
        # Full-text comparison, sample values included -- see the module
        # docstring for why that can re-embed unchanged columns every run.
        text = str(row.get("text", "")).strip()
        clean = len(existing) == 1 and (existing[0][0] or "").strip() == text
        current = all(model in (None, embed_model) for _, model, _ in existing)
        if clean and current and not force:
            unchanged += 1
            continue
        replaced[node_id] = [row_id for _, _, row_id in existing]
        to_embed.append(row)

    return EmbedDiff(
        to_embed=to_embed,
        replaced=replaced,
        removed=set(stored) - seen,
        unchanged=unchanged,
    )


class IncompleteSyncError(RuntimeError):
    """Rows that needed embedding were not written, or there was nothing to read.

    *retryable* is whether running the same thing again can help: a chunk the
    endpoint refused might go through, a misspelt database name will not.
    """

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


def _warn_unstamped(
    database_name: str, stored: dict[str, list[tuple[str, str | None, str]]]
) -> None:
    """Say once per process that unstamped rows hide a later model switch.

    Rows written before the stamp existed count as current, so after the
    embedding model changes they are not detected as stale.
    """
    unstamped = sum(
        1 for rows in stored.values() for _, model, _ in rows if model is None
    )
    if not unstamped or database_name in _warned_unstamped:
        return
    _warned_unstamped.add(database_name)
    logger.warning(
        "%d embedding row(s) of %s have no embed_model stamp; if the embedding "
        "model has changed or will change, run "
        "python -m auto_ontology.utils.rebuild_catalog_embeddings %s --force",
        unstamped,
        database_name,
        database_name,
    )


def _nothing_to_sync(reason: str, strict: bool) -> int:
    """Leave the embeddings alone because the catalog read is not to be trusted.

    An ordinary sync warns and carries on. A strict one is a request to rebuild
    something, so rebuilding nothing is a failure: it is also what a misspelt
    database name looks like.
    """
    if strict:
        raise IncompleteSyncError(f"{reason}; its embeddings were not rebuilt")
    logger.warning("%s; leaving its embeddings untouched", reason)
    return 0


def _defer_sync(database_name: str, reason: str, strict: bool, written: int) -> int:
    message = f"Catalog embedding sync for {database_name} interrupted: {reason}"
    if strict:
        raise IncompleteSyncError(message, retryable=True)
    logger.warning("%s; discarding remaining work", message)
    return written


def sync_catalog_embeddings(
    database_name: str,
    params: EmbedParams,
    *,
    force: bool = False,
    strict: bool = False,
) -> int:
    """Embed what changed in *database_name*'s catalog; returns rows written.

    With *force*, re-embed every row regardless: the way to rebuild the vectors
    under a new embedding model without touching the catalog.

    The embed step skips a chunk it cannot embed rather than failing the run, so
    an ordinary ingest finishes with those rows still to do -- the next one picks
    them up. With *strict*, that is an :class:`IncompleteSyncError` instead, for a
    caller that reports completion (the rebuild command): written rows alone say
    nothing about the ones that were not. Even without *strict*, an unfinished
    publication that blocks empty-catalog cleanup raises ``IncompleteSyncError``.
    """
    try:
        with lock_refresh(database_name) as lock:
            tables_df, columns_df = fetch_tables_and_columns_by_database(database_name)
            publication, pending = catalog_publication_state(database_name)
            if pending:
                # For an empty catalog, returning zero would be indistinguishable
                # from having successfully removed the previous catalog's vectors.
                empty_catalog = tables_df.empty and columns_df.empty
                return _defer_sync(
                    database_name,
                    "unfinished catalog refresh",
                    strict or empty_catalog,
                    0,
                )
            ensure_lock_held(lock, database_name)
            if tables_df.empty:
                # An empty read by itself is not permission to delete vectors.
                # A published partial refresh with no stored tables has only
                # new unreadable relations; there are no old survivors to keep.
                if (
                    columns_df.empty
                    and not strict
                    and (
                        unreadable_catalog_relations(database_name)
                        or confirmed_empty_catalog(database_name)
                    )
                ):
                    vdb = get_data_vdb()
                    stored = vdb.fetch_rows_for_diff(database_name, _LABELS)
                    if stored:
                        deleted = vdb.delete_superseded(
                            {
                                node_id: [row_id for _, _, row_id in rows]
                                for node_id, rows in stored.items()
                            },
                            preserve_upserted=False,
                        )
                        logger.info(
                            "Removed %d catalog vectors for empty source %s",
                            deleted,
                            database_name,
                        )
                    return 0
                return _nothing_to_sync(
                    f"No tables are stored for database {database_name}", strict
                )
            if columns_df.empty:
                # This is a partial read, not a catalog. Acting on it would
                # delete every stored Column row.
                return _nothing_to_sync(
                    f"Database {database_name} has {len(tables_df)} stored table(s) but "
                    "no columns",
                    strict,
                )

            built = (
                CatalogEmbeddingRowsOp(database_name=database_name)
                .process((tables_df, columns_df))
                .to_dict(orient="records")
            )
            # One row per node, even when multiple catalog rows build it.
            wanted = list({_row_id(r): r for r in built if _row_id(r)}.values())
            stamp_embed_model(wanted, params)
            vdb = get_data_vdb()
            stored = vdb.fetch_rows_for_diff(database_name, _LABELS)
            if not force:
                _warn_unstamped(database_name, stored)
            diff = diff_rows(wanted, stored, params.model_name, force=force)
            # Remove gone nodes before embedding so an endpoint failure cannot
            # leave them searchable. Their diff is still protected here.
            if diff.removed:
                vdb.delete_by_ids(sorted(diff.removed))
    except CatalogRefreshBusy as exc:
        if not strict:
            # In particular, an empty refresh must not report success if it
            # never got the chance to clean up its old vectors.
            raise
        return _defer_sync(database_name, str(exc), strict, 0)

    logger.info(
        "Catalog embeddings for %s: %d new or changed, %d removed, %d unchanged",
        database_name,
        len(diff.to_embed),
        len(diff.removed),
        diff.unchanged,
    )

    written = 0
    for chunk in batch_embed_chunks(diff.to_embed, params, label=database_name):
        records = to_vdb_records(chunk)
        if not records:
            continue
        try:
            with lock_refresh(database_name):
                if catalog_publication_state(database_name) != (publication, False):
                    return _defer_sync(
                        database_name, "catalog changed", strict, written
                    )
                # Publish the replacement before deleting old copies. Both
                # mutations are fenced by the source lock.
                written += vdb.run(records, upsert=True)
                vdb.delete_superseded(
                    {
                        node_id: diff.replaced[node_id]
                        for node_id in (str(r["metadata"]["id"]) for r in records[0])
                        if node_id in diff.replaced
                    }
                )
        except CatalogRefreshBusy as exc:
            return _defer_sync(database_name, str(exc), strict, written)

    if written < len(diff.to_embed):
        message = (
            f"{len(diff.to_embed) - written} of {len(diff.to_embed)} row(s) of "
            f"{database_name} were not embedded"
        )
        if strict:
            raise IncompleteSyncError(message, retryable=True)
        # New and changed rows come up again on the next sync. A row re-embedded
        # only because of *force* does not: its old vector still matches.
        logger.warning("%s; new or changed rows are retried on the next sync", message)

    return written
