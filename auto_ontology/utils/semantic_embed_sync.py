# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reconcile semantic-layer VDB vectors against the committed store.

Placement-keyed twin of :mod:`auto_ontology.utils.catalog_embed_sync`.
Unlike catalog tables and columns, a semantic entity (``Term``,
``ColumnAttribute``, ``SqlAttribute``, ``CustomAnalysis``, ``PqlAnalysis``)
can hold one row per ``(id, database_name)`` placement (with ``""`` for
entities not tied to a cataloged database). Writes go through
``vdb.run(records, by_placement=True)`` so sibling database placements never
overwrite each other, and deletions are opt-in via ``prune=True`` and scoped to
exact ``(id, database_name)`` placements.
"""

from __future__ import annotations

import logging
from typing import Any

from auto_ontology.catalog.constants import Labels
from auto_ontology.dal.model_interchange import build_all_semantic_rows
from auto_ontology.semantic.constants import (
    LABEL_COLUMN_ATTRIBUTE,
    LABEL_PQL_ANALYSIS,
    LABEL_SQL_ATTRIBUTE,
    LABEL_TERM,
)
from auto_ontology.utils.catalog_embed_sync import (
    IncompleteSyncError,
    count_unstamped_rows,
    diff_rows,
)
from auto_ontology.utils.embedding import (
    EmbedParams,
    batch_embed_chunks,
    stamp_embed_model,
)
from auto_ontology.vdb import get_semantic_vdb
from auto_ontology.vdb.records import to_vdb_records

logger = logging.getLogger(__name__)

_LABELS = [
    LABEL_TERM,
    LABEL_COLUMN_ATTRIBUTE,
    LABEL_SQL_ATTRIBUTE,
    Labels.CUSTOM_ANALYSIS,
    LABEL_PQL_ANALYSIS,
]

_warned_unstamped: set[str | None] = set()


def _placement_key(row: dict[str, Any]) -> tuple[str, str] | None:
    metadata = row.get("metadata") or {}
    node_id = metadata.get("id")
    if not node_id:
        return None
    return (str(node_id), metadata.get("database_name") or "")


def _scope_text(database_name: str | None) -> str:
    return f" for database {database_name}" if database_name is not None else ""


def _warn_unstamped(
    database_name: str | None,
    stored: dict[tuple[str, str], list[tuple[str, str | None, str]]],
) -> None:
    unstamped = count_unstamped_rows(stored)
    if not unstamped or database_name in _warned_unstamped:
        return
    _warned_unstamped.add(database_name)
    flag = f" --database {database_name}" if database_name is not None else ""
    logger.warning(
        "%d semantic embedding row(s)%s have no embed_model stamp; if the "
        "embedding model has changed or will change, run "
        "python -m auto_ontology.utils.rebuild_semantic_embeddings%s --force",
        unstamped,
        _scope_text(database_name),
        flag,
    )


def sync_semantic_embeddings(
    params: EmbedParams,
    *,
    database_name: str | None = None,
    force: bool = False,
    strict: bool = False,
    prune: bool = False,
) -> int:
    """Reconcile semantic VDB placements with committed state; return rows written.

    Stored VDB rows are read *before* committed rows so an entity created and
    embedded concurrently cannot be mistaken for an orphan and pruned.
    """
    vdb = get_semantic_vdb()
    stored = vdb.fetch_placement_rows_for_diff(_LABELS, database_name=database_name)
    built = build_all_semantic_rows(database_name=database_name)
    if not built:
        reason = f"No semantic nodes are stored{_scope_text(database_name)}"
        if strict:
            raise IncompleteSyncError(f"{reason}; semantic embeddings were not rebuilt")
        logger.warning("%s; leaving semantic embeddings untouched", reason)
        return 0

    deduped: dict[tuple[str, str], dict[str, Any]] = {}
    for row in built:
        key = _placement_key(row)
        if key is not None:
            deduped[key] = row
    wanted = list(deduped.values())
    stamp_embed_model(wanted, params)

    if not force:
        _warn_unstamped(database_name, stored)
    diff = diff_rows(wanted, stored, params.model_name, force=force, key=_placement_key)
    scope = database_name or "all databases"
    logger.info(
        "Semantic embeddings (%s): %d new or changed, %d removed, %d unchanged",
        scope,
        len(diff.to_embed),
        len(diff.removed),
        diff.unchanged,
    )

    if diff.removed:
        if prune:
            vdb.delete_placements(sorted(diff.removed))
        else:
            logger.info(
                "Semantic embeddings (%s): %d orphaned placement(s) kept "
                "(pass --prune to remove)",
                scope,
                len(diff.removed),
            )

    written = 0
    for chunk in batch_embed_chunks(diff.to_embed, params, label=f"semantic:{scope}"):
        records = to_vdb_records(chunk)
        if not records:
            continue
        # Write by deterministic placement id first so another database's row for
        # the same entity is never overwritten and a failed embed never drops old rows.
        written += vdb.run(records, by_placement=True)
        chunk_replaced = {
            placement: diff.replaced[placement]
            for record in records[0]
            if (placement := _placement_key(record)) is not None
            and placement in diff.replaced
        }
        if chunk_replaced:
            vdb.delete_superseded_placements(chunk_replaced)

    if written < len(diff.to_embed):
        message = (
            f"{len(diff.to_embed) - written} of {len(diff.to_embed)} semantic "
            f"row(s) ({scope}) were not embedded"
        )
        if strict:
            raise IncompleteSyncError(message, retryable=True)
        logger.warning("%s; new or changed rows are retried on the next sync", message)

    return written
