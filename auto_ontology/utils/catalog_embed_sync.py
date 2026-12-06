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
stamp predates the marker and is taken to be current.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from auto_ontology.catalog.constants import Labels
from auto_ontology.dal.datasources import fetch_tables_and_columns_by_database
from auto_ontology.utils.embedding import EmbedParams, batch_embed_chunks
from auto_ontology.utils.embedding_rows import CatalogEmbeddingRowsOp
from auto_ontology.vdb import get_data_vdb
from auto_ontology.vdb.records import to_vdb_records

logger = logging.getLogger(__name__)

#: Metadata key recording which model produced a row's vector.
EMBED_MODEL_KEY = "embed_model"

_LABELS = [Labels.TABLE, Labels.COLUMN]


@dataclass(frozen=True)
class EmbedDiff:
    to_embed: list[dict[str, Any]]
    #: Ids whose existing rows must go: changed ones, ahead of the replacement.
    replaced: set[str]
    #: Ids of rows whose node is no longer in the catalog.
    removed: set[str]
    unchanged: int


def _row_id(row: dict[str, Any]) -> str | None:
    node_id = (row.get("metadata") or {}).get("id")
    return str(node_id) if node_id else None


def diff_rows(
    wanted: list[dict[str, Any]],
    stored: dict[str, list[tuple[str, str | None]]],
    embed_model: str,
) -> EmbedDiff:
    """Split *wanted* rows against *stored* ones into embed / replace / remove."""
    to_embed: list[dict[str, Any]] = []
    replaced: set[str] = set()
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
        current = all(model in (None, embed_model) for _, model in existing)
        if clean and current:
            unchanged += 1
            continue
        replaced.add(node_id)
        to_embed.append(row)

    return EmbedDiff(
        to_embed=to_embed,
        replaced=replaced,
        removed=set(stored) - seen,
        unchanged=unchanged,
    )


def sync_catalog_embeddings(database_name: str, params: EmbedParams) -> int:
    """Embed what changed in *database_name*'s catalog; returns rows written."""
    tables_df, columns_df = fetch_tables_and_columns_by_database(database_name)
    if tables_df.empty:
        # An empty catalog is a failed or empty extract far more often than a
        # database with no tables, and acting on it would delete every row.
        logger.warning(
            "No tables stored for database %s; leaving its embeddings untouched",
            database_name,
        )
        return 0

    wanted = (
        CatalogEmbeddingRowsOp(database_name=database_name)
        .process((tables_df, columns_df))
        .to_dict(orient="records")
    )
    for row in wanted:
        row["metadata"][EMBED_MODEL_KEY] = params.model_name

    vdb = get_data_vdb(database_name=database_name)
    diff = diff_rows(
        wanted,
        vdb.fetch_rows_for_diff(database_name, _LABELS),
        params.model_name,
    )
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
        # Embedded before anything is deleted, so a failed embed leaves the old
        # rows in place; only ids actually being replaced are dropped.
        vdb.delete_by_ids(
            [
                str(r["metadata"]["id"])
                for r in records[0]
                if str(r["metadata"]["id"]) in diff.replaced
            ]
        )
        written += vdb.run(records)

    vdb.delete_by_ids(sorted(diff.removed))
    return written
