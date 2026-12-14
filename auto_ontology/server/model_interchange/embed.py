# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Accumulate and flush VDB embed rows during Auto Ontology model import."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from auto_ontology.catalog.constants import Labels
from auto_ontology.utils.embedding_rows import (
    build_column_text,
    build_embed_row,
    build_table_text,
)

from auto_ontology.semantic.constants import LABEL_SQL_ATTRIBUTE
from auto_ontology.semantic.embed import _build_rows
from auto_ontology.utils import get_embed_params
from auto_ontology.utils.embedding import embed_rows, stamp_embed_model
from auto_ontology.utils.model_config import resolve
from auto_ontology.vdb import get_data_vdb, get_semantic_vdb
from auto_ontology.vdb.records import write_embedded_rows

logger = logging.getLogger(__name__)


@dataclass
class ImportEmbedBuffer:
    """Pre-embed rows accumulated during import; flushed once per VDB collection."""

    data_rows: list[dict[str, Any]] = field(default_factory=list)
    semantic_rows: list[dict[str, Any]] = field(default_factory=list)
    # Live ids whose semantic rows the import changed: their stored vectors
    # are deleted before the fresh rows are written, since the store appends.
    replaced_semantic_ids: set[str] = field(default_factory=set)
    # Rows for the matched entities the import left alone, built from what it
    # committed. The flush writes only those whose (id, database) has no vector,
    # so a retry repairs an import whose embed failed after it committed (#970).
    backfill_rows: list[dict[str, Any]] = field(default_factory=list)
    # The same for the data collection: the matched tables, and the rows built
    # for them (with all their columns) from the stored catalog.
    matched_table_ids: list[str] = field(default_factory=list)
    data_backfill_rows: list[dict[str, Any]] = field(default_factory=list)
    backfill_failed: bool = False


@dataclass(frozen=True)
class ColumnCatalogMeta:
    """Catalog context for a YAML column id used when building embed docs."""

    name: str
    description: str
    data_type: str
    sample_values: list[Any]
    is_unique: bool
    table_yaml_id: str
    table_name: str
    schema_name: str
    database_name: str


def build_column_data_row(
    *,
    live_id: str,
    column_name: str,
    column_description: str,
    data_type: str,
    sample_values: list[Any],
    table_name: str,
    schema_name: str,
    database_name: str,
) -> dict[str, Any]:
    """Build a data-layer embed row for a Column node."""
    text = build_column_text(
        column_name=column_name,
        column_description=column_description,
        data_type=data_type,
        sample_values=sample_values[:5],
        table_name=table_name,
        schema_name=schema_name,
        database_name=database_name,
    )
    return build_embed_row(
        text=text,
        node_id=live_id,
        label=Labels.COLUMN,
        name=column_name,
        schema_name=schema_name,
        database_name=database_name,
    )


def build_table_data_row(
    *,
    live_id: str,
    table_name: str,
    table_description: str,
    schema_name: str,
    database_name: str,
    columns: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build a data-layer embed row for a Table node."""
    text = build_table_text(
        table_name=table_name,
        table_description=table_description,
        columns=columns,
        schema_name=schema_name,
        database_name=database_name,
    )
    return build_embed_row(
        text=text,
        node_id=live_id,
        label=Labels.TABLE,
        name=table_name,
        schema_name=schema_name,
        database_name=database_name,
    )


def build_term_semantic_rows(
    *,
    database_name: str,
    live_id: str,
    name: str,
    description: str,
    schema_names: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Build semantic-layer embed rows for a Term."""
    return _build_rows(
        database_name,
        {
            "name": name,
            "description": description,
            "id": live_id,
            "schema_names": schema_names or [],
        },
        [],
    )


def build_column_attribute_semantic_rows(
    *,
    database_name: str,
    live_id: str,
    name: str,
    description: str,
    column_description: str,
    term_name: str,
    source_column: str,
    table_id: str,
    table_name: str,
    is_unique: bool,
    sample_values: list[Any] | None,
    schema_name: str | None = None,
) -> list[dict[str, Any]]:
    """Build semantic-layer embed rows for a ColumnAttribute."""
    return _build_rows(
        database_name,
        {},
        [
            {
                "name": name,
                "description": description,
                "column_description": column_description,
                "term_name": term_name,
                "source_column": source_column,
                "table_id": table_id,
                "table_name": table_name,
                "is_unique": is_unique,
                "sample_values": sample_values,
                "id": live_id,
                "schema_name": schema_name,
            },
        ],
    )


def build_sql_attribute_semantic_row(
    *,
    live_id: str,
    name: str,
    description: str,
    term_name: str,
    sql: str,
    database_name: str | None,
) -> dict[str, Any]:
    """Build a semantic-layer embed row for a SqlAttribute."""
    text = f"sql_attribute: {name}"
    if description.strip():
        text += f", description: {description}"
    if term_name:
        text += f", term: {term_name}"
    text += f", sql: {sql}"
    return _doc_to_embed_row(
        {
            "text": text,
            "name": name,
            "label": LABEL_SQL_ATTRIBUTE,
            "id": live_id,
        },
        database_name,
    )


def build_sql_attribute_rows_from_docs(
    docs: list[dict[str, Any]], database_name: str | None
) -> list[dict[str, Any]]:
    """Embed rows for SqlAttribute docs as ``fetch_sql_attribute_docs`` returns them."""
    return [_doc_to_embed_row(doc, database_name) for doc in docs]


def build_custom_analysis_semantic_row(
    *,
    live_id: str,
    name: str,
    description: str,
    sql: str,
    database_name: str | None,
) -> dict[str, Any]:
    """Build a semantic-layer embed row for a CustomAnalysis."""
    text = f"custom_analysis: {name}"
    if description.strip():
        text += f", description: {description}"
    if sql.strip():
        text += f", sql: {sql}"
    return _doc_to_embed_row(
        {
            "text": text,
            "name": name,
            "label": Labels.CUSTOM_ANALYSIS,
            "id": live_id,
        },
        database_name,
    )


def _doc_to_embed_row(
    item: dict[str, Any],
    database_name: str | None,
) -> dict[str, Any]:
    node_id = item.get("id")
    path = (
        f"auto_ontology:{node_id}" if node_id is not None else "auto_ontology:unknown"
    )
    tabular_fields = {
        "id": node_id,
        "label": item.get("label", ""),
        "name": item.get("name", ""),
        "source_path": path,
        "database_name": database_name,
    }
    return {
        "text": (item.get("text") or "").strip(),
        "path": path,
        "page_number": -1,
        "metadata": {**tabular_fields, "content_metadata": dict(tabular_fields)},
    }


def _embed_and_ingest_rows(rows: list[dict[str, Any]], vdb: Any) -> int:
    if not rows:
        return 0
    params = get_embed_params()
    stamp_embed_model(rows, params)
    embedded = embed_rows(rows, params, what="imported")
    write_embedded_rows(vdb, embedded)
    return len(embedded)


def embeddings_configured() -> bool:
    """Whether an embed key is set, without which the flush writes nothing."""
    return bool(resolve("EMBED", "API_KEY"))


def flush_import_embeddings(buffer: ImportEmbedBuffer) -> dict[str, Any]:
    """Embed and ingest accumulated rows into both VDB collections (no reset).

    ``data_rows`` and ``semantic_rows`` count every vector written to each
    collection: the import's own rows and the backfilled ones. ``backfilled``
    is the part of them that repaired matched rows with no vector, and
    ``backfill_failed`` says whether building or writing that repair failed.
    """
    if not embeddings_configured():
        logger.warning(
            "EMBED API key not set — skipping VDB flush after model import",
        )
        return {
            "skipped": True,
            "reason": "embed_api_key_missing",
            "data_rows": 0,
            "semantic_rows": 0,
            "backfilled": 0,
            "backfill_failed": False,
        }

    result: dict[str, Any] = {"skipped": False}
    if buffer.data_rows:
        result["data_rows"] = _embed_and_ingest_rows(
            buffer.data_rows,
            get_data_vdb(),
        )
    else:
        result["data_rows"] = 0

    result["semantic_rows"] = 0
    result["backfilled"] = 0
    result["backfill_failed"] = buffer.backfill_failed
    if buffer.semantic_rows:
        semantic_vdb = get_semantic_vdb()
        # Embed first: if the endpoint fails, the replaced rows keep their old
        # vectors, still searchable, instead of none. Deletes run after the
        # import committed, so a rolled-back import never loses a vector.
        embedded = embed_rows(buffer.semantic_rows, get_embed_params(), what="imported")
        for live_id in sorted(buffer.replaced_semantic_ids):
            semantic_vdb.delete_by_id(live_id)
        write_embedded_rows(semantic_vdb, embedded)
        result["semantic_rows"] = len(embedded)

    # After this import's own rows, and on their own: a repair of rows an
    # earlier import left without vectors must not cost this one its writes.
    for count_key, rows, vdb_factory in (
        ("semantic_rows", buffer.backfill_rows, get_semantic_vdb),
        ("data_rows", buffer.data_backfill_rows, get_data_vdb),
    ):
        if not rows:
            continue
        try:
            written = _backfill(vdb_factory(), rows)
        except Exception:  # noqa: BLE001 -- the import itself already succeeded
            result["backfill_failed"] = True
            logger.warning(
                "Embedding matched rows with no vector failed; a later import "
                "retries them",
                exc_info=True,
            )
            continue
        result[count_key] += written
        result["backfilled"] += written

    return result


def _backfill(vdb: Any, rows: list[dict[str, Any]]) -> int:
    """Embed and write the *rows* whose placement has no vector; the count written.

    A vector lost between the delete and the write below is a placement with
    no vector again, which the next replacing import repairs.
    """
    backfill = _missing_rows(vdb, rows)
    if not backfill:
        return 0
    params = get_embed_params()
    # A row without the stamp counts as current, so an unstamped repair would
    # hide a later model switch from catalog sync.
    stamp_embed_model(backfill, params)
    embedded = embed_rows(backfill, params, what="backfilled")
    # The check above holds no lock, and the store appends: an overlapping
    # import or edit may have written the same placement since. Clearing it
    # first keeps that from leaving two vectors; normally it deletes nothing.
    vdb.delete_placements(sorted({_placement(row) for row in backfill}))
    write_embedded_rows(vdb, embedded)
    return len(embedded)


def _placement(row: dict[str, Any]) -> tuple[str, str]:
    metadata = row.get("metadata") or {}
    return str(metadata.get("id") or ""), metadata.get("database_name") or ""


def _missing_rows(vdb: Any, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The *rows* whose ``(id, database_name)`` has no stored vector.

    Checked per database, so an entity with a vector in one database is still
    repaired in another. Rows that have one are left out: their vectors stay.
    """
    if not rows:
        return []
    stored = vdb.stored_placements(sorted({_placement(row)[0] for row in rows}))
    return [row for row in rows if _placement(row) not in stored]
