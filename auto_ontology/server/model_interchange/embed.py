# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Accumulate and flush VDB embed rows during Auto Ontology model import."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from collections.abc import Callable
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
from auto_ontology.vdb.records import to_vdb_records, write_embedded_rows

logger = logging.getLogger(__name__)


@dataclass
class ImportEmbedBuffer:
    """Pre-embed rows accumulated during import; flushed once per VDB collection.

    The repair marker, not the bucket an id landed in, chooses how its
    vectors publish. Unmarked replaced ids go through ``semantic_rows``
    (delete by id, then write). Marked ids publish write-before-prune
    and clear their marker only on a complete write, in two groups that
    do not share fate: ``own_repair_*`` for marked ids this import
    itself changed, counted with its semantic rows, and ``repair_*``
    for the backlog from an earlier handoff, counted as backfill, so a
    backlog batch the embedding endpoint refuses cannot cost this
    import its own rows.

    The import transaction queues ids, not snapshots of committed
    state: the flush builds each group's rows inside that group's own
    failure isolation, after commit, so one group's snapshot read
    cannot strand another group that is ready to publish.
    """

    data_rows: list[dict[str, Any]] = field(default_factory=list)
    semantic_rows: list[dict[str, Any]] = field(default_factory=list)
    # Live ids whose semantic rows the import changed and that carry no
    # repair marker: their stored vectors are deleted before the fresh
    # rows are written, since the store appends.
    replaced_semantic_ids: set[str] = field(default_factory=set)
    # Provenance, recorded where the marker is written: marked ids whose
    # handoff this import itself caused, as opposed to backlog it merely
    # retries. Provenance only; the marker chooses the protocol.
    repair_caused_ids: set[str] = field(default_factory=set)
    own_repair_rows: list[dict[str, Any]] = field(default_factory=list)
    own_repair_semantic_ids: set[str] = field(default_factory=set)
    repair_rows: list[dict[str, Any]] = field(default_factory=list)
    repair_semantic_ids: set[str] = field(default_factory=set)
    # The matched entities the import left alone, and the matched tables. The
    # flush embeds only their (id, database) placements that have no vector,
    # so a retry repairs an import whose embed failed after it committed (#970).
    backfill_semantic_ids: list[str] = field(default_factory=list)
    matched_table_ids: list[str] = field(default_factory=list)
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


def _clear_embedding_repair_pending(attribute_ids: set[str]) -> None:
    """Clear successor repair markers whose handoff is fully settled.

    Written vectors alone do not settle it: while the anchor still names
    a column that no longer owns the attribute, the transfer is still
    owed, and the marker is what makes a later replacing import retry
    it. Clearing here would strand the stale anchor for good.
    """
    if not attribute_ids:
        return
    # Local imports: dal.model_interchange imports this module for the buffer.
    from sqlalchemy import update

    from auto_ontology.dal import schema as s
    from auto_ontology.dal import session
    from auto_ontology.dal.attribute_placement import _anchor_settled
    from auto_ontology.dal.session import store

    anchor_settled = _anchor_settled()
    ids = sorted(attribute_ids)
    batch_size = max(1, session.IN_QUERY_BATCH)
    for start in range(0, len(ids), batch_size):
        store().query_write(
            update(s.column_attribute)
            .where(
                s.column_attribute.c.id.in_(ids[start : start + batch_size]),
                anchor_settled,
            )
            .values(embedding_repair_pending=False)
        )


def _outstanding_repairs(attribute_ids: set[str]) -> set[str]:
    """The ids whose repair marker is still set in the store.

    Whether repair is still owed is the marker, not what the embedder
    returned: a fully embedded repair whose anchor is still stale keeps
    its marker, and only reading it back reports that honestly.
    """
    if not attribute_ids:
        return set()
    from sqlalchemy import select

    from auto_ontology.dal import schema as s
    from auto_ontology.dal import session
    from auto_ontology.dal.session import store

    ids = sorted(attribute_ids)
    batch_size = max(1, session.IN_QUERY_BATCH)
    outstanding: set[str] = set()
    for start in range(0, len(ids), batch_size):
        outstanding.update(
            row["id"]
            for row in store().query_read(
                select(s.column_attribute.c.id).where(
                    s.column_attribute.c.id.in_(ids[start : start + batch_size]),
                    s.column_attribute.c.embedding_repair_pending.is_(True),
                )
            )
        )
    return outstanding


def _replace_placements(
    vdb: Any, embedded_rows: list[dict[str, Any]], attribute_ids: set[str]
) -> set[tuple[str, str]]:
    """Write replacement placements, then prune the ones they supersede.

    Write first: deleting by id before writing left an interrupted repair
    with no placements at all. Written by placement, the new rows upsert
    beside the old, the dedupe keeps one row per written placement, and
    placements the id has left are removed last. An interruption leaves
    old and new side by side with the marker still set, and the next
    replacing import repeats this safely.
    """
    records = to_vdb_records(embedded_rows)
    if not records:
        return set()
    written = {_placement(record) for batch in records for record in batch}
    vdb.run(records, by_placement=True)
    vdb.delete_placements(sorted(written), keep_placement_rows=True)
    stale = vdb.stored_placements(sorted(attribute_ids)) - written
    if stale:
        vdb.delete_placements(sorted(stale))
    return written


def embeddings_configured() -> bool:
    """Whether an embed key is set, without which the flush writes nothing."""
    return bool(resolve("EMBED", "API_KEY"))


def _publish_pending(
    rows: list[dict[str, Any]], attribute_ids: set[str], what: str
) -> int:
    """Publish one group of marked ids write-before-prune; placements written.

    The one publication protocol for a marked id, whether this import
    changed it or an earlier handoff left it: an id is replaced only
    when every queued placement embedded, so a partly embedded
    successor keeps its old vectors, and the marker clears (anchor
    permitting) only for ids written complete. Deleting by id before
    writing here would lose every placement to an interruption between
    the delete and the write.
    """
    if not rows or not attribute_ids:
        return 0
    params = get_embed_params()
    # Stamped like a backfill row: an unstamped repair counts as
    # current and would hide a later model switch.
    stamp_embed_model(rows, params)
    embedded = embed_rows(rows, params, what=what)
    records = to_vdb_records(embedded)
    written_placements = {_placement(record) for batch in records for record in batch}
    queued_placements: dict[str, set[tuple[str, str]]] = {}
    for row in rows:
        node_id = _placement(row)[0]
        if node_id in attribute_ids:
            queued_placements.setdefault(node_id, set()).add(_placement(row))
    complete = {
        node_id
        for node_id, placements in queued_placements.items()
        if placements and placements <= written_placements
    }
    if not complete:
        return 0
    rows_to_write = [row for row in embedded if _placement(row)[0] in complete]
    written = _replace_placements(get_semantic_vdb(), rows_to_write, complete)
    _clear_embedding_repair_pending(complete)
    return len(written)


def _publish_unmarked(buffer: ImportEmbedBuffer) -> int:
    """Publish the import's unmarked semantic rows; rows written.

    Embed first: if the endpoint fails, the replaced rows keep their old
    vectors, still searchable, instead of none. Deletes run after the
    import committed, so a rolled-back import never loses a vector. A
    row whose embedding came back empty is dropped without failing the
    flush; the delete and the write still run for every replaced id, as
    before, and a missing placement of an id the document declares is
    backfilled by the next replacing import. No repair marker clears
    here -- clearing happens only in _publish_pending, so a marked id
    that somehow lands in this bucket stays marked for a later import
    rather than losing a placement silently.
    """
    if not buffer.semantic_rows:
        return 0
    semantic_vdb = get_semantic_vdb()
    embedded = embed_rows(buffer.semantic_rows, get_embed_params(), what="imported")
    for live_id in sorted(buffer.replaced_semantic_ids):
        semantic_vdb.delete_by_id(live_id)
    write_embedded_rows(semantic_vdb, embedded)
    return len(embedded)


def _attempt[T](
    name: str,
    publish: Callable[[], T],
    failures: list[tuple[str, Exception]],
) -> T | None:
    """Attempt one independent publication group; ``None`` on failure.

    The catalog has already committed when the flush runs, and the
    groups' id sets are disjoint, so one group the endpoint refuses
    must not exit before the others publish or before repair debt is
    read back from the marker.
    """
    try:
        return publish()
    except Exception as exc:  # noqa: BLE001 -- isolated per group, see above
        failures.append((name, exc))
        logger.warning(
            "Publishing %s failed; a later import retries it",
            name,
            exc_info=True,
        )
        return None


def _committed_rows(ids: list[str]) -> tuple[list[dict[str, Any]], set[str]]:
    """Semantic rows for *ids* from committed state, and the ids built."""
    from auto_ontology.dal.model_interchange import build_committed_semantic_rows

    return build_committed_semantic_rows(ids)


def flush_import_embeddings(buffer: ImportEmbedBuffer) -> dict[str, Any]:
    """Embed and ingest accumulated rows into both VDB collections (no reset).

    ``data_rows`` and ``semantic_rows`` count the import's own rows written to
    each collection, marked ids it changed included. ``backfilled`` counts
    the vectors written, on top of those, repairing an earlier import's
    work -- backlog handoffs and matched rows that had no vector -- and
    ``backfill_failed`` says whether any repair is still owed, a marked
    id this import changed included. ``failed`` names every publication
    group that failed.

    Each group's committed-state snapshot is prepared inside its own
    isolation before any group publishes, so a snapshot read failure
    is reported like that group's publish failure and cannot strand
    the others. Every independent group is then attempted, in order: data rows,
    unmarked semantic rows, own repairs, backlog repairs, backfills,
    and the marker read-back always runs: a failure in the import's
    ordinary rows cannot strand a handoff the other groups could have
    published. A repair or backfill failure is reported in the result;
    an ordinary failure re-raises, but only after every other group
    has run, so the import is not reported search-ready on stale
    vectors and no repair is silently skipped.

    Document scope limits what an import writes or deletes, not what
    it embeds: repair debt is catalog-wide, bound by the marker, and
    rows go only to the deployment's configured embedding endpoint,
    which the semantic embedding already sends the same text.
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
            "failed": [],
        }

    result: dict[str, Any] = {
        "skipped": False,
        "data_rows": 0,
        "semantic_rows": 0,
        "backfilled": 0,
        "backfill_failed": buffer.backfill_failed,
        "failed": [],
    }
    ordinary_failures: list[tuple[str, Exception]] = []
    repair_failures: list[tuple[str, Exception]] = []

    # Prepare every snapshot before publishing anything, each in its
    # own isolation: the catalog has committed, so a read preparing
    # one group must not exit before the ready groups publish or the
    # marker is read back. Rows a caller already built are kept.
    semantic_prepare_failed = False
    # Rows already in semantic_rows are the import's created rows,
    # disjoint from replaced ids, or a complete snapshot a caller
    # built; only replaced ids with no row need building here.
    queued_semantic = {row["metadata"].get("id") for row in buffer.semantic_rows}
    unbuilt_replaced = sorted(buffer.replaced_semantic_ids - queued_semantic)
    if unbuilt_replaced:
        prepared = _attempt(
            "semantic rows",
            lambda: _committed_rows(unbuilt_replaced),
            ordinary_failures,
        )
        if prepared is None:
            semantic_prepare_failed = True
        else:
            rows, built = prepared
            buffer.semantic_rows.extend(rows)
            # An id nothing could be built for keeps its vectors: it
            # drops out of the delete set, as before.
            buffer.replaced_semantic_ids.intersection_update(queued_semantic | built)
    repair_prepare_failed: set[str] = set()
    for name, rows, ids in (
        (
            "own pending repairs",
            buffer.own_repair_rows,
            buffer.own_repair_semantic_ids,
        ),
        (
            "backlog pending repairs",
            buffer.repair_rows,
            buffer.repair_semantic_ids,
        ),
    ):
        if not ids or rows:
            continue
        prepared = _attempt(
            name,
            lambda ids=ids: _committed_rows(sorted(ids)),
            repair_failures,
        )
        if prepared is None:
            repair_prepare_failed.add(name)
            result["backfill_failed"] = True
        else:
            # Ids stay queued even when nothing built for them, so
            # the marker read-back below still reports them owed.
            rows.extend(prepared[0])

    published = _attempt(
        "data rows",
        lambda: (
            _embed_and_ingest_rows(buffer.data_rows, get_data_vdb())
            if buffer.data_rows
            else 0
        ),
        ordinary_failures,
    )
    result["data_rows"] = published or 0
    if not semantic_prepare_failed:
        published = _attempt(
            "semantic rows",
            lambda: _publish_unmarked(buffer),
            ordinary_failures,
        )
        result["semantic_rows"] = published or 0

    # Marked ids publish after the unmarked rows, own group first: the
    # id sets are disjoint, so no step can remove another's fresh
    # vectors, and a refused group cannot sink the other. Own repairs
    # are this import's changes, counted with its semantic rows; the
    # backlog counts as backfill.
    for name, rows, ids, count_key in (
        (
            "own pending repairs",
            buffer.own_repair_rows,
            buffer.own_repair_semantic_ids,
            "semantic_rows",
        ),
        (
            "backlog pending repairs",
            buffer.repair_rows,
            buffer.repair_semantic_ids,
            "backfilled",
        ),
    ):
        if not ids or name in repair_prepare_failed:
            continue
        published = _attempt(
            name,
            lambda rows=rows, ids=ids: _publish_pending(rows, ids, "pending repair"),
            repair_failures,
        )
        if published is None:
            result["backfill_failed"] = True
        else:
            result[count_key] += published

    # After this import's own rows, and on their own: a repair of rows an
    # earlier import left without vectors must not cost this one its writes.
    for name, ids, vdb_factory, placements_of, rows_for in (
        (
            "semantic backfill",
            buffer.backfill_semantic_ids,
            get_semantic_vdb,
            _semantic_placements,
            _semantic_rows,
        ),
        (
            "catalog backfill",
            buffer.matched_table_ids,
            get_data_vdb,
            _catalog_placements,
            _catalog_rows,
        ),
    ):
        if not ids:
            continue
        published = _attempt(
            name,
            lambda ids=ids, vdb_factory=vdb_factory, placements_of=placements_of, rows_for=rows_for: (
                _backfill(
                    vdb_factory(), list(dict.fromkeys(ids)), placements_of, rows_for
                )
            ),
            repair_failures,
        )
        if published is None:
            result["backfill_failed"] = True
        else:
            result["backfilled"] += published

    # Repair still owed is read from the marker after the flush, never
    # inferred from what embedded: a fully embedded repair whose anchor
    # is still stale and a partly embedded one both keep their marker,
    # in either marked group, and both must report.
    queued_repairs = buffer.own_repair_semantic_ids | buffer.repair_semantic_ids
    owed: set[str] = set()
    if queued_repairs:
        try:
            owed = _outstanding_repairs(queued_repairs)
        except Exception:  # noqa: BLE001 -- report owed rather than guess
            owed = queued_repairs
            logger.warning(
                "Could not read pending embedding repair markers",
                exc_info=True,
            )
        if owed:
            result["backfill_failed"] = True
            logger.warning(
                "Pending embedding repairs still owed for %d attribute(s); "
                "a later import retries them",
                len(owed),
            )

    failures = ordinary_failures + repair_failures
    result["failed"] = [name for name, _ in failures]
    if failures:
        logger.warning(
            "Import embedding flush finished with failures: %s; "
            "pending repairs still owed for %d attribute(s)",
            result,
            len(owed),
        )
    if ordinary_failures:
        first = ordinary_failures[0][1]
        others = [name for name, _ in failures[1:]]
        if others:
            first.add_note(f"also failed: {', '.join(others)}")
        first.add_note(f"embedding flush result before re-raising: {result}")
        raise first
    return result


def _backfill(
    vdb: Any,
    ids: list[str],
    placements_of: Callable[[list[str]], dict[tuple[str, str], str]],
    rows_for: Callable[[list[str]], list[dict[str, Any]]],
) -> int:
    """Embed and write the placements of *ids* that have no vector; the count.

    Cheapest first: the placements the rows would have, then which of them the
    store holds, and only then the rows, for the missing ones alone. A re-import
    with every vector in place stops after the second step.

    Each row is written under an id derived from its placement, then any other
    row of that placement is deleted. A failed write leaves the store as it
    was, and an overlapping writer's copy is removed rather than kept beside
    this one.
    """
    expected = placements_of(ids)
    stored = vdb.stored_placements(sorted({node_id for node_id, _ in expected}))
    missing = set(expected) - stored
    if not missing:
        return 0
    built: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows_for(sorted({expected[placement] for placement in missing})):
        placement = _placement(row)
        if placement in missing:
            built.setdefault(placement, row)
    if not built:
        return 0
    rows = list(built.values())
    params = get_embed_params()
    # A row without the stamp counts as current, so an unstamped repair would
    # hide a later model switch from catalog sync.
    stamp_embed_model(rows, params)
    records = to_vdb_records(embed_rows(rows, params, what="backfilled"))
    if not records:
        return 0
    written = vdb.run(records, by_placement=True)
    # Only the placements written: a row the endpoint refused has no copy of
    # ours to keep, so clearing its placement could delete another writer's.
    vdb.delete_placements(
        sorted({_placement(record) for record in records[0]}),
        keep_placement_rows=True,
    )
    return written


def _semantic_placements(ids: list[str]) -> dict[tuple[str, str], str]:
    from auto_ontology.dal.model_interchange import fetch_semantic_placements

    return {placement: placement[0] for placement in fetch_semantic_placements(ids)}


def _semantic_rows(ids: list[str]) -> list[dict[str, Any]]:
    from auto_ontology.dal.model_interchange import build_semantic_rows

    return build_semantic_rows(ids)


def _catalog_placements(table_ids: list[str]) -> dict[tuple[str, str], str]:
    from auto_ontology.dal.model_interchange import fetch_catalog_placements

    return fetch_catalog_placements(table_ids)


def _catalog_rows(table_ids: list[str]) -> list[dict[str, Any]]:
    from auto_ontology.dal.model_interchange import build_catalog_rows

    return build_catalog_rows(table_ids)


def _placement(row: dict[str, Any]) -> tuple[str, str]:
    metadata = row.get("metadata") or {}
    return str(metadata.get("id") or ""), metadata.get("database_name") or ""
