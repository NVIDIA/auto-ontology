# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Data Access Layer — CustomAnalysis write orchestration.

All direct store access lives in auto_ontology/dal/custom_analyses.py.
This module only keeps orchestration: SQL validation, node
persistence, and VDB embedding — the three concerns that can't be
cleanly separated into a pure-graph layer.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from auto_ontology.catalog.store.queries import SqlBindingConflict, add_artifact_query
from auto_ontology.catalog.model import CatalogNode
from auto_ontology.catalog.constants import (
    Labels,
    Props,
)
from auto_ontology.dal import schema as tables
from auto_ontology.dal.session import write_transaction
from auto_ontology.dal.analysis_audit import (
    fetch_audit,
    record_created,
    record_edited,
)
from auto_ontology.dal.custom_analyses import (
    CustomAnalysisNameConflict,
    CustomAnalysisSqlConflict,
    CustomAnalysisSqlError,
    count_custom_analyses,
    delete_custom_analysis_node,
    detach_existing_sql_edges,
    embed_custom_analyses,
    fetch_database_name_for_analysis,
    find_analysis_by_name,
    find_analysis_by_sql,
    get_custom_analysis_by_id,
    list_custom_analyses,
)
from auto_ontology.server.sql_utils import get_dialects, get_schemas, validate_sql

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

__all__ = [
    "CustomAnalysisNameConflict",
    "CustomAnalysisSqlConflict",
    "CustomAnalysisSqlError",
    "count_custom_analyses",
    "list_custom_analyses",
    "validate_custom_analysis_sql",
    "create_custom_analysis",
    "update_custom_analysis",
    "delete_custom_analysis",
]


# ---------------------------------------------------------------------------
# Validation API
# ---------------------------------------------------------------------------


def validate_custom_analysis_sql(sql: str) -> dict[str, Any]:
    """Validate a SQL expression against the full catalog.

    Does not persist anything — used by the "Validate SQL" step before a
    CustomAnalysis is created or updated.

    Raises :class:`CustomAnalysisSqlError` when the SQL can't be resolved.
    """
    validate_sql(sql, get_dialects(), get_schemas())
    return {"valid": True, "sql": sql}


# ---------------------------------------------------------------------------
# Write helpers (private)
# ---------------------------------------------------------------------------


def _embed_analysis(analysis_id: str) -> None:
    """Embed an analysis scoped to the database whose tables it references.

    Semantic search filters hits on ``database_name`` (see
    :func:`auto_ontology.retrieval.data_access.semantic_search.search_semantic_index`).
    """
    from auto_ontology.utils import get_embed_params
    from auto_ontology.vdb import get_semantic_vdb

    vdb = get_semantic_vdb()
    database_name = fetch_database_name_for_analysis(analysis_id)
    if database_name is None:
        logger.warning(
            "CustomAnalysis %s references no catalogued database; embedding it "
            "unscoped, so retrieval's database filter will skip it",
            analysis_id,
        )

    embed_custom_analyses(
        embed_params=get_embed_params(),
        vdb=vdb,
        analysis_id=analysis_id,
        database_name=database_name,
    )


def _persist_analysis_with_sql(
    analysis_node: CatalogNode,
    sql: str,
    query_obj: Any,
) -> dict[str, Any]:
    """Link a pre-parsed ``query_obj`` to ``analysis_node`` via HAS_SQL."""
    query_obj.sql_node.match_props = {"sql_full_query": sql}

    edge_props = {Props.ANALYSIS_ID: analysis_node.get_id()}
    query_obj.edges.append((analysis_node, query_obj.sql_node, edge_props))

    try:
        add_artifact_query(query_obj)
    except SqlBindingConflict as exc:
        raise CustomAnalysisSqlError(str(exc)) from exc

    props = analysis_node.get_properties()
    return {
        "id": analysis_node.get_id(),
        "name": props["name"],
        "description": props["description"],
        "sql": sql,
    }


# ---------------------------------------------------------------------------
# Write API
# ---------------------------------------------------------------------------


def create_custom_analysis(
    name: str,
    description: str,
    sql: str,
    *,
    embed: bool = True,
    created_by: str | None = None,
) -> dict[str, Any]:
    """Create a fresh ``CustomAnalysis`` linked to its ``Sql`` node.

    Raises :class:`CustomAnalysisNameConflict` when ``name`` is already used.
    Raises :class:`CustomAnalysisSqlConflict` when ``sql`` is already attached.
    Raises :class:`CustomAnalysisSqlError` when the SQL can't be resolved.
    Returns ``{id, name, description, sql}`` and the audit columns.

    *created_by* is the acting user id from the gateway; the creator also owns
    the analysis. Bulk loaders leave it ``None``, which reads as unassigned.

    *embed* exists for bulk loaders, and defaults to the interactive
    behaviour. Embedding inline is right when a user creates one analysis --
    it has to be searchable when the request returns. It is wrong when a
    seeder creates nineteen: each embed is its own network round trip, so the
    load costs one latency per analysis (~2s each, ~40s for nineteen)
    regardless of how little work the database does.

    Passing ``embed=False`` makes the caller responsible for embedding, via
    :func:`auto_ontology.dal.custom_analyses.embed_custom_analyses` over the whole set.
    A caller that batches must pass it: embedding here *and* batching
    afterwards writes every analysis into the semantic index twice, and the
    index has no uniqueness constraint to catch it -- retrieval simply starts
    returning the same analysis in two of its top-k slots.
    """
    name_conflict = find_analysis_by_name(name, exclude_id=None)
    if name_conflict is not None:
        raise CustomAnalysisNameConflict(
            f"another CustomAnalysis already uses name {name!r} "
            f"(id={name_conflict['id']!r})",
        )

    sql_conflict = find_analysis_by_sql(sql, exclude_id=None)
    if sql_conflict is not None:
        raise CustomAnalysisSqlConflict(
            f"this SQL is already used by CustomAnalysis {sql_conflict['name']!r} "
            f"(id={sql_conflict['id']!r})",
        )

    query_obj = validate_sql(sql, get_dialects(), get_schemas())
    analysis_node = CatalogNode(
        name=name,
        label=Labels.CUSTOM_ANALYSIS,
        props={"name": name, "description": description},
        match_props={"name": name},
    )

    with write_transaction():
        row = _persist_analysis_with_sql(analysis_node, sql, query_obj)
        record_created(tables.custom_analysis, row["id"], created_by)
        row.update(fetch_audit(tables.custom_analysis, row["id"]))

    if embed:
        _embed_analysis(row["id"])

    return row


def update_custom_analysis(
    analysis_id: str,
    name: str,
    description: str,
    sql: str,
    *,
    modified_by: str | None = None,
) -> dict[str, Any] | None:
    """Replace name/description/sql of an existing ``CustomAnalysis`` by id.

    Returns the updated row or ``None`` when no analysis with ``analysis_id`` exists.
    Raises :class:`CustomAnalysisNameConflict`, :class:`CustomAnalysisSqlConflict`,
    or :class:`CustomAnalysisSqlError` on constraint violations.
    """
    if get_custom_analysis_by_id(analysis_id) is None:
        return None

    name_conflict = find_analysis_by_name(name, exclude_id=analysis_id)
    if name_conflict is not None:
        raise CustomAnalysisNameConflict(
            f"another CustomAnalysis already uses name {name!r} "
            f"(id={name_conflict['id']!r})",
        )

    sql_conflict = find_analysis_by_sql(sql, exclude_id=analysis_id)
    if sql_conflict is not None:
        raise CustomAnalysisSqlConflict(
            f"this SQL is already used by CustomAnalysis {sql_conflict['name']!r} "
            f"(id={sql_conflict['id']!r})",
        )

    # Validate BEFORE touching the graph so a parse failure can't orphan
    # the analysis from its Sql node.
    query_obj = validate_sql(sql, get_dialects(), get_schemas())

    analysis_node = CatalogNode(
        name=name,
        label=Labels.CUSTOM_ANALYSIS,
        props={"name": name, "description": description},
        match_props={"id": analysis_id},
        existing_id=analysis_id,
        override_existing_props={"name": name, "description": description},
    )

    with write_transaction():
        # Detached inside the transaction so a failed save restores the old link.
        # This also row-locks the analysis, so the re-check below is not overtaken
        # by a concurrent delete.
        detach_existing_sql_edges(analysis_id)
        # A target deleted since the first check is refused (404) instead of being
        # recreated by the catalog upsert.
        if get_custom_analysis_by_id(analysis_id) is None:
            return None
        row = _persist_analysis_with_sql(analysis_node, sql, query_obj)
        record_edited(tables.custom_analysis, analysis_id, modified_by)
        row.update(fetch_audit(tables.custom_analysis, analysis_id))

    from auto_ontology.vdb import get_semantic_vdb

    get_semantic_vdb().delete_by_id(analysis_id)
    _embed_analysis(analysis_id)

    return row


def delete_custom_analysis(analysis_id: str) -> dict[str, str] | None:
    """Remove a CustomAnalysis, any unshared SQL, and its VDB embedding.

    Returns ``{"id": analysis_id}`` on success, or ``None`` when not found.
    """
    if get_custom_analysis_by_id(analysis_id) is None:
        return None

    delete_custom_analysis_node(analysis_id)

    from auto_ontology.vdb import get_semantic_vdb

    get_semantic_vdb().delete_by_id(analysis_id)

    return {"id": analysis_id}
