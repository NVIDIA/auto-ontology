# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``PqlAnalysis`` reads and writes — the predictive twin of CustomAnalysis.

A PqlAnalysis is a verified natural-language question paired with a KumoRFM PQL
query. Unlike a CustomAnalysis it does not parse into a statement/table
subgraph — PQL resolves its tables against the prediction graph at predict time
— so the PQL text is a plain column with no link table behind it.

These are kept out of SQL text-to-SQL retrieval entirely; they are embedded and
retrieved only as few-shot examples for PQL generation.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from sqlalchemy import delete, func, select, update
from sqlalchemy.dialects.postgresql import insert

from auto_ontology.dal import schema as s
from auto_ontology.dal.analysis_audit import (
    analysis_order,
    audit_columns,
    owner_matching,
)
from auto_ontology.dal.session import store
from auto_ontology.dal.sql_fragments import name_contains
from auto_ontology.semantic.constants import LABEL_PQL_ANALYSIS

if TYPE_CHECKING:
    from auto_ontology.utils.embedding import EmbedParams
    from auto_ontology.vdb.postgres import PostgresVDB

logger = logging.getLogger(__name__)

_LABEL = LABEL_PQL_ANALYSIS


class PqlAnalysisNameConflict(Exception):
    """Raised when a write would collide with another PqlAnalysis name."""


class PqlAnalysisPqlConflict(Exception):
    """Raised when the submitted PQL is already linked to a different analysis."""


# ---------------------------------------------------------------------------
# Reads
# ---------------------------------------------------------------------------


def _matching(
    search: str | None,
    owner_ids: list[str] | None = None,
    creator_ids: list[str] | None = None,
) -> list:
    """The WHERE for the name, owner and creator filters.

    One function so :func:`list_pql_analyses` and :func:`count_pql_analyses`
    cannot come to disagree about what matches — a page and a total taken from
    different filters would leave the list asking for rows that are not there.
    """
    conditions = []
    if search and search.strip():
        conditions.append(name_contains(s.pql_analysis.c.name, search))
    conditions.extend(owner_matching(s.pql_analysis, owner_ids))
    if creator_ids:
        conditions.append(s.pql_analysis.c.created_by.in_(creator_ids))
    return conditions


def list_pql_analyses(
    *,
    search: str | None = None,
    owner_ids: list[str] | None = None,
    creator_ids: list[str] | None = None,
    sort_by: str = "name",
    descending: bool = False,
    creator_order: list[str] | None = None,
    skip: int = 0,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """PqlAnalyses as ``{id, name, description, pql, ...audit columns}``, paged.

    *search*, when given, keeps the analyses whose name contains it,
    case-insensitively.

    *owner_ids* filters by owner; *creator_ids* filters by original author.

    Ordered by *sort_by* (see :func:`analysis_order`, which says what *creator_order* is for), name then id breaking
    ties — without which a page boundary could repeat one analysis and skip
    another. *skip* and *limit* select a window of that order, and *limit*
    omitted returns every matching analysis. Pair with
    :func:`count_pql_analyses` for the total.
    """
    statement = (
        select(
            s.pql_analysis.c.id,
            s.pql_analysis.c.name,
            s.pql_analysis.c.description,
            s.pql_analysis.c.pql,
            *audit_columns(s.pql_analysis),
        )
        .where(*_matching(search, owner_ids, creator_ids))
        .order_by(*analysis_order(s.pql_analysis, sort_by, descending, creator_order))
        .offset(skip or None)
    )
    if limit is not None:
        statement = statement.limit(limit)

    return [dict(r) for r in store().query_read(statement)]


def count_pql_analyses(
    *,
    search: str | None = None,
    owner_ids: list[str] | None = None,
    creator_ids: list[str] | None = None,
) -> int:
    """The unpaged size of :func:`list_pql_analyses`, from the same filter."""
    rows = store().query_read(
        select(func.count(s.pql_analysis.c.id).label("total")).where(
            *_matching(search, owner_ids, creator_ids)
        )
    )
    return int(rows[0]["total"]) if rows else 0


def _find_conflict(column, value: str, exclude_id: str | None):
    """Another analysis already using *value* in *column*, or ``None``.

    *exclude_id* is the analysis being edited — without it, saving one unchanged
    reports a conflict with itself.
    """
    statement = select(s.pql_analysis.c.id, s.pql_analysis.c.name).where(
        column == value
    )
    if exclude_id is not None:
        statement = statement.where(s.pql_analysis.c.id != exclude_id)
    rows = store().query_read(statement.order_by(s.pql_analysis.c.id).limit(1))
    return {"id": rows[0]["id"], "name": rows[0]["name"]} if rows else None


def find_pql_analysis_by_name(
    name: str,
    exclude_id: str | None,
) -> dict[str, str] | None:
    return _find_conflict(s.pql_analysis.c.name, name, exclude_id)


def find_pql_analysis_by_pql(
    pql: str,
    exclude_id: str | None,
) -> dict[str, str] | None:
    return _find_conflict(s.pql_analysis.c.pql, pql, exclude_id)


def get_pql_analysis_by_id(analysis_id: str) -> str | None:
    """The analysis id if it exists, else ``None`` — an existence check."""
    rows = store().query_read(
        select(s.pql_analysis.c.id).where(s.pql_analysis.c.id == analysis_id).limit(1)
    )
    return rows[0]["id"] if rows else None


def fetch_pql_analyses_by_ids(analysis_ids: list[str]) -> dict[str, dict[str, str]]:
    """``{id: {id, name, description, pql}}``.

    Values are stripped, and a missing one becomes ``""`` — these go straight
    into a prompt, where ``None`` would render as the word "None".

    Returns ``{}`` on failure rather than raising: this decorates retrieval
    results, and losing the examples beats losing the answer.
    """
    if not analysis_ids:
        return {}
    try:
        rows = store().query_read(
            select(
                s.pql_analysis.c.id,
                s.pql_analysis.c.name,
                s.pql_analysis.c.description,
                s.pql_analysis.c.pql,
            ).where(s.pql_analysis.c.id.in_(list(analysis_ids)))
        )
    except Exception:
        logger.warning("fetch_pql_analyses_by_ids: query failed", exc_info=True)
        return {}

    return {
        row["id"]: {
            "id": row["id"],
            "name": (row["name"] or "").strip(),
            "description": (row["description"] or "").strip(),
            "pql": (row["pql"] or "").strip(),
        }
        for row in rows
        if row["id"]
    }


# ---------------------------------------------------------------------------
# Writes
# ---------------------------------------------------------------------------


def upsert_pql_analysis_node(
    analysis_id: str,
    name: str,
    description: str,
    pql: str,
) -> None:
    """Create or overwrite an analysis by id.

    The caller supplies the id — this is an upsert *by id*, not a merge by name,
    so creation and fixture seeding can supply their own identity. Editing an
    existing analysis uses :func:`update_pql_analysis_node` instead.
    """
    statement = insert(s.pql_analysis).values(
        id=analysis_id, name=name, description=description, pql=pql
    )
    store().query_write(
        statement.on_conflict_do_update(
            index_elements=[s.pql_analysis.c.id],
            set_={
                "name": statement.excluded.name,
                "description": statement.excluded.description,
                "pql": statement.excluded.pql,
            },
        )
    )


def update_pql_analysis_node(
    analysis_id: str, name: str, description: str, pql: str
) -> bool:
    """Replace an existing analysis, returning false if its row is gone."""
    rows = store().query_write(
        update(s.pql_analysis)
        .where(s.pql_analysis.c.id == analysis_id)
        .values(name=name, description=description, pql=pql)
        .returning(s.pql_analysis.c.id)
    )
    return bool(rows)


def delete_pql_analysis_node(analysis_id: str) -> bool:
    """Delete the analysis, returning whether this statement removed it."""
    rows = store().query_write(
        delete(s.pql_analysis)
        .where(s.pql_analysis.c.id == analysis_id)
        .returning(s.pql_analysis.c.id)
    )
    return bool(rows)


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------


def _pql_analysis_docs(analysis_id: str | None) -> list[dict[str, Any]]:
    """Embedding-ready docs — **the question text only**.

    The PQL body is deliberately not embedded. Retrieval here is
    question-to-question similarity, so the PQL is payload, fetched by id once a
    match is found. Embedding it would push the vector toward query syntax and
    away from the question a user actually asks.
    """
    statement = select(
        s.pql_analysis.c.id, s.pql_analysis.c.name, s.pql_analysis.c.description
    )
    if analysis_id is not None:
        statement = statement.where(s.pql_analysis.c.id == analysis_id)

    docs: list[dict[str, Any]] = []
    for row in store().query_read(statement.order_by(s.pql_analysis.c.id)):
        description = row["description"]
        text = row["name"]
        if description is not None and str(description).strip():
            text += f": {description}"
        docs.append({"text": text, "name": row["name"], "id": row["id"]})
    return docs


def embed_pql_analyses(
    embed_params: "EmbedParams",
    vdb: "PostgresVDB",
    analysis_id: str | None = None,
    database_name: str | None = None,
) -> None:
    """Embed PqlAnalysis docs and append them to *vdb*."""
    from auto_ontology.utils.embedding import embed_rows_into_vdb

    docs = _pql_analysis_docs(analysis_id)
    if not docs:
        logger.info(
            "No PqlAnalysis rows found for analysis_id=%r; skipping VDB upsert.",
            analysis_id,
        )
        return

    rows = []
    for item in docs:
        node_id = item.get("id")
        # An opaque provenance key. Nothing matches on it -- deletes go
        # through `metadata["id"]` -- but changing it leaves rows already
        # written carrying the old value.
        path = (
            f"auto_ontology:{node_id}"
            if node_id is not None
            else "auto_ontology:unknown"
        )
        tabular_fields = {
            "id": node_id,
            "label": _LABEL,
            "name": item.get("name", ""),
            "source_path": path,
            "database_name": database_name,
        }
        rows.append(
            {
                "text": (item.get("text") or "").strip(),
                "path": path,
                "page_number": -1,
                "metadata": {
                    **tabular_fields,
                    "content_metadata": dict(tabular_fields),
                },
            }
        )
    embed_rows_into_vdb(rows, embed_params, vdb, what="PqlAnalysis")
