# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SqlAttribute write orchestration.

All direct store access lives in auto_ontology/dal/sql_attributes.py.
This module keeps orchestration: connector resolution, SQL validation,
node persistence via add_query, and VDB embedding lifecycle.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from auto_ontology.catalog.constants import Props
from auto_ontology.catalog.model import CatalogNode
from auto_ontology.catalog.store.queries import add_query
from auto_ontology.connectors import get_connectors
from auto_ontology.dal import sql_attributes as sql_attr_dal
from auto_ontology.dal.pii import realign_sql_attribute_pii
from auto_ontology.dal.session import store, write_transaction
from auto_ontology.dal.sql_attribute_baselines import validate_for_review
from auto_ontology.dal.sql_attribute_reviews import lock_review_target, record_review
from auto_ontology.dal.sql_attributes import (
    SqlAttributeExpressionConflict,
    SqlAttributeNameConflict,
    SqlAttributeSqlError,
    clear_sql_attribute_description_suggestion,
    delete_sql_attribute_node,
    detach_existing_sql_edges,
    fetch_sql_attribute_docs,
    find_attr_by_expression,
    find_attr_by_name,
    get_full_sql_attribute_by_id,
    get_sql_attribute_by_id,
    insert_new_sql_attribute,
    link_to_term,
    list_sql_attributes,
)
from auto_ontology.dal.tags import PII_TAG_NAME, get_tag_by_name
from auto_ontology.dal.terms import get_slim_term_by_id, lock_term_embedding_inputs
from auto_ontology.semantic.constants import LABEL_SQL_ATTRIBUTE, SQL_ATTR_SOURCE_SQL
from auto_ontology.server.sql_attributes.description_suggester import (
    suggest_sql_attribute_description,
)
from auto_ontology.server.sql_utils import get_dialects, get_schemas, validate_sql
from auto_ontology.utils import get_embed_params
from auto_ontology.utils.embedding import (
    build_document_embed_rows,
    embed_docs_into_vdb,
    embed_rows,
)
from auto_ontology.utils.embedding_rows import build_sql_attribute_doc
from auto_ontology.vdb import get_semantic_vdb
from auto_ontology.vdb.records import to_vdb_records

if TYPE_CHECKING:
    from auto_ontology.utils.embedding import EmbedParams
    from auto_ontology.vdb.postgres import PostgresVDB

logger = logging.getLogger(__name__)

__all__ = [
    "SqlAttributeNameConflict",
    "SqlAttributeExpressionConflict",
    "SqlAttributeSqlError",
    "list_sql_attributes",
    "get_full_sql_attribute_by_id",
    "get_sql_attribute_by_id",
    "validate_sql_attribute",
    "create_sql_attribute",
    "update_sql_attribute",
    "delete_sql_attribute",
    "suggest_sql_attribute_description",
]


# ---------------------------------------------------------------------------
# Write helpers (private)
# ---------------------------------------------------------------------------


def _resolve_connector(connector: str) -> str:
    """Look up a loaded connector by name and return its ``database_name``."""
    key = connector.casefold()
    for c in get_connectors():
        db = getattr(c, "database_name", None)
        if db is not None and db.casefold() == key:
            return c.database_name
    raise ValueError(f"Connector {connector!r} not found among loaded connectors")


def _resolve_database_name(connector: str | None) -> str | None:
    """Resolve which database to validate SQL against.

    The public create/update/validate API never asks the client for a
    connector (see ``auto_ontology/connectors/registry.py`` — connectors are a
    server-side concept). When *connector* is omitted we resolve it
    automatically: with exactly one configured connector there's no
    ambiguity, so validation is scoped to its dialect/catalog; with zero
    or multiple connectors we fall back to validating against the full
    catalog (all dialects, all schemas), same as CustomAnalysis.

    Internal callers that already know the target database (e.g. the
    semantic pipeline, which processes one database at a time) may still
    pass *connector* explicitly to keep that precision.
    """
    if connector is not None:
        return _resolve_connector(connector)
    connectors = get_connectors()
    if len(connectors) == 1:
        return connectors[0].database_name
    return None


def _persist_attr_with_sql(
    attr_node: CatalogNode,
    sql: str,
    query_obj: Any,
) -> dict[str, Any]:
    """Create the Sql node via add_query and link it to the SqlAttribute."""
    query_obj.sql_node.match_props = {"sql_full_query": sql}

    edge_props = {Props.ANALYSIS_ID: attr_node.get_id()}
    query_obj.edges.append((attr_node, query_obj.sql_node, edge_props))

    add_query(query_obj.get_edges())

    props = attr_node.get_properties()
    return {
        "id": attr_node.get_id(),
        "name": props["name"],
        "description": props.get("description", ""),
        "expression": props.get("expression", ""),
        "source": props.get("source", ""),
        "sql_id": query_obj.sql_node.get_id(),
        "sql": sql,
        "certified": props.get("certified", False),
        "owner_id": props.get("owner_id"),
    }


def _embed_sql_attribute(
    embed_params: "EmbedParams",
    vdb: "PostgresVDB",
    attr_id: str,
    database_name: str | None = None,
) -> None:
    """Fetch docs from the store, embed them, and upsert into *vdb*."""
    docs = fetch_sql_attribute_docs(attr_id)
    if not docs:
        logger.info(
            "No SqlAttribute rows found for attr_id=%r; skipping VDB upsert.",
            attr_id,
        )
        return
    embed_docs_into_vdb(docs, embed_params, vdb, database_name)


# ---------------------------------------------------------------------------
# Validation API
# ---------------------------------------------------------------------------


def validate_sql_attribute(
    *,
    expression: str,
    term_id: str | None = None,
    attribute_id: str | None = None,
    connector: str | None = None,
) -> dict[str, Any]:
    """Validate a SQL expression against the catalog.

    Does not persist anything — used by the "Validate SQL" step before a
    SqlAttribute is created or updated. The connector is resolved
    server-side (see :func:`_resolve_database_name`) — callers never need
    to pass one.

    When *term_id* is given, also checks that no other SqlAttribute of the
    same term already uses an equivalent expression (*attribute_id*, when
    editing an existing attribute, excludes it from that check).

    Raises :class:`SqlAttributeExpressionConflict` on a duplicate SQL
    snippet. Raises :class:`SqlAttributeSqlError` when the SQL can't be
    resolved.
    """
    if term_id is not None:
        conflict = find_attr_by_expression(
            term_id=term_id,
            expression=expression,
            exclude_id=attribute_id,
        )
        if conflict is not None:
            raise SqlAttributeExpressionConflict("SQL snippet already exists")

    database_name = _resolve_database_name(connector)
    validate_sql(
        expression,
        get_dialects(database_name),
        get_schemas(database_name),
    )
    return {"valid": True, "expression": expression}


def _reembed_sql_attribute(attr_id: str, database_name: str | None) -> None:
    vdb = get_semantic_vdb()
    vdb.delete_by_id(attr_id)
    _embed_sql_attribute(
        embed_params=get_embed_params(),
        vdb=vdb,
        attr_id=attr_id,
        database_name=database_name,
    )


def _relink_reviewed_sql(attr_id: str, name: str, expression: str, query: Any) -> None:
    """Rebuild the statement's catalog links, which a source reset cascades away.

    The attribute row already exists, so ``add_query`` leaves it untouched.
    """
    attr_node = CatalogNode(
        name=name,
        label=LABEL_SQL_ATTRIBUTE,
        props={"name": name},
        existing_id=attr_id,
    )
    _persist_attr_with_sql(attr_node, expression, query)


# ---------------------------------------------------------------------------
# Write API
# ---------------------------------------------------------------------------


def _publish_history_attribute(
    attr_node: CatalogNode,
    expression: str,
    query_obj: Any,
    term_id: str,
    term_name: str,
    database_name: str | None,
) -> dict[str, Any]:
    """Keep a failed query-history suggestion eligible for a later pass."""
    props = attr_node.get_properties()
    doc = build_sql_attribute_doc(
        attr_id=attr_node.get_id(),
        name=props["name"],
        description=props["description"],
        term_name=term_name,
        sql_text=expression,
        source=SQL_ATTR_SOURCE_SQL,
    )
    rows = build_document_embed_rows([doc], database_name)
    batches = to_vdb_records(
        embed_rows(rows, get_embed_params(), what=LABEL_SQL_ATTRIBUTE)
    )
    if not batches:
        raise RuntimeError("History SqlAttribute embedding produced no usable record")

    vdb = get_semantic_vdb()
    vdb.create_index()
    # Run remote embedding before entering the fenced transaction. Graph
    # writes and the vector then commit together, under one write barrier.
    with write_transaction():
        term = lock_term_embedding_inputs(term_id)
        if term is None or term["name"] != term_name:
            raise ValueError(f"Term {term_id!r} changed during embedding")
        insert_new_sql_attribute(props)
        if (
            find_attr_by_expression(
                term_id=term_id, expression=expression, exclude_id=None
            )
            is not None
        ):
            raise SqlAttributeExpressionConflict("SQL snippet already exists")
        row = _persist_attr_with_sql(attr_node, expression, query_obj)
        link_to_term(row["id"], term_id)
        vdb.insert_records_in_transaction(batches[0], store())
    return row


def create_sql_attribute(
    *,
    name: str,
    description: str,
    expression: str,
    term_id: str,
    connector: str | None = None,
    source: str = "manual",
    owner_id: str | None = None,
    created_by: str | None = None,
) -> dict[str, Any]:
    """Create a SqlAttribute, its Sql node, link to a Term, and embed.

    The connector is resolved server-side (see
    :func:`_resolve_database_name`) — callers never need to pass one.
    ``owner_id`` is stored when given; ``None`` leaves the attribute
    unassigned. The caller has already checked that the id may own it.
    ``created_by`` is the user id from the gateway. Compilation leaves it
    unset, which the panel shows as Auto Generated.

    Raises :class:`SqlAttributeNameConflict` when ``name`` is already used.
    Raises :class:`SqlAttributeSqlError` when the SQL can't be resolved.
    Raises ``ValueError`` when the Term doesn't exist.
    """
    database_name = _resolve_database_name(connector)

    conflict = find_attr_by_name(name, exclude_id=None)
    if conflict is not None:
        raise SqlAttributeNameConflict(
            f"SqlAttribute with name {name!r} already exists (id={conflict['id']!r})"
        )

    term = get_slim_term_by_id(term_id)
    if not term:
        raise ValueError(f"Term with id {term_id!r} not found")

    expression_conflict = find_attr_by_expression(
        term_id=term_id,
        expression=expression,
        exclude_id=None,
    )
    if expression_conflict is not None:
        raise SqlAttributeExpressionConflict("SQL snippet already exists")

    query_obj = validate_sql(
        expression,
        get_dialects(database_name),
        get_schemas(database_name),
    )

    props = {
        "name": name,
        "description": description,
        "expression": expression,
        "source": source,
    }
    if owner_id is not None:
        props["owner_id"] = owner_id
    if created_by is not None:
        props["created_by"] = created_by
    attr_node = CatalogNode(
        name=name,
        label=LABEL_SQL_ATTRIBUTE,
        props=props,
        match_props={"name": name},
    )

    if source == SQL_ATTR_SOURCE_SQL:
        row = _publish_history_attribute(
            attr_node, expression, query_obj, term_id, term["name"], database_name
        )
    else:
        row = _persist_attr_with_sql(attr_node, expression, query_obj)
        link_to_term(row["id"], term_id)
        _embed_sql_attribute(
            embed_params=get_embed_params(),
            vdb=get_semantic_vdb(),
            attr_id=row["id"],
            database_name=database_name,
        )
    row["review_status"] = "pending"
    row["term_name"] = term["name"]
    row["term_id"] = term_id
    row["database_name"] = database_name

    return row


def update_sql_attribute(
    *,
    attr_id: str,
    name: str | None = None,
    description: str | None = None,
    expression: str | None = None,
    term_id: str | None = None,
    connector: str | None = None,
    source: str = "manual",
    certified: bool | None = None,
    owner_id: str | None = None,
    set_owner: bool = False,
    modified_by: str | None = None,
    touch: bool = False,
) -> dict[str, Any] | None:
    """Update a SqlAttribute.

    When *expression* is given, replaces the full record: re-parses SQL,
    re-links the Term, and re-embeds. *name* and *term_id* are required in
    that case.

    When *expression* is omitted, patches name/description and/or the
    certification flag only. The certification flag carries no embedding
    content, so a certification-only patch skips the VDB refresh.

    The connector is resolved server-side (see
    :func:`_resolve_database_name`) — callers never need to pass one.

    Returns the updated row or ``None`` when no SqlAttribute with
    ``attr_id`` exists.
    """
    existing = get_full_sql_attribute_by_id(attr_id)
    if existing is None:
        return None

    if expression is not None:
        if name is None or term_id is None:
            raise ValueError(
                "name and term_id are required when updating SQL expression"
            )

        next_name = name.strip()
        next_description = (
            description if description is not None else existing.get("description", "")
        )
        database_name = _resolve_database_name(connector)

        name_changed = (existing.get("name") or "").strip() != next_name
        expression_changed = (
            existing.get("expression") or ""
        ).strip() != expression.strip()

        conflict = find_attr_by_name(next_name, exclude_id=attr_id)
        if conflict is not None:
            raise SqlAttributeNameConflict(
                f"SqlAttribute with name {next_name!r} already exists "
                f"(id={conflict['id']!r})"
            )

        term = get_slim_term_by_id(term_id)
        if not term:
            raise ValueError(f"Term with id {term_id!r} not found")

        query_obj = validate_sql(
            expression,
            get_dialects(database_name),
            get_schemas(database_name),
        )

        attr_node = CatalogNode(
            name=next_name,
            label=LABEL_SQL_ATTRIBUTE,
            props={
                "name": next_name,
                "description": next_description,
                "expression": expression,
                "source": source,
            },
            match_props={"id": attr_id},
            existing_id=attr_id,
        )

        with write_transaction():
            # Update the owner row first, acquiring the same lock as approval.
            sql_attr_dal.update_sql_attribute(
                attr_id,
                name=next_name,
                description=next_description,
                expression=expression,
                source=source,
                modified_by=modified_by,
                touch=touch,
            )
            detach_existing_sql_edges(attr_id)
            if name_changed or expression_changed:
                clear_sql_attribute_description_suggestion(attr_id)
            _persist_attr_with_sql(attr_node, expression, query_obj)
            link_to_term(attr_id, term_id)
            if expression_changed:
                pii_tag = get_tag_by_name(PII_TAG_NAME)
                realign_sql_attribute_pii(
                    attr_id,
                    str(pii_tag["id"]) if pii_tag else None,
                )
        _reembed_sql_attribute(attr_id, database_name)
        row = get_full_sql_attribute_by_id(attr_id)
        return {**row, "database_name": database_name} if row is not None else None

    next_name = name.strip() if name is not None else existing.get("name", "")
    if not next_name:
        raise ValueError("SQL attribute name cannot be blank")

    next_description = (
        description if description is not None else existing.get("description", "")
    )

    name_changed = (existing.get("name") or "").strip() != next_name
    description_changed = (existing.get("description") or "") != next_description
    certification_changed = certified is not None
    owner_changed = set_owner and existing.get("owner_id") != owner_id
    if (
        not name_changed
        and not description_changed
        and not certification_changed
        and not owner_changed
    ):
        return existing

    if name_changed:
        conflict = find_attr_by_name(next_name, exclude_id=attr_id)
        if conflict is not None:
            raise SqlAttributeNameConflict(
                f"SqlAttribute with name {next_name!r} already exists "
                f"(id={conflict['id']!r})"
            )

    with write_transaction():
        if certified is True:
            reviewed_sql, database_name, query = validate_for_review(
                attr_id, existing.get("expression")
            )
            locked = lock_review_target(attr_id)
            if locked is None:
                return None
            if locked["expression"] != reviewed_sql:
                raise ValueError(
                    "The SQL changed while it was being reviewed; review it again"
                )
            _relink_reviewed_sql(attr_id, next_name, reviewed_sql, query)
            record_review(
                attr_id,
                reviewed_sql,
                query.get_tables_ids(),
                query.get_column_ids(),
                locked_source=database_name,
            )
        if name_changed:
            clear_sql_attribute_description_suggestion(attr_id)
        sql_attr_dal.update_sql_attribute(
            attr_id,
            name=next_name if name_changed else None,
            description=next_description if description_changed else None,
            certified=certified,
            owner_id=owner_id,
            set_owner=set_owner,
            modified_by=modified_by,
            touch=touch,
        )
    if name_changed or description_changed:
        _reembed_sql_attribute(attr_id, existing.get("database_name"))

    return get_full_sql_attribute_by_id(attr_id)


def delete_sql_attribute(attr_id: str) -> dict[str, Any] | None:
    """Delete a SqlAttribute, its edges, and its VDB embedding.

    Returns ``{"id": attr_id}`` on success, or ``None`` when not found.
    """
    if get_sql_attribute_by_id(attr_id) is None:
        return None

    delete_sql_attribute_node(attr_id)
    get_semantic_vdb().delete_by_id(attr_id)

    return {"id": attr_id}
