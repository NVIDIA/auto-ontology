# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Retry markers for semantic compiler vector writes."""

from uuid import uuid4

from sqlalchemy import Select, delete, func, select, tuple_
from sqlalchemy.dialects.postgresql import insert

from auto_ontology.dal import schema as s
from auto_ontology.dal.session import store

_pending = s.semantic_embedding_pending


def queue_embeddings(table_id: str, node_ids: list[str]) -> dict[str, str]:
    """Mark the current attempt before fetching vectors."""
    if not node_ids:
        return {}
    revision = uuid4().hex
    statement = insert(_pending).values(
        [
            {"table_id": table_id, "node_id": node_id, "revision": revision}
            for node_id in sorted(set(node_ids))
        ]
    )
    store().query_write(
        statement.on_conflict_do_update(
            index_elements=[_pending.c.table_id, _pending.c.node_id],
            set_={"revision": statement.excluded.revision},
        )
    )
    return dict.fromkeys(node_ids, revision)


def _in_database(query: Select, database_name: str) -> Select:
    return (
        query.select_from(_pending)
        .join(s.catalog_table, s.catalog_table.c.id == _pending.c.table_id)
        .join(s.catalog_schema, s.catalog_schema.c.id == s.catalog_table.c.schema_id)
        .join(
            s.catalog_database,
            s.catalog_database.c.id == s.catalog_schema.c.database_id,
        )
        .where(s.catalog_database.c.name == database_name)
    )


def pending_embedding_count(database_name: str) -> int:
    """Count outstanding nodes without loading retry markers into memory."""
    query = _in_database(select(func.count().label("count")), database_name)
    return int(store().query_read(query)[0]["count"])


def pending_embeddings(database_name: str) -> dict[str, dict[str, str]]:
    """Snapshot only the outstanding work for this database."""
    query = _in_database(
        select(_pending.c.table_id, _pending.c.node_id, _pending.c.revision),
        database_name,
    ).order_by(_pending.c.table_id, _pending.c.node_id)
    by_table: dict[str, dict[str, str]] = {}
    for row in store().query_read(query):
        by_table.setdefault(row["table_id"], {})[row["node_id"]] = row["revision"]
    return by_table


def finish_embeddings(table_id: str, revisions: dict[str, str]) -> None:
    """Acknowledge only the exact revision that was written or became obsolete."""
    if revisions:
        store().query_write(
            delete(_pending).where(
                _pending.c.table_id == table_id,
                tuple_(_pending.c.node_id, _pending.c.revision).in_(
                    list(revisions.items())
                ),
            )
        )


def lock_embeddings(table_id: str, revisions: dict[str, str]) -> dict[str, str]:
    """Lock still-current markers inside the caller's short write transaction."""
    if not revisions:
        return {}
    query = (
        select(_pending.c.node_id, _pending.c.revision)
        .where(
            _pending.c.table_id == table_id,
            tuple_(_pending.c.node_id, _pending.c.revision).in_(
                list(revisions.items())
            ),
        )
        .order_by(_pending.c.node_id)
        .with_for_update()
    )
    return {row["node_id"]: row["revision"] for row in store().query_read(query)}
