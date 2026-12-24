# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Durable marker for unfinished empty-scope Table/Column vector cleanups.

When an authorized filtered refresh commits deletion of a database's last
catalog schemas, it marks that database here in the same Postgres transaction.
If the process stops before Table/Column vectors are deleted from pgvector, a
subsequent current-revision sync sees the marker and finishes the cleanup under
the exclusive scope lock without granting any authority to the superseded run.

Lives in the ``vdb`` schema (outside Alembic's ``public``-only metadata, beside
pgvector collections) so image rollbacks do not require a schema downgrade.
"""

from __future__ import annotations

from sqlalchemy import text

from auto_ontology.dal import session
from auto_ontology.dal.session import store

_TABLE = "vdb.empty_vector_cleanup_pending"


def _is_postgres() -> bool:
    return session.get_engine().dialect.name == "postgresql"


def _table_exists() -> bool:
    if not _is_postgres():
        return False
    rows = store().query_read(
        text("SELECT to_regclass(:table_name) AS name"),
        {"table_name": _TABLE},
    )
    return bool(rows and rows[0]["name"] is not None)


def ensure_empty_vector_cleanup_table() -> None:
    """Create the marker table in ``vdb`` if it does not exist yet."""
    if not _is_postgres() or _table_exists():
        return
    if not store().query_read(text("SELECT 1 FROM pg_namespace WHERE nspname = 'vdb'")):
        store().query_write(text("CREATE SCHEMA IF NOT EXISTS vdb"))
    store().query_write(
        text(
            f"""
            CREATE TABLE IF NOT EXISTS {_TABLE} (
                database_name TEXT PRIMARY KEY,
                updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            """
        )
    )


def mark_empty_vector_cleanup_pending(database_name: str) -> None:
    """Record an unfinished empty-scope vector cleanup inside the active transaction."""
    if not database_name or not _is_postgres():
        return
    store().query_write(
        text(
            f"""
            INSERT INTO {_TABLE} (database_name, updated_at)
            VALUES (:database_name, now())
            ON CONFLICT (database_name)
            DO UPDATE SET updated_at = now()
            """
        ),
        {"database_name": database_name},
    )


def has_pending_empty_vector_cleanup(database_name: str) -> bool:
    """Whether *database_name* has an unfinished empty-scope vector cleanup."""
    if not database_name or not _table_exists():
        return False
    rows = store().query_read(
        text(f"SELECT 1 FROM {_TABLE} WHERE database_name = :database_name"),
        {"database_name": database_name},
    )
    return bool(rows)


def clear_empty_vector_cleanup_pending(database_name: str | None) -> None:
    """Clear the marker for *database_name*, or for every database when ``None``."""
    if not _table_exists():
        return
    if database_name is None:
        store().query_write(text(f"DELETE FROM {_TABLE}"))
        return
    if not database_name:
        return
    store().query_write(
        text(f"DELETE FROM {_TABLE} WHERE database_name = :database_name"),
        {"database_name": database_name},
    )
