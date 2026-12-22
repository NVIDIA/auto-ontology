# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve configured connections for the ingestion-service schedulers.

Connections come from the ``CONNECTION_STRINGS`` env var when set, otherwise
from the catalog (Vault-resolved). Both the data and semantic schedulers
resolve through here so they see the *same* set — in particular env-var
connections, which never reach the catalog.
"""

from __future__ import annotations

import logging
import os

from auto_ontology.connectors.connection_string_factory import build_connection_string
from auto_ontology.connectors.registry import (
    configured_connection_strings,
    create_connector,
    parse_connection_strings,
)
from auto_ontology.dal.connections import list_connections

logger = logging.getLogger(__name__)


def resolve_connection_strings() -> list[str]:
    """Return the connection strings to process this pass (env var or the catalog)."""
    raw = os.environ.get("CONNECTION_STRINGS", "")
    connections = parse_connection_strings(raw)
    if connections:
        logger.info("connections: using CONNECTION_STRINGS env (%d)", len(connections))
        return connections

    try:
        return [build_connection_string(conn) for conn in list_connections()]
    except Exception:
        logger.exception("connections: failed to load from the store")
        return []


def resolve_database_names() -> list[str]:
    """Return the distinct database names behind the configured connections.

    The name is read from the connector (``SELECT current_database()`` on
    Postgres, etc.) so it matches exactly what ingestion used as the catalog /
    VDB key — the same value ``run_ingest`` derives. A connection that can't be
    opened is skipped rather than failing the whole pass.
    """
    names: list[str] = []
    for connection_string in resolve_connection_strings():
        try:
            connector = create_connector(connection_string)
        except Exception:
            logger.exception("connections: failed to open connector; skipping")
            continue
        try:
            name = str(connector.database_name or "").strip()
        finally:
            connector.close()
        if name:
            names.append(name)
    # Preserve order, drop duplicates.
    return list(dict.fromkeys(names))


_env_names_cache: tuple[tuple[str, ...], list[str]] | None = None


def env_owns_database(database_name: str) -> bool:
    """Whether an env-configured connection owns *database_name*.

    Strict probe for delete-cleanup's successor guard: env ownership
    is invisible to the row/Vault check, and unknown must never read
    as absent. A proven match (canonical key, so case/padding
    variants count) returns True even if another env string fails;
    no match plus any failure raises, so the caller retries bounded
    and then abandons the cleanup instead of wiping. Names come from
    ``connector.database_name`` -- the value ingestion keys the graph
    by -- never URL parsing. A successful full scan is cached keyed
    by the configured strings (deployment-static), so retries do not
    reopen every connector; a match exits early.
    """
    global _env_names_cache
    from auto_ontology.dal.connections import database_name_key

    connections = configured_connection_strings()
    if not connections:
        return False
    cache_key = tuple(connections)
    if _env_names_cache is not None and _env_names_cache[0] == cache_key:
        names = _env_names_cache[1]
        return database_name_key(database_name) in {
            database_name_key(name) for name in names
        }
    target = database_name_key(database_name)
    names = []
    failure: Exception | None = None
    for connection_string in connections:
        try:
            connector = create_connector(connection_string)
            try:
                name = str(connector.database_name or "").strip()
            finally:
                connector.close()
        except Exception as exc:  # noqa: BLE001 - re-raised below if no match
            failure = failure or exc
            continue
        if not name:
            failure = failure or ConnectionError(
                "an env-configured connection reports no database name; "
                "its graph ownership is unknown"
            )
            continue
        names.append(name)
        if database_name_key(name) == target:
            return True
    if failure is not None:
        raise failure
    _env_names_cache = (cache_key, names)
    return False
