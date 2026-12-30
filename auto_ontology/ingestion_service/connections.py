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
    create_connector,
    parse_connection_strings,
    saved_connection_objects,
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
        saved = saved_connection_objects(list_connections())
    except Exception:
        logger.exception("connections: failed to load from the store")
        return []
    # Build each connection separately, as ``registry.get_connectors`` does,
    # so one bad record does not drop the rest.
    built: list[str] = []
    for conn in saved:
        try:
            built.append(build_connection_string(conn))
        except Exception:
            logger.exception(
                "connections: skipping saved connection %r: its connection "
                "string cannot be built",
                conn.get("database"),
            )
    return built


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
