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
)
from auto_ontology.dal.connections import list_connections

logger = logging.getLogger(__name__)


def _resolve_connection_strings() -> tuple[list[str], int]:
    """Connection strings to process this pass, plus rejected count.

    A stored connection whose string cannot be built is rejected on its
    own instead of dropping every stored connection, mirroring
    ``get_connectors``. Building is pure and local, so any failure here
    is that connection's configuration.
    """
    raw = os.environ.get("CONNECTION_STRINGS", "")
    connections = parse_connection_strings(raw)
    if connections:
        logger.info("connections: using CONNECTION_STRINGS env (%d)", len(connections))
        return connections, 0

    try:
        stored = list_connections()
    except Exception:
        logger.exception("connections: failed to load from the store")
        return [], 0
    strings: list[str] = []
    rejected = 0
    for conn in stored:
        try:
            strings.append(build_connection_string(conn))
        except Exception as exc:
            rejected += 1
            logger.warning(
                "connections: skipping misconfigured connection for database %r (%s)",
                conn.get("database"),
                type(exc).__name__,
            )
    return strings, rejected


def resolve_connection_strings() -> list[str]:
    """Return the connection strings to process this pass (env var or the catalog)."""
    strings, _ = _resolve_connection_strings()
    return strings


def resolve_database_names_and_rejected_count() -> tuple[list[str], int]:
    """Distinct database names, plus how many connections were rejected.

    The name is read from the connector (``SELECT current_database()`` on
    Postgres, etc.) so it matches exactly what ingestion used as the catalog /
    VDB key — the same value ``run_ingest`` derives. A connection that can't be
    opened is skipped rather than failing the whole pass, but it is
    counted: the semantic scheduler reports it as failed instead of
    claiming success over the rest, and an all-rejected pass is not
    mistaken for no connections configured.
    """
    connection_strings, rejected = _resolve_connection_strings()
    names: list[str] = []
    for connection_string in connection_strings:
        try:
            connector = create_connector(connection_string)
        except Exception:
            logger.exception("connections: failed to open connector; skipping")
            rejected += 1
            continue
        try:
            name = str(connector.database_name or "").strip()
        finally:
            connector.close()
        if name:
            names.append(name)
        else:
            rejected += 1
    # Preserve order, drop duplicates.
    return list(dict.fromkeys(names)), rejected


def resolve_database_names() -> list[str]:
    """Return the distinct database names behind the configured connections."""
    names, _ = resolve_database_names_and_rejected_count()
    return names
