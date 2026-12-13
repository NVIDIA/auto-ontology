# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local ingest: docker-compose Postgres source → pgvector embeddings store.

Run after ``docker compose up -d`` and ``dev_tools.fixtures.seed_local_postgres``.

Usage::

    uv run --no-sync python -m dev_tools.local_ingest
"""

from __future__ import annotations

import logging
import os

from auto_ontology.catalog.ingest import raise_if_nothing_readable, refresh_catalog
from auto_ontology.connectors.registry import create_connector
from auto_ontology.utils import get_embed_params
from auto_ontology.utils.catalog_embed_sync import sync_catalog_embeddings

logger = logging.getLogger("dev_tools.local_ingest")


def run_ingest(connection_string: str) -> None:
    """Ingest the catalog, then embed what changed and write it to pgvector."""
    connector = create_connector(connection_string)

    result = refresh_catalog(connector)

    # The same sync the ingestion service runs: only new or changed rows are
    # embedded and stamped with the model, and re-running does not duplicate rows.
    # It runs before the readability check, so confirmed drops leave pgvector too.
    written = sync_catalog_embeddings(connector.database_name, get_embed_params())
    logger.info("Tabular ingest: %d rows written to pgvector.", written)
    raise_if_nothing_readable(result, connector.database_name)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # Remote source DB to extract tabular schema/embeddings from. Kept separate
    # from the local POSTGRES_* vars (which point at the pgvector store).
    _CONNECTION_STRINGS = os.environ.get("CONNECTION_STRINGS", "")
    connection_string = _CONNECTION_STRINGS.split(",")[0].strip()
    if not connection_string:
        raise EnvironmentError(
            "CONNECTION_STRINGS is not set. Add it to your .env, e.g.:\n\n"
            "    CONNECTION_STRINGS=postgresql://user:password@host:5432/dbname"
        )
    try:
        run_ingest(connection_string)
    except KeyboardInterrupt:
        logger.info("local_ingest: shutting down")
        raise SystemExit(0)
