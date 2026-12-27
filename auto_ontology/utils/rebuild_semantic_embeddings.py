# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CLI: reconcile semantic-layer VDB vectors against committed store state.

Usage:
    python -m auto_ontology.utils.rebuild_semantic_embeddings [--database NAME] [--force] [--prune]

``--force`` re-embeds every semantic placement regardless of stored text or
model stamp. ``--prune`` deletes orphaned ``(id, database_name)`` vectors that
are no longer present in the store; by default removals are skipped.

For existing PostgreSQL collections, check for an expression index on
``langchain_metadata ->> 'id'`` before a large rebuild. If absent, run
this once in a quiet period outside a transaction, substituting the actual
schema and collection name (new collections get this index automatically)::

    CREATE INDEX CONCURRENTLY ON schema_name.collection_name
        USING hash ((langchain_metadata ->> 'id'));
    ANALYZE schema_name.collection_name;
"""

from __future__ import annotations

import argparse
import logging

from auto_ontology.env import load_env

load_env()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--database",
        dest="database_name",
        default=None,
        help="reconcile only placements in this database (default: all placements)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="re-embed every row, e.g. after switching the embedding model",
    )
    parser.add_argument(
        "--prune",
        action="store_true",
        help="delete orphaned semantic placements no longer in the store",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    from auto_ontology.utils import get_embed_params
    from auto_ontology.utils.catalog_embed_sync import (
        IncompleteSyncError,
        exit_incomplete_sync,
    )
    from auto_ontology.utils.semantic_embed_sync import sync_semantic_embeddings

    try:
        written = sync_semantic_embeddings(
            get_embed_params(),
            database_name=args.database_name,
            force=args.force,
            strict=True,
            prune=args.prune,
        )
    except IncompleteSyncError as exc:
        exit_incomplete_sync(exc, force=args.force)
    scope = args.database_name or "all databases"
    print(f"{written} semantic row(s) written for {scope}")


if __name__ == "__main__":
    main()
