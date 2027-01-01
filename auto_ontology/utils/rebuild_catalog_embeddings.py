# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CLI: embed a database's changed Table/Column rows, or every one of them.

Usage:
    python -m auto_ontology.utils.rebuild_catalog_embeddings <database_name> [--force]

``--force`` re-embeds every row, which is how the vectors are rebuilt under a new
embedding model. It touches only the data-layer vectors -- not the catalog, and
not the user-authored semantic layer, which the ingest delete would remove.
"""

from __future__ import annotations

import argparse
import logging

from auto_ontology.env import load_env

load_env()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("database_name")
    parser.add_argument(
        "--force",
        action="store_true",
        help="re-embed every row, e.g. after switching the embedding model",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    from auto_ontology.utils import get_embed_params
    from auto_ontology.utils.catalog_embed_sync import (
        IncompleteSyncError,
        sync_catalog_embeddings,
    )

    try:
        written = sync_catalog_embeddings(
            args.database_name, get_embed_params(), force=args.force, strict=True
        )
    except IncompleteSyncError as exc:
        # Not a success: the skipped rows still carry their old vectors, and
        # without --force they would look current, so the retry needs it too.
        again = ""
        if exc.retryable:
            again = " Run it again with --force." if args.force else " Run it again."
        raise SystemExit(f"Incomplete: {exc}.{again}") from exc
    print(f"{written} row(s) written for {args.database_name}")


if __name__ == "__main__":
    main()
