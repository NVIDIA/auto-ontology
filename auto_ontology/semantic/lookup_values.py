# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Store the lookup values of a database that is already compiled.

Compilation stores them as it profiles each table. A catalog compiled before
that has none, and recompiling it for this alone would redo every description
and embedding. This reads each table once, the way profiling does, and writes
only the values.

Usage:
    python -m auto_ontology.semantic.lookup_values --database-name <database_name>
"""

from __future__ import annotations

import argparse
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from auto_ontology.env import load_env

logger = logging.getLogger(__name__)

# Tables read at once. Each read is one bounded SELECT, so this is a courtesy
# to the warehouse rather than a memory limit.
_WORKERS = 8


def refresh_database_lookup_values(
    database_name: str, *, probe_distinct_values: bool = True
) -> dict[str, int]:
    """Refresh every table of *database_name*; return what happened, in counts.

    ``tables`` were looked at, ``indexed`` had values stored, ``values`` is how
    many, and ``failed`` could not be read and keep what they had.

    With ``probe_distinct_values`` off only tables small enough to read whole
    are indexed, and no ``SELECT DISTINCT`` is sent — the same choice
    compilation's "Distinct Value Scanning" setting makes.
    """
    from auto_ontology.dal.column_values import fetch_tables_with_column_types
    from auto_ontology.semantic.visit_enter import (
        _resolve_connector,
        refresh_lookup_values,
    )

    connector = _resolve_connector(database_name)
    if connector is None:
        raise ValueError(f"no connection is configured for {database_name!r}")
    tables = fetch_tables_with_column_types(database_name)

    def refresh(table: dict[str, Any]) -> int | None:
        return refresh_lookup_values(
            table,
            table["columns"],
            connector,
            probe_distinct_values=probe_distinct_values,
        )

    with ThreadPoolExecutor(max_workers=_WORKERS) as pool:
        stored = list(pool.map(refresh, tables))

    for table, count in zip(tables, stored):
        if count:
            logger.info("[%s] stored %d lookup value(s)", table["name"], count)
    return {
        "tables": len(tables),
        "indexed": sum(1 for count in stored if count),
        "values": sum(count or 0 for count in stored),
        "failed": sum(1 for count in stored if count is None),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Store lookup values for an already compiled database"
    )
    parser.add_argument(
        "--database-name",
        required=True,
        help="Database name — must match the SQL connector and tabular ingest.",
    )
    parser.add_argument(
        "--skip-distinct-probes",
        action="store_true",
        help="Index only tables small enough to read whole; send no SELECT DISTINCT.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    summary = refresh_database_lookup_values(
        args.database_name, probe_distinct_values=not args.skip_distinct_probes
    )
    logger.info(
        "%s: %d table(s), %d with lookup values (%d values), %d unreadable",
        args.database_name,
        summary["tables"],
        summary["indexed"],
        summary["values"],
        summary["failed"],
    )


if __name__ == "__main__":
    load_env()
    main()
