# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CLI entry point for semantic layer compilation.

Usage:
    python -m auto_ontology.semantic --database-name <database_name>
    python -m auto_ontology.semantic --show-fk-screening <table_id>
"""

from __future__ import annotations

import argparse
import json
import logging

from auto_ontology.env import load_env

load_env()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compile business taxonomy (Term, ColumnAttribute, sample values)"
    )
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument(
        "--database-name",
        help="Database name — must match the SQL connector and tabular ingest.",
    )
    command.add_argument(
        "--show-fk-screening",
        metavar="TABLE_ID",
        help="Print the latest FK screening decisions for a catalog table as JSON",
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

    if args.show_fk_screening is not None:
        from auto_ontology.dal.fk_candidates import fetch_fk_screening_decisions

        print(
            json.dumps(fetch_fk_screening_decisions(args.show_fk_screening), indent=2)
        )
        return

    from auto_ontology.ingestion_service.history import (
        RUN_FAILED,
        RUN_SUCCEEDED,
        record_run_finish,
        record_run_start,
    )
    from auto_ontology.semantic.compile import run_semantic_compilation

    run_id = record_run_start()
    try:
        run_semantic_compilation(args.database_name, compile_run_id=run_id)
    except Exception:
        record_run_finish(run_id, RUN_FAILED)
        raise
    else:
        record_run_finish(run_id, RUN_SUCCEEDED)


if __name__ == "__main__":
    main()
