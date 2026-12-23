# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CLI entry point for semantic layer compilation.

Usage:
    python -m auto_ontology.semantic --database-name <database_name> \\
        [--rules-text-file <rules.md>]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from auto_ontology.env import load_env

load_env()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Compile business taxonomy (Term, ColumnAttribute, sample values)"
    )
    parser.add_argument(
        "--database-name",
        required=True,
        help="Database name — must match the SQL connector and tabular ingest.",
    )
    parser.add_argument(
        "--rules-text-file",
        type=Path,
        help="Free text of business rules; split into rules that replace the "
        "domain summary's business_rules before compiling.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    from auto_ontology.semantic.compile import run_semantic_compilation
    from auto_ontology.vdb.postgres import dispose_engine

    if args.rules_text_file:
        from auto_ontology.semantic.rule_split import save_rules_from_text

        save_rules_from_text(args.database_name, args.rules_text_file.read_text())

    try:
        run_semantic_compilation(args.database_name)
    finally:
        dispose_engine()


if __name__ == "__main__":
    main()
