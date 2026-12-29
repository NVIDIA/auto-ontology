# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CLI: re-embed every stored vector under the configured embedding model.

Usage:
    python -m auto_ontology.utils.reembed_vectors [--dry-run] [--force]

Each vector table keeps the text its vectors were embedded from, so switching
``EMBED_MODEL`` (and ``EMBED_DIMENSIONS``) needs no re-ingest: this embeds each
row's stored text again and swaps the vectors in place. The catalog, the
semantic layer and the conversation graphs are untouched.

A table is embedded in full before anything is written, then its column is
retyped and filled in one transaction, so a failed embed leaves it as it was.
A row with no text has nothing to embed or match, so it is deleted.
Tables already at the configured width are skipped, which makes a rerun after a
partial failure pick up where it stopped; a switch to a model of the same width
needs ``--force``, which re-embeds them all. Stop the API server and the ingestion
service first: a vector they write mid-run has the old width.
"""

from __future__ import annotations

import argparse
import logging

from auto_ontology.env import load_env

load_env()

logger = logging.getLogger(__name__)


def _vector_tables(conn: object, schema: str) -> list[tuple[str, str, int]]:
    """``(table, base type, width)`` of every table in *schema* with an embedding."""
    from sqlalchemy import text

    rows = conn.execute(
        text(
            "SELECT cl.relname, t.typname, a.atttypmod "
            "FROM pg_attribute a "
            "JOIN pg_class cl ON cl.oid = a.attrelid "
            "JOIN pg_namespace n ON n.oid = cl.relnamespace "
            "JOIN pg_type t ON t.oid = a.atttypid "
            "WHERE n.nspname = :schema AND cl.relkind = 'r' "
            "AND a.attname = 'embedding' AND NOT a.attisdropped "
            "ORDER BY cl.relname"
        ),
        {"schema": schema},
    ).all()
    return [(name, typname, width) for name, typname, width in rows]


def _reembed_table(
    engine: object, schema: str, table: str, base: str, width: int, params: object
) -> int:
    from sqlalchemy import text

    from auto_ontology.utils.embedding import embed_texts

    qualified = f'"{schema}"."{table}"'
    with engine.connect() as conn:
        rows = conn.execute(
            text(f"SELECT langchain_id, content FROM {qualified}")
        ).all()
    blank = [row[0] for row in rows if not (row[1] or "").strip()]
    rows = [row for row in rows if (row[1] or "").strip()]
    ids = [row[0] for row in rows]
    vectors = embed_texts([row[1] for row in rows], params, "passage")
    missing = sum(1 for vector in vectors if not vector)
    if missing:
        raise RuntimeError(f"{table}: {missing}/{len(rows)} row(s) got no vector")
    if vectors and len(vectors[0]) != width:
        raise RuntimeError(
            f"{table}: the model returned {len(vectors[0])} dimensions, "
            f"EMBED_DIMENSIONS is {width}"
        )

    with engine.begin() as conn:
        indexes = [
            (name, definition)
            for name, definition in conn.execute(
                text(
                    "SELECT indexname, indexdef FROM pg_indexes "
                    "WHERE schemaname = :schema AND tablename = :table "
                    "AND indexdef ILIKE '%(embedding%'"
                ),
                {"schema": schema, "table": table},
            )
        ]
        for name, _ in indexes:
            conn.execute(text(f'DROP INDEX "{schema}"."{name}"'))
        conn.execute(
            text(
                f"ALTER TABLE {qualified} ALTER COLUMN embedding DROP NOT NULL, "
                f"ALTER COLUMN embedding TYPE {base}({width}) USING NULL"
            )
        )
        if blank:
            conn.execute(
                text(f"DELETE FROM {qualified} WHERE langchain_id = ANY(:ids)"),
                {"ids": blank},
            )
            logger.warning("%s: deleted %d row(s) with no text", table, len(blank))
        if rows:
            conn.execute(
                text(
                    "CREATE TEMP TABLE _reembed (id uuid PRIMARY KEY, v text) "
                    "ON COMMIT DROP"
                )
            )
            conn.execute(
                text("INSERT INTO _reembed (id, v) VALUES (:id, :v)"),
                [
                    {"id": row_id, "v": "[" + ",".join(map(repr, vector)) + "]"}
                    for row_id, vector in zip(ids, vectors)
                ],
            )
            conn.execute(
                text(
                    f"UPDATE {qualified} t SET embedding = r.v::{base}({width}) "
                    "FROM _reembed r WHERE t.langchain_id = r.id"
                )
            )
            conn.execute(
                text(
                    f"UPDATE {qualified} SET langchain_metadata = "
                    "(langchain_metadata::jsonb || "
                    "jsonb_build_object('embed_model', CAST(:model AS text)))::json "
                    "WHERE langchain_metadata::jsonb -> 'embed_model' IS NOT NULL"
                ),
                {"model": params.model_name},
            )
        conn.execute(
            text(f"ALTER TABLE {qualified} ALTER COLUMN embedding SET NOT NULL")
        )
        for _, definition in indexes:
            conn.execute(text(definition))
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="list the tables that would be re-embedded and stop",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="re-embed tables already at the configured width too",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    from sqlalchemy import text

    from auto_ontology.dal.session import get_engine
    from auto_ontology.utils import get_embed_params
    from auto_ontology.vdb import VDB_SCHEMA
    from auto_ontology.vdb.postgres import _embed_dimensions

    params = get_embed_params()
    width = _embed_dimensions()
    engine = get_engine()
    with engine.connect() as conn:
        tables = _vector_tables(conn, VDB_SCHEMA)
        counts = {
            table: conn.execute(
                text(
                    "SELECT count(*), "
                    "count(*) FILTER (WHERE coalesce(content, '') !~ '\\S') "
                    f'FROM "{VDB_SCHEMA}"."{table}"'
                )
            ).one()
            for table, _, _ in tables
        }

    def skipped(current: int) -> bool:
        return current == width and not args.force

    print(f"Model {params.model_name} at {width} dimensions")
    for table, base, current in tables:
        rows, blank = counts[table]
        if skipped(current):
            state = "skip (already at width)"
        elif blank:
            state = f"re-embed, delete {blank} row(s) with no text"
        else:
            state = "re-embed"
        print(f"  {table}: {base}({current}), {rows} row(s) -> {state}")
    if args.dry_run:
        return

    for table, base, current in tables:
        if skipped(current):
            continue
        written = _reembed_table(engine, VDB_SCHEMA, table, base, width, params)
        print(f"{table}: {written} row(s) re-embedded at {width} dimensions")


if __name__ == "__main__":
    main()
