# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A seeded catalog lookup followed by unchanged SQL on the two source fixtures."""

import os
from pathlib import Path
from urllib.parse import quote

import pytest

from auto_ontology.connectors.postgres import PostgresDatabase
from auto_ontology.connectors.sqlite import SQLiteDatabase
from auto_ontology.dal.datasources import fetch_schema_ids_for_database
from auto_ontology.retrieval.text_to_sql import chat_sql
from auto_ontology.retrieval.text_to_sql.react import catalog, loop
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
from dev_tools import fixtures


@pytest.mark.parametrize(
    ("database", "schema", "table", "column"),
    [
        ("chinook", "main", "InvoiceLine", "InvoiceId"),
        ("pagila", "public", "film_actor", "actor_id"),
    ],
)
def test_retrieve_qualified_then_submit(database, schema, table, column, monkeypatch):
    if not os.getenv("POSTGRES_USER") or not fetch_schema_ids_for_database(database):
        pytest.skip("requires the seeded Chinook/Pagila catalog and sources")
    monkeypatch.setattr(catalog, "_meaning_hits", lambda *_: [])
    monkeypatch.setattr(catalog, "_uncovered_physical_hits", lambda *_: [])
    monkeypatch.setattr(chat_sql, "get_sql_query_timeout_seconds", lambda: 3)
    if database == "chinook":
        connector = SQLiteDatabase(
            str(Path(fixtures.__file__).parent / "sql/chinook.sqlite")
        )
    else:
        monkeypatch.setenv("PGPASSWORD", os.environ["POSTGRES_PASSWORD"])
        user = quote(os.environ["POSTGRES_USER"], safe="")
        host, port = (
            os.getenv("POSTGRES_HOST", "localhost"),
            os.getenv("POSTGRES_PORT", "5432"),
        )
        connector = PostgresDatabase(f"postgresql://{user}@{host}:{port}/pagila")
    try:
        ctx = ToolContext(
            connectors=[connector],
            database_name=database,
            requirements=[],
            evidence_conflicts=[],
        )
        name = f"{schema}.{table}"
        sql = f"SELECT x.{column} FROM {name} AS x LIMIT 3"
        refusal, submission = loop.submit(ctx, sql)
        assert submission is None and f"Not in view: {name}" in refusal
        assert not ctx.was_shown(schema, table)
        text = loop._retrieve(ctx, name, None, "sql")
        assert f"TABLE {name}" in text and column in text
        assert ctx.was_shown(schema, table)
        _, submission = loop.submit(ctx, sql)
        assert submission and submission.sql == sql
        assert submission.db_response and submission.db_response.result
    finally:
        connector.close()
