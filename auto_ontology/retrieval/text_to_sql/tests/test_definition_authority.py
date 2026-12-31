# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import sqlite3
from contextlib import ExitStack, closing
from pathlib import Path

import pandas as pd
import pytest

from auto_ontology.catalog.model.schema import Schema
from auto_ontology.connectors.sqlite import SQLiteDatabase
from auto_ontology.retrieval.text_to_sql.react import catalog, loop, siblings
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
from auto_ontology.retrieval.text_to_sql.react.run_sql import run_sql

READ = "SELECT id FROM main.facts"
QUERY = "SELECT COUNT(*) AS n FROM main.facts CROSS JOIN main.anchor"


def _table(db: str, name: str) -> dict:
    return {
        "name": name,
        "id": db + name,
        "schema_name": "main",
        "database_name": db,
        "label": catalog.Labels.TABLE,
        "columns": [{"name": "id", "data_type": "INTEGER"}],
    }


@pytest.fixture
def episode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        "auto_ontology.infra.feature_flags._read_configuration_row", lambda key: None
    )
    monkeypatch.setattr(catalog, "_meaning_hits", lambda *_: [])
    monkeypatch.setattr(catalog, "_uncovered_physical_hits", lambda *_: [])
    monkeypatch.setattr(catalog, "fetch_schema_ids_for_database", lambda *_: [])
    monkeypatch.setattr(catalog, "fetch_composite_foreign_keys", lambda *_: [])
    monkeypatch.setattr(catalog, "find_join_path", lambda *a, **k: [])
    monkeypatch.setattr(siblings, "fetch_table_column_names", lambda *_: [])
    hits = []
    monkeypatch.setattr(catalog, "fetch_global_search", lambda *a, **k: hits)
    monkeypatch.setattr(catalog, "expand_info", lambda _: {h["id"]: h for h in hits})
    tables = [_table(db, t) for db in "ab" for t in ("anchor", "facts")]
    monkeypatch.setattr(
        catalog,
        "fetch_tables_by_ids",
        lambda ids: [t for t in tables if t["id"] in ids],
    )
    with ExitStack() as stack:
        ctx = ToolContext(connectors=[], question="Count records")
        for db, count in [("b", 4), ("a", 3)]:
            path = tmp_path / f"{db}.sqlite"
            with closing(sqlite3.connect(path)) as conn, conn:
                conn.executescript(
                    "CREATE TABLE facts(id INT); CREATE TABLE anchor(id INT);"
                    "INSERT INTO anchor VALUES (1);"
                )
                conn.executemany(
                    "INSERT INTO facts VALUES (?)", [(i,) for i in range(count)]
                )
            ctx.connectors.append(
                stack.enter_context(closing(SQLiteDatabase(str(path))))
            )
            rows = [
                {"table_name": t, "table_schema": "main"} for t in ("anchor", "facts")
            ]
            ctx.schemas[db] = {
                "main": Schema(
                    schema_tables_df=pd.DataFrame(rows),
                    schema_columns_df=pd.DataFrame(
                        [
                            {**r, "column_name": "id", "data_type": "INTEGER"}
                            for r in rows
                        ]
                    ),
                    is_creation_mode=False,
                )
            }
        yield ctx, hits


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize(
    "label", [catalog.Labels.CUSTOM_ANALYSIS, catalog.LABEL_SQL_ATTRIBUTE]
)
@pytest.mark.parametrize(
    "owner, sql, allowed",
    [
        ("b", READ, False),
        (None, READ, False),
        ("a", "WITH facts AS (SELECT 1 id) SELECT * FROM facts", False),
        (
            "a",
            "WITH x AS (SELECT * FROM main.facts) "
            "SELECT * FROM (WITH x AS (SELECT 1) SELECT * FROM x)",
            False,
        ),
        ("a", "WITH unused AS (SELECT * FROM main.facts) SELECT 1", False),
        ("a", READ, True),
        pytest.param(
            "a",
            "SELECT 1 AS facts /*" + "x" * 520 + "*/ FROM main.facts",
            False,
            id="hidden-table-visible-alias",
        ),
        pytest.param(
            "a",
            READ + " /*" + "x" * 520 + "*/",
            True,
            id="visible-table-clipped-comment",
        ),
        ("a", "WITH facts AS (SELECT * FROM main.facts) SELECT * FROM facts", True),
    ],
)
def test_definition_authority(episode, label, owner, sql, allowed, reverse):
    ctx, hits = episode
    if reverse:
        ctx.connectors.reverse()
    hits.append(
        {
            "name": "Report",
            "id": "report",
            "label": label,
            "sql": sql,
            "database_name": owner,
        }
    )
    text = catalog.retrieve(ctx, "report")
    assert (sql if len(sql) <= 500 else sql[:499] + "…") in text
    hits[:] = [_table("a", "anchor")]
    assert "anchor" in catalog.retrieve(ctx, "anchor")
    message, submission = loop.submit(ctx, QUERY, "count")
    if allowed:
        assert submission is not None, message
        assert json.loads(submission.db_response.result[0]) == [{"n": 3}]
    else:
        assert submission is None
        assert "Not in view: main.facts" in message
        assert "Not in view: main.facts" in run_sql(ctx, QUERY)
        assert ctx.sql_runs == 0


@pytest.mark.parametrize(
    "label", [catalog.Labels.CUSTOM_ANALYSIS, catalog.LABEL_SQL_ATTRIBUTE]
)
def test_expanded_definition_linked_to_other_database(episode, label):
    ctx, hits = episode
    ctx.database_name = "a"
    hits.extend(
        [
            _table("a", "anchor"),
            {
                "name": "Report",
                "id": "report",
                "label": label,
                "sql": READ,
                "relevant_tables": [_table("b", "facts")],
            },
        ]
    )
    assert READ in catalog.retrieve(ctx, "report")
    assert "Not in view: main.facts" in run_sql(ctx, QUERY)
    hits[:] = [_table("a", "facts")]
    catalog.retrieve(ctx, "facts")
    assert run_sql(ctx, QUERY).startswith("1 rows\nn\n3")
