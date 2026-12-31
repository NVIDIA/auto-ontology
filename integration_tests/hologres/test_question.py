# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic question against live Hologres and a local pgvector catalog."""

import json

from langchain_core.messages import AIMessage
from sqlalchemy import select

from auto_ontology.catalog.ingest import ingest_catalog
from auto_ontology.catalog.store.schemas import get_schema_tables
from auto_ontology.connectors.registry import create_connector
from auto_ontology.dal.datasources import fetch_tables_by_ids
from auto_ontology.dal.schema import catalog_database
from auto_ontology.dal.session import get_engine
from auto_ontology.infra.postgres import get_postgres_connection_string
from auto_ontology.retrieval.text_to_sql.react import loop
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
from auto_ontology.retrieval.text_to_sql.tests.react_fakes import ScriptedModel, call
from auto_ontology.semantic.visit_enter import calculate_columns_profiling
from auto_ontology.utils.retriever import Retriever
from auto_ontology.vdb import get_data_vdb
from auto_ontology.vdb.postgres import _embed_dimensions


def test_question(hg_url, sandbox, catalog, monkeypatch):
    ref = sandbox.create("TABLE", "orders", "(id int PRIMARY KEY, region text)")
    sandbox.conn.execute(f"INSERT INTO {ref} VALUES (1,'east'), (2,'west'), (3,'east')")
    baseline = sandbox.conn.execute(
        f"SELECT region, count(id) FROM {ref} GROUP BY region ORDER BY region"
    ).fetchall()
    question = "How many orders were placed in each region?"
    query = (
        f"SELECT region, COUNT(*) AS orders FROM {ref} GROUP BY region ORDER BY region"
    )
    vector = [1.0] * _embed_dimensions()
    monkeypatch.setattr(Retriever, "_embed_query", lambda self, text: vector)
    vdb = get_data_vdb()
    engine = get_engine()
    with (
        create_connector(get_postgres_connection_string()) as pg,
        create_connector(
            hg_url + "?include_query_history=false", schemas=[sandbox.name]
        ) as hg,
    ):
        assert (
            pg.dialect == hg.dialect == "postgres"
            and pg.database_name != hg.database_name
        )
        own = catalog_database.c.name == hg.database_name
        with engine.connect() as conn:
            assert conn.scalar(select(catalog_database.c.id).where(own)) is None
        table_id = None
        try:
            ingest_catalog(hg)
            table_id = get_schema_tables(hg.database_name, sandbox.name).iloc[0].id
            table = fetch_tables_by_ids([table_id])[0]
            profile = calculate_columns_profiling(table, table["columns"], hg)
            assert set(profile["region"]["sample_values"]) == {"east", "west"}
            vdb.run(
                [
                    {
                        "content": "orders by region",
                        "metadata": {
                            "label": "Table",
                            "id": table_id,
                            "database_name": hg.database_name,
                            "name": "orders",
                            "schema_name": sandbox.name,
                            "embedding": vector,
                        },
                    }
                ]
            )
            ctx = ToolContext(connectors=[pg, hg], database_name=hg.database_name)
            model = ScriptedModel(
                [
                    AIMessage(
                        content="", tool_calls=[call("retrieve", "1", query=question)]
                    ),
                    AIMessage(content="", tool_calls=[call("run_sql", "2", sql=query)]),
                    AIMessage(
                        content="",
                        tool_calls=[
                            call("submit", "3", sql=query, response="Orders by region.")
                        ],
                    ),
                ]
            )
            result = loop.run_episode(model, ctx, question)
            assert table_id in ctx.seen_tables
            assert (
                result.reason == "submitted"
                and ctx.submitted_database == hg.database_name
            )
            assert json.loads(result.submission.db_response.result[0]) == [
                {"region": region, "orders": count} for region, count in baseline
            ]
        finally:
            if table_id:
                vdb.delete_by_ids([table_id])
            with engine.begin() as conn:
                conn.execute(catalog_database.delete().where(own))
