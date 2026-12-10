# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read back a changed source through the real compiler, graph, vectors and export."""

import json
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue
from time import monotonic, sleep
from uuid import uuid4

import pandas as pd
import psycopg
import pytest
import yaml
from psycopg import sql
from sqlalchemy import select

from auto_ontology.catalog import ingest_catalog
from auto_ontology.catalog.tests import catalog_inspector as catalog
from auto_ontology.connectors.sqlite import SQLiteDatabase
from auto_ontology.dal import catalog_refreshes, schema as s
from auto_ontology.dal.attributes import merge_column_attribute
from auto_ontology.dal.column_attribute_reviews import record_column_review
from auto_ontology.dal.datasources import fetch_table_context
from auto_ontology.dal.model_interchange import fetch_export_rows
from auto_ontology.dal.semantic_reconciliation import (
    pending_semantic_refreshes,
    prepare_semantic_refresh,
)
from auto_ontology.dal.session import store, write_transaction
from auto_ontology.dal.tags import (
    TARGET_COLUMN_ATTRIBUTE,
    TARGET_TERM,
    attach_tag,
    create_tag,
)
from auto_ontology.dal.terms import upsert_table_term
from auto_ontology.infra.postgres import get_postgres_connection_string
from auto_ontology.retrieval.text_to_sql.react import catalog as react_catalog
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
from auto_ontology.retrieval.text_to_sql.react.loop import submit
from auto_ontology.semantic import compile as compiler
from auto_ontology.semantic import (
    embed,
    extension_tables,
    pipeline,
    semantic_fk,
    visit_enter,
)
from auto_ontology.semantic.constants import SQL_ATTR_SOURCE_SQL
from auto_ontology.semantic.models import (
    ColumnAttributeSpec,
    PotentialFkResult,
    PotentialFkSuggestion,
    SqlAttributeProposal,
    TableTermsResult,
    TermAttributeAssignment,
    TermProposal,
)
from auto_ontology.server import sql_utils
from auto_ontology.server.model_interchange import service as model_export
from auto_ontology.server.model_interchange.schemas import ExportRequest
from auto_ontology.server.sql_attributes import service
from auto_ontology.utils import embedding
from auto_ontology.utils.embedding import EmbedParams
from auto_ontology.utils.retriever import Retriever
from auto_ontology.vdb.postgres import PostgresVDB


def _source(path: Path, ddl: str) -> SQLiteDatabase:
    with sqlite3.connect(path) as connection:
        connection.executescript(ddl)
    return SQLiteDatabase(str(path))


def _export(source: SQLiteDatabase) -> dict:
    [database] = store().query_read(
        select(s.catalog_database.c.id).where(
            s.catalog_database.c.name == source.database_name
        )
    )
    return fetch_export_rows([database["id"]])


def _term(model: dict, name: str) -> dict:
    return next(term for term in model["terms"] if term["name"] == name)


def _yaml_column(document: str, table_name: str, column_name: str) -> dict:
    return next(
        column
        for database in yaml.safe_load(document)["data_layer"]["databases"]
        for schema in database["schemas"]
        for table in schema["tables"]
        if table["name"] == table_name
        for column in table["columns"]
        if column["name"] == column_name
    )


def _retire_during_tag_assignment(
    job: dict, *, tag_id: str, kind: str, item_id: str
) -> list[str]:
    pids: Queue[int] = Queue()

    def retire() -> list[str]:
        with write_transaction():
            store().query_write("SET LOCAL lock_timeout = '10s'")
            [backend] = store().query_read("SELECT pg_backend_pid() AS pid")
            pids.put(backend["pid"])
            return prepare_semantic_refresh(job)

    with ThreadPoolExecutor(max_workers=1) as pool:
        with write_transaction():
            assert attach_tag(
                tag_id=tag_id, kind=kind, item_id=item_id, tagged_by="reviewer"
            )
            [backend] = store().query_read("SELECT pg_backend_pid() AS pid")
            result = pool.submit(retire)
            worker_pid = pids.get(timeout=5)
            deadline = monotonic() + 5
            while monotonic() < deadline:
                [wait] = store().query_read(
                    "SELECT :tagger = ANY(pg_blocking_pids(:worker)) AS blocked",
                    {"tagger": backend["pid"], "worker": worker_pid},
                )
                if wait["blocked"]:
                    break
                assert not result.done(), "retirement finished before the tag committed"
                sleep(0.02)
            else:
                pytest.fail("retirement did not wait for the tag transaction")
        return result.result(timeout=5)


def test_refresh_preserves_a_manual_tag_committed_while_retiring_attributes(
    tmp_path: Path,
) -> None:
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set")
    name = f"tagrace_{uuid4().hex[:10]}"
    path = tmp_path / f"{name}.sqlite"
    source = _source(
        path,
        """
        CREATE TABLE customers (id INTEGER PRIMARY KEY);
        CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, buyer_id INTEGER);
        """,
    )
    database = source.database_name
    tag = create_tag(name=name)
    try:
        ingest_catalog(source)
        order = next(
            job
            for job in pending_semantic_refreshes(database)
            if job["name"] == "orders"
        )
        upsert_table_term(name, "", order["id"])

        def attribute(column: str) -> str:
            attr_id = merge_column_attribute(
                term_name=name,
                table_id=order["id"],
                source_column=column,
                attr_name=column,
                datatype="INTEGER",
            )
            assert attr_id is not None
            return attr_id

        tagged = attribute("customer_id")
        disposable = attribute("buyer_id")
        with sqlite3.connect(path) as connection:
            connection.executescript(
                """
                DROP TABLE orders;
                CREATE TABLE orders (
                    id INTEGER PRIMARY KEY,
                    customer_id INTEGER REFERENCES customers(id),
                    buyer_id INTEGER REFERENCES customers(id)
                );
                """
            )
        ingest_catalog(source)
        job = next(
            job
            for job in pending_semantic_refreshes(database)
            if job["name"] == "orders"
        )
        assert job["id"] == order["id"]
        assert _retire_during_tag_assignment(
            job, tag_id=tag["id"], kind=TARGET_COLUMN_ATTRIBUTE, item_id=tagged
        ) == [disposable]
        assert store().query_read(
            select(s.column_attribute.c.id).where(
                s.column_attribute.c.id.in_([tagged, disposable])
            )
        ) == [{"id": tagged}]
        assert store().query_read(
            select(s.tag_target.c.column_attribute_id, s.tag_target.c.tagged_by).where(
                s.tag_target.c.tag_id == tag["id"]
            )
        ) == [{"column_attribute_id": tagged, "tagged_by": "reviewer"}]
    finally:
        catalog.wipe(database)
        for table in (s.catalog_refresh, s.semantic_table_refresh):
            store().query_write(table.delete().where(table.c.database_name == database))
        store().query_write(s.tag.delete().where(s.tag.c.id == tag["id"]))
        store().query_write(
            s.column_attribute.delete().where(s.column_attribute.c.term_name == name)
        )
        store().query_write(s.term.delete().where(s.term.c.name == name))
        source.close()


def test_dropped_table_refresh_preserves_a_term_tag_committed_during_retirement(
    tmp_path: Path,
) -> None:
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set")
    name = f"termtagrace_{uuid4().hex[:10]}"
    path = tmp_path / f"{name}.sqlite"
    source = _source(
        path,
        "CREATE TABLE old_table (id INTEGER PRIMARY KEY);"
        "CREATE TABLE control (id INTEGER PRIMARY KEY);",
    )
    database = source.database_name
    tag = create_tag(name=name)
    try:
        ingest_catalog(source)
        initial = next(
            job
            for job in pending_semantic_refreshes(database)
            if job["name"] == "old_table"
        )
        curated = upsert_table_term(f"{name} tagged", "", initial["id"])
        untagged = upsert_table_term(f"{name} untagged", "", initial["id"])
        assert curated is not None and untagged is not None
        tagged_id, untagged_id = curated[0], untagged[0]
        with sqlite3.connect(path) as connection:
            connection.execute("DROP TABLE old_table")
        ingest_catalog(source)
        job = next(
            job
            for job in pending_semantic_refreshes(database)
            if job["table_id"] == initial["id"]
        )
        assert job["name"] is None
        assert set(job["previous_term_ids"]) == {tagged_id, untagged_id}

        stale = _retire_during_tag_assignment(
            job, tag_id=tag["id"], kind=TARGET_TERM, item_id=tagged_id
        )
        assert store().query_read(
            select(s.term.c.id).where(s.term.c.id.in_([tagged_id, untagged_id]))
        ) == [{"id": tagged_id}]
        assert store().query_read(
            select(s.tag_target.c.term_id, s.tag_target.c.tagged_by).where(
                s.tag_target.c.tag_id == tag["id"]
            )
        ) == [{"term_id": tagged_id, "tagged_by": "reviewer"}]
        # Neither Term still describes a live table, even if its metadata stays.
        assert set(stale) == {tagged_id, untagged_id}
    finally:
        catalog.wipe(database)
        for table in (s.catalog_refresh, s.semantic_table_refresh):
            store().query_write(table.delete().where(table.c.database_name == database))
        store().query_write(s.tag.delete().where(s.tag.c.id == tag["id"]))
        store().query_write(s.term.delete().where(s.term.c.name.startswith(name)))
        source.close()


def test_changed_compiled_tables_reconcile_and_another_source_is_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set")
    prefix = f"recon_{uuid4().hex[:10]}"
    shop = _source(
        tmp_path / f"{prefix}_shop.sqlite",
        """
        CREATE TABLE customers (id INTEGER PRIMARY KEY);
        CREATE TABLE buyers (id INTEGER PRIMARY KEY);
        CREATE TABLE notes (id INTEGER PRIMARY KEY, body TEXT);
        CREATE TABLE orders (
            id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customers(id),
            legacy TEXT, reviewed TEXT, metric INTEGER, inferred_ref INTEGER,
            obsolete TEXT, excluded TEXT
        );
        INSERT INTO customers VALUES (1);
        INSERT INTO buyers VALUES (1);
        INSERT INTO orders VALUES (1, 1, 'old', 'approved', 5, 1, 'detail', 'junk');
        INSERT INTO orders VALUES (2, 1, 'old', 'approved', 500, 1, 'detail', 'junk');
        """,
    )
    control = _source(
        tmp_path / f"{prefix}_control.sqlite",
        "CREATE TABLE region (id INTEGER PRIMARY KEY, name TEXT);",
    )
    dsn = get_postgres_connection_string()
    vdb = PostgresVDB(connection_string=dsn, collection_name=prefix, vector_size=3)
    visits: list[str] = []

    def term_name(name: str) -> str:
        return f"{prefix} {name}"

    def extract(
        table: dict, _ctx: dict, specs: list[ColumnAttributeSpec], **_kwargs: object
    ) -> TableTermsResult:
        visits.append(table["name"])
        renamed_by_model = any(spec.source_column == "amount" for spec in specs)
        return TableTermsResult(
            terms=[
                TermProposal(
                    name=term_name(table["name"]),
                    description=", ".join(spec.source_column for spec in specs),
                    attributes=[
                        TermAttributeAssignment(
                            source_column=spec.source_column,
                            display_name="Order number"
                            if renamed_by_model and spec.source_column == "id"
                            else spec.source_column,
                        )
                        for spec in specs
                        if spec.source_column != "excluded"
                        and not (renamed_by_model and spec.source_column == "obsolete")
                    ],
                )
            ]
            + (
                [
                    TermProposal(
                        name=term_name("Order detail"),
                        description="A new grouping for an existing column",
                        attributes=[
                            TermAttributeAssignment(
                                source_column="obsolete", display_name="Detail"
                            )
                        ],
                    )
                ]
                if renamed_by_model
                else [
                    TermProposal(
                        name=term_name("Retired category"),
                        description="A grouping that used to be useful",
                        attributes=[
                            TermAttributeAssignment(
                                source_column="excluded", display_name="Excluded"
                            )
                        ],
                    )
                ]
                if any(spec.source_column == "excluded" for spec in specs)
                else []
            )
        )

    def deterministic(rows: list[dict], _params: EmbedParams) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {**row, "metadata": {**row["metadata"], "embedding": [1.0, 0.0, 0.0]}}
                for row in rows
            ]
        )

    old_sql = "SELECT SUM(metric) FROM orders WHERE metric > 400"
    new_sql = "SELECT SUM(CAST(metric AS INTEGER)) FROM orders WHERE CAST(metric AS INTEGER) > 400"
    history_sql = "SELECT COUNT(reviewed) FROM orders"
    stable_sql = "SELECT COUNT(id) FROM orders"

    def generate_sql(
        table: dict, columns: list[dict], _schema: str | None, term: dict
    ) -> list:
        if table["name"] != "orders" or term["name"] != term_name("orders"):
            return []
        revised = any(column["name"] == "amount" for column in columns)
        return [
            SqlAttributeProposal(
                question="How much?",
                name=term_name(name),
                description="Generated measure",
                expression=statement,
            )
            for name, statement in (
                ("Total", new_sql if revised else old_sql),
                ("Count", stable_sql),
            )
        ]

    def suggest_fk(table: dict, ctx: dict, *_args: object) -> PotentialFkResult:
        return PotentialFkResult(
            suggestions=[PotentialFkSuggestion(column_name="inferred_ref")]
            if table["name"] == "orders"
            else [],
            not_useful_column_names=["excluded"]
            if any(col["name"] == "amount" for col in ctx["columns"])
            else [],
        )

    def hits(col: dict, _retriever: object, db: str) -> list[dict]:
        if col["name"] != "inferred_ref":
            return []
        assert db == shop.database_name
        model = _export(shop)
        return [
            {
                "metadata": {
                    "id": _term(model, term_name(name))["columns_attributes"][0]["id"],
                },
                "target": name,
            }
            for name in ("customers", "buyers")
            if catalog.column_property(shop.database_name, name, "id", "data_type")
            == "INTEGER"
        ]

    def pick(col: dict, options: list[dict], *, trace: object) -> str:
        name = "buyers" if col["data_type"].upper() == "TEXT" else "customers"
        return next(
            (hit["metadata"]["id"] for hit in options if hit["target"] == name),
            options[0]["metadata"]["id"],
        )

    monkeypatch.setattr(visit_enter, "extract_term", extract)
    monkeypatch.setattr(visit_enter, "suggest_potential_foreign_keys", suggest_fk)
    monkeypatch.setattr(visit_enter, "extract_sql_attributes", generate_sql)
    monkeypatch.setattr(sql_utils, "get_connectors", lambda: [shop, control])
    monkeypatch.setattr(service, "get_connectors", lambda: [shop, control])
    monkeypatch.setattr(model_export, "get_connectors", lambda: [shop, control])
    monkeypatch.setattr(model_export, "list_connections", lambda: [])
    monkeypatch.setattr(service, "get_semantic_vdb", lambda: vdb)
    monkeypatch.setattr(
        embedding, "embed_texts", lambda texts, *_a, **_kw: [[1, 0, 0] for _ in texts]
    )
    retriever = Retriever(vdb, EmbedParams(None, None, None))
    monkeypatch.setattr(Retriever, "_embed_query", lambda *_: [1, 0, 0])
    monkeypatch.setattr(
        react_catalog, "get_semantic_objects_retriever", lambda: retriever
    )
    monkeypatch.setattr(react_catalog, "get_data_objects_retriever", lambda: retriever)
    monkeypatch.setattr(semantic_fk, "_build_retriever", lambda _db: object())
    monkeypatch.setattr(semantic_fk, "_vector_hits", hits)
    monkeypatch.setattr(semantic_fk, "_llm_pick_hit", pick)
    monkeypatch.setattr(semantic_fk, "is_flag_enabled", lambda _flag: False)
    monkeypatch.setattr(visit_enter, "get_connectors", lambda: [shop, control])
    monkeypatch.setattr(extension_tables, "_llm_pick_parent", lambda *a: None)
    monkeypatch.setattr(compiler, "load_domain_summary", lambda _db: None)
    monkeypatch.setattr(pipeline, "load_domain_summary", lambda _db: None)
    monkeypatch.setattr(compiler, "is_flag_enabled", lambda _flag: False)
    monkeypatch.setattr(
        pipeline, "is_flag_enabled", lambda flag: flag == "table_sql_attributes_enabled"
    )
    monkeypatch.setattr(embed, "batch_embed", deterministic)
    monkeypatch.setattr(
        compiler,
        "build_semantic_embedder",
        lambda db: embed.SemanticEmbedder(db, EmbedParams(None, None, None), vdb),
    )

    def vectors(source: SQLiteDatabase) -> dict:
        return vdb.fetch_rows_for_diff(
            source.database_name, ["Term", "ColumnAttribute", "SqlAttribute"]
        )

    def retrieve_sql() -> tuple[ToolContext, str]:
        ctx = ToolContext(connectors=[shop], database_name=shop.database_name)
        return ctx, react_catalog.retrieve(ctx, term_name("Total"), ["definition"])

    def profile_orders(table_id: str) -> None:
        visit_enter.calculate_columns_profiling(
            {"id": table_id, "name": "orders", "schema_name": "main"},
            fetch_table_context(table_id)["columns"],
            shop,
            probe_distinct_values=False,
            profile_uniqueness=False,
            detect_date_formats=False,
        )

    try:
        for source in (shop, control):
            ingest_catalog(source)
            assert compiler.run_semantic_compilation(source.database_name) > 0
        order_term = _term(_export(shop), term_name("orders"))
        old_history = service.create_sql_attribute(
            name=term_name("Historical measure"),
            description="From query history",
            expression=history_sql,
            term_id=order_term["id"],
            connector=shop.database_name,
            source=SQL_ATTR_SOURCE_SQL,
        )["id"]
        before, unrelated = _export(shop), _export(control)
        before_vectors, unrelated_vectors = vectors(shop), vectors(control)
        old = _term(before, term_name("orders"))
        notes = _term(before, term_name("notes"))
        retired_term = _term(before, term_name("Retired category"))
        [excluded] = retired_term["columns_attributes"]
        old_attrs = {a["name"]: a["id"] for a in old["columns_attributes"]}
        retired = old_attrs["reviewed"]
        store().query_write(
            s.column_attribute.update()
            .where(s.column_attribute.c.id == retired)
            .values(certified=True)
        )
        record_column_review(retired)
        store().query_write(
            s.term.update()
            .where(s.term.c.id == old["id"])
            .values(description="Reviewed order meaning", description_certified=True)
        )
        edge = next(
            row for row in before["semantic_fks"] if row["method"] == "declared"
        )
        inferred = next(
            row for row in before["semantic_fks"] if row["method"] == "llm_pick"
        )
        assert inferred["column_attribute_id"] == edge["column_attribute_id"]
        old_metric = next(
            row["id"]
            for row in before["sql_attributes"]
            if row["expression"] == old_sql
        )
        stable_metric = next(
            row["id"]
            for row in before["sql_attributes"]
            if row["expression"] == stable_sql
        )
        assert old_sql in before_vectors[old_metric][0][0]
        assert old_sql in retrieve_sql()[1]
        metric_column_id = catalog.column_property(
            shop.database_name, "orders", "metric", "id"
        )
        assert (
            edge["column_attribute_id"]
            == _term(before, term_name("customers"))["columns_attributes"][0]["id"]
        )
        profile_orders(old["represents"][0])
        request = ExportRequest(databases=[before["catalog"][0]["db_id"]])
        assert (
            _yaml_column(model_export.export_model(request), "orders", "metric")[
                "sample_values_provenance"
            ]
            == "observed"
        )

        with sqlite3.connect(tmp_path / f"{prefix}_shop.sqlite") as connection:
            connection.execute("ALTER TABLE orders ADD COLUMN unused TEXT")
        ingest_catalog(shop)
        [previous] = catalog_refreshes.list_refreshes(shop.database_name, 1)
        assert previous["report"]["semantic_reconciliation"]["status"] == "pending"

        with sqlite3.connect(tmp_path / f"{prefix}_shop.sqlite") as connection:
            connection.executescript("""
                CREATE TABLE revised (
                    id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES buyers(id),
                    legacy TEXT REFERENCES customers(id), amount INTEGER,
                    metric TEXT, inferred_ref TEXT, obsolete TEXT, excluded TEXT
                );
                INSERT INTO revised
                SELECT id, customer_id, '1', 5, metric, inferred_ref, obsolete, excluded FROM orders;
                DROP TABLE orders;
                ALTER TABLE revised RENAME TO orders;
            """)
        ingest_catalog(shop)
        assert (
            catalog.column_property(shop.database_name, "orders", "metric", "id")
            == metric_column_id
        )
        [latest, superseded] = catalog_refreshes.list_refreshes(shop.database_name, 2)
        assert "semantic_baseline" not in latest
        assert superseded["report"]["semantic_reconciliation"] == {
            "status": "superseded",
            "superseded_by": latest["id"],
        }
        assert latest["report"]["semantic_reconciliation"]["status"] == "pending"
        retyped = _yaml_column(model_export.export_model(request), "orders", "metric")
        assert retyped["type"] == "TEXT"
        assert sorted(retyped["sample_values"]) == [5, 500]
        assert retyped["sample_values_provenance"] == "historical"
        report = latest["report"]["retired_generated"]
        assert set(report["sql_attributes"]) == {old_metric, old_history}
        assert report["inferred_relationships"] == [
            {
                "column_id": inferred["column_id"],
                "attribute_id": inferred["column_attribute_id"],
            }
        ]
        intermediate = _export(shop)
        assert {row["id"] for row in intermediate["sql_attributes"]} == {stable_metric}
        assert old_sql not in retrieve_sql()[1]  # The stale vector still exists.
        assert not any(
            row["method"] == "llm_pick" for row in intermediate["semantic_fks"]
        )
        jobs = pending_semantic_refreshes(shop.database_name)
        assert {job["name"] for job in jobs} == {"orders", "customers", "buyers"}
        assert {job["name"]: job["id"] for job in jobs}["orders"] == old["represents"][
            0
        ]

        def no_result(table: dict, *args: object, **kwargs: object) -> TableTermsResult:
            if table["name"] == "orders":
                return TableTermsResult(terms=[], fallback_reason="model unavailable")
            return extract(table, *args, **kwargs)

        with monkeypatch.context() as inject:
            inject.setattr(visit_enter, "extract_term", no_result)
            with pytest.raises(pipeline.TableCompilationError, match="main.orders"):
                compiler.run_semantic_compilation(shop.database_name)
        assert (
            _term(_export(shop), term_name("Retired category"))["id"]
            == retired_term["id"]
        )
        assert {retired_term["id"], excluded["id"], old_attrs["obsolete"]} <= vectors(
            shop
        ).keys()

        real_replace = embed.SemanticEmbedder.replace_term

        def fail_orders(
            self: embed.SemanticEmbedder, term: dict, attrs: list[dict]
        ) -> None:
            if term["name"] == term_name("orders"):
                raise RuntimeError("Injected embedding failure")
            real_replace(self, term, attrs)

        with monkeypatch.context() as inject:
            inject.setattr(embed.SemanticEmbedder, "replace_term", fail_orders)
            with pytest.raises(pipeline.TableCompilationError):
                compiler.run_semantic_compilation(shop.database_name)
        assert pending_semantic_refreshes(shop.database_name)
        [failed] = catalog_refreshes.list_refreshes(shop.database_name, 1)
        assert failed["id"] == latest["id"]
        assert failed["report"]["semantic_reconciliation"]["status"] == "failed"

        real_embed_sql = service._embed_sql_attribute

        def fail_sql(
            params: EmbedParams, index: PostgresVDB, attr_id: str, db: str
        ) -> None:
            assert new_sql in [
                row["expression"] for row in _export(shop)["sql_attributes"]
            ]
            raise RuntimeError("Injected SQL embedding failure")

        with monkeypatch.context() as inject:
            # The failure occurs after the replacement row has been written.
            inject.setattr(service, "_embed_sql_attribute", fail_sql)
            with pytest.raises(pipeline.TableCompilationError):
                compiler.run_semantic_compilation(shop.database_name)
        assert service._embed_sql_attribute is real_embed_sql
        assert pending_semantic_refreshes(shop.database_name)
        assert {row["id"] for row in _export(shop)["sql_attributes"]} == {stable_metric}

        visits.clear()
        assert compiler.run_semantic_compilation(shop.database_name) == 3
        assert sorted(visits) == ["buyers", "customers", "orders"]
        assert pending_semantic_refreshes(shop.database_name) == []
        after = _export(shop)
        [completed] = catalog_refreshes.list_refreshes(shop.database_name, 1)
        receipt = completed["report"]["semantic_reconciliation"]
        assert completed["id"] == latest["id"] and receipt["status"] == "completed"
        assert catalog_refreshes.pending_semantic_report(shop.database_name) is None
        new = _term(after, term_name("orders"))
        assert new["id"] == old["id"] and new["represents"] == old["represents"]
        assert new["description"] == "Reviewed order meaning"
        attrs = {a["name"]: a for a in new["columns_attributes"]}
        assert set(attrs) == {"id", "amount", "metric"}
        [detail] = _term(after, term_name("Order detail"))["columns_attributes"]
        assert detail["name"] == "Detail"
        assert detail["column_id"] == catalog.column_property(
            shop.database_name, "orders", "obsolete", "id"
        )
        assert retired_term["id"] not in {term["id"] for term in after["terms"]}
        assert catalog.column_property(
            shop.database_name, "orders", "excluded", "is_not_useful"
        )
        assert attrs["id"]["id"] == old_attrs["id"]
        assert attrs["amount"]["column_id"] == catalog.column_property(
            shop.database_name, "orders", "amount", "id"
        )
        assert {
            item["column_id"]: item["column_attribute_id"]
            for item in after["semantic_fks"]
        } == {
            edge["column_id"]: _term(after, term_name("buyers"))["columns_attributes"][
                0
            ]["id"],
            catalog.column_property(
                shop.database_name, "orders", "legacy", "id"
            ): _term(after, term_name("customers"))["columns_attributes"][0]["id"],
            inferred["column_id"]: _term(after, term_name("buyers"))[
                "columns_attributes"
            ][0]["id"],
        }
        assert (
            next(
                row
                for row in after["semantic_fks"]
                if row["column_id"] == inferred["column_id"]
            )["method"]
            == "llm_pick"
        )
        assert store().query_read(
            select(s.column_attribute_review.c.incompatible).where(
                s.column_attribute_review.c.attribute_id == retired
            )
        ) == [{"incompatible": True}]
        after_vectors = vectors(shop)
        assert not {
            old_attrs["legacy"],
            old_attrs["obsolete"],
            retired_term["id"],
            excluded["id"],
            retired,
            old_metric,
            old_history,
        }.intersection(after_vectors)
        revised_metrics = {
            row["expression"]: row["id"] for row in after["sql_attributes"]
        }
        assert set(revised_metrics) == {new_sql, stable_sql}
        assert revised_metrics[stable_sql] == stable_metric
        assert after_vectors[stable_metric] == before_vectors[stable_metric]
        assert new_sql in after_vectors[revised_metrics[new_sql]][0][0]
        assert receipt["objects"]["sql_attributes"]["created"] == [
            {"id": revised_metrics[new_sql]}
        ]
        assert receipt["objects"]["sql_attributes"]["retained"] == [
            {"id": stable_metric}
        ]
        assert {
            row["id"] for row in receipt["objects"]["sql_attributes"]["removed"]
        } == {
            old_metric,
            old_history,
        }
        assert {"id": attrs["metric"]["id"]} in receipt["objects"]["column_attributes"][
            "updated"
        ]
        assert {
            "id": retired,
            "kind": "column_attributes",
            "reason": "incompatible_review",
        } in receipt["unresolved"]
        assert {
            "id": old_history,
            "kind": "sql_attributes",
            "reason": "no_replacement",
        } in receipt["unresolved"]
        assert shop.execute(old_sql).iloc[0, 0] == 505
        ctx, view = retrieve_sql()
        assert new_sql in view and old_sql not in view
        message, answer = submit(ctx, new_sql)
        assert answer is not None and answer.db_response is not None, message
        assert list(json.loads(answer.db_response.result[0])[0].values()) == [500]
        assert (
            len(after_vectors[new["id"]])
            == len(after_vectors[attrs["amount"]["id"]])
            == 1
        )
        assert "Reviewed order meaning" in after_vectors[new["id"]][0][0]
        assert _term(after, term_name("notes")) == notes
        assert after_vectors[notes["id"]] == before_vectors[notes["id"]]
        assert _export(control) == unrelated and vectors(control) == unrelated_vectors

        profile_orders(old["represents"][0])
        assert (
            _yaml_column(model_export.export_model(request), "orders", "amount")[
                "sample_values_provenance"
            ]
            == "observed"
        )
        with sqlite3.connect(tmp_path / f"{prefix}_shop.sqlite") as connection:
            connection.execute("UPDATE orders SET amount = 50")
        ingest_catalog(shop)
        assert compiler.run_semantic_compilation(shop.database_name) == 0
        assert vectors(shop) == after_vectors
        exported = _yaml_column(model_export.export_model(request), "orders", "amount")
        assert shop.execute("SELECT DISTINCT amount FROM orders").iloc[0, 0] == 50
        assert (exported["sample_values"], exported["sample_values_provenance"]) == (
            [5],
            "historical",
        )
        ossie_input = model_export._ossie_source(model_export._export_document(request))
        ossie_column = _yaml_column(ossie_input, "orders", "amount")
        assert ossie_column["sample_values"] == []
        assert "sample_values_provenance" not in ossie_column
        profile_orders(old["represents"][0])
        refreshed = _yaml_column(model_export.export_model(request), "orders", "amount")
        assert (refreshed["sample_values"], refreshed["sample_values_provenance"]) == (
            [50],
            "observed",
        )

        buyer_id = catalog.column_property(shop.database_name, "buyers", "id", "id")
        with sqlite3.connect(tmp_path / f"{prefix}_shop.sqlite") as connection:
            connection.executescript("""
                CREATE TABLE revised_buyers (id TEXT PRIMARY KEY);
                INSERT INTO revised_buyers SELECT id FROM buyers;
                DROP TABLE buyers;
                ALTER TABLE revised_buyers RENAME TO buyers;
            """)
        ingest_catalog(shop)
        assert (
            catalog.column_property(shop.database_name, "buyers", "id", "id")
            == buyer_id
        )
        assert {
            job["name"] for job in pending_semantic_refreshes(shop.database_name)
        } == {
            "buyers",
            "orders",
        }
        assert compiler.run_semantic_compilation(shop.database_name) == 2
        third = _export(shop)
        assert (
            next(
                row["column_attribute_id"]
                for row in third["semantic_fks"]
                if row["column_id"] == inferred["column_id"]
                and row["method"] == "llm_pick"
            )
            == _term(third, term_name("customers"))["columns_attributes"][0]["id"]
        )
        assert third["sql_attributes"] == after["sql_attributes"]

        with sqlite3.connect(tmp_path / f"{prefix}_shop.sqlite") as connection:
            connection.execute("DROP TABLE notes")
        ingest_catalog(shop)
        [dropped] = pending_semantic_refreshes(shop.database_name)
        assert dropped["name"] is None and dropped["fingerprint"] is None
        assert compiler.run_semantic_compilation(shop.database_name) == 0
        assert notes["id"] not in vectors(shop)
        assert notes["id"] not in {term["id"] for term in _export(shop)["terms"]}
        [drop_report] = catalog_refreshes.list_refreshes(shop.database_name, 1)
        assert drop_report["report"]["semantic_reconciliation"]["objects"]["terms"][
            "removed"
        ] == [{"id": notes["id"]}]
    finally:
        for source in (shop, control):
            catalog.wipe(source.database_name)
            store().query_write(
                s.catalog_refresh.delete().where(
                    s.catalog_refresh.c.database_name == source.database_name
                )
            )
            store().query_write(
                s.semantic_table_refresh.delete().where(
                    s.semantic_table_refresh.c.database_name == source.database_name
                )
            )
            source.close()
        names = select(s.term.c.id).where(s.term.c.name.startswith(prefix))
        store().query_write(
            s.sql_attribute.delete().where(s.sql_attribute.c.name.startswith(prefix))
        )
        store().query_write(
            s.column_attribute.delete().where(
                s.column_attribute.c.id.in_(
                    select(s.column_attribute__term.c.attribute_id).where(
                        s.column_attribute__term.c.term_id.in_(names)
                    )
                )
            )
        )
        store().query_write(s.term.delete().where(s.term.c.name.startswith(prefix)))
        vdb.close()
        with psycopg.connect(dsn) as connection:
            connection.execute(
                sql.SQL("DROP TABLE IF EXISTS {}").format(sql.Identifier(prefix))
            )
