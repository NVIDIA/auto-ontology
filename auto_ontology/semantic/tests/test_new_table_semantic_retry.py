# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A first visit can fail after a Term exists, so a retry needs its queue row."""

import os
import sqlite3
from pathlib import Path
from uuid import uuid4

import pandas as pd
import psycopg
import pytest
from psycopg import sql
from sqlalchemy import select

from auto_ontology.catalog import ingest_catalog
from auto_ontology.catalog.tests import catalog_inspector as catalog
from auto_ontology.connectors.sqlite import SQLiteDatabase
from auto_ontology.dal import catalog_refreshes, schema as s
from auto_ontology.dal.attributes import fetch_semantic_fk_ends
from auto_ontology.dal.datasources import fetch_all_tables_without_term
from auto_ontology.dal.semantic_reconciliation import pending_semantic_refreshes
from auto_ontology.dal.session import store
from auto_ontology.dal.tags import TARGET_COLUMN_ATTRIBUTE, attach_tag, create_tag
from auto_ontology.dal.terms import fetch_terms_and_attributes_for_table
from auto_ontology.infra.postgres import get_postgres_connection_string
from auto_ontology.semantic import compile as compiler
from auto_ontology.semantic import (
    embed,
    extension_tables,
    pipeline,
    semantic_fk,
    unmatched_fks,
    visit_enter,
)
from auto_ontology.semantic.models import (
    ColumnAttributeSpec,
    PotentialFkResult,
    PotentialFkSuggestion,
    TableTermsResult,
    TermAttributeAssignment,
    TermProposal,
)
from auto_ontology.utils.embedding import EmbedParams
from auto_ontology.vdb.postgres import PostgresVDB


@pytest.mark.parametrize(
    ("initial", "fallback"),
    [(True, False), (False, False), (True, True)],
    ids=["initial-catalog", "added-table", "initial-placeholder"],
)
def test_new_table_retries_after_term_persistence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    initial: bool,
    fallback: bool,
) -> None:
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set")
    prefix = f"newretry_{uuid4().hex[:10]}"
    path = tmp_path / f"{prefix}.sqlite"
    first_table = "new_table" if initial else "already_compiled"
    control_sql = (
        "CREATE TABLE new_control ("
        "id INTEGER PRIMARY KEY, new_table_ref INTEGER, "
        "declared_ref INTEGER REFERENCES new_table(id))"
    )
    with sqlite3.connect(path) as connection:
        connection.execute(f"CREATE TABLE {first_table} (id INTEGER PRIMARY KEY)")
        if initial:
            connection.execute(control_sql)
    source = SQLiteDatabase(str(path))
    database = source.database_name
    dsn = get_postgres_connection_string()
    vdb = PostgresVDB(connection_string=dsn, collection_name=prefix, vector_size=3)
    visits: list[str] = []
    searched: list[str] = []
    wrong_target: str | None = None

    def extract(
        table: dict, _ctx: dict, specs: list[ColumnAttributeSpec], **_kwargs: object
    ) -> TableTermsResult:
        visits.append(table["name"])
        return TableTermsResult(
            terms=[
                TermProposal(
                    name=f"{prefix} {table['name']}",
                    description="One row",
                    attributes=[
                        TermAttributeAssignment(
                            source_column=spec.source_column, display_name=spec.name
                        )
                        for spec in specs
                    ],
                )
            ],
            fallback_reason="model unavailable" if fallback else None,
        )

    def deterministic(rows: list[dict], _params: EmbedParams) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {**row, "metadata": {**row["metadata"], "embedding": [1.0, 0.0, 0.0]}}
                for row in rows
            ]
        )

    def suggest_fk(table: dict, *_args: object) -> PotentialFkResult:
        return PotentialFkResult(
            suggestions=[PotentialFkSuggestion(column_name="new_table_ref")]
            if table["name"] == "new_control"
            else []
        )

    def resolve(col: dict, *_args: object, **_kwargs: object) -> str | None:
        searched.append(col["name"])
        _, [target] = fetch_terms_and_attributes_for_table(job["id"])
        vectors = vdb.fetch_rows_for_diff(database, ["ColumnAttribute"])
        return target["id"] if target["id"] in vectors else wrong_target

    def control_edges() -> dict[str, str]:
        return {
            row["source_column_name"]: row["target_table_name"]
            for row in fetch_semantic_fk_ends(database)
            if row["source_table_name"] == "new_control"
        }

    monkeypatch.setattr(visit_enter, "extract_term", extract)
    monkeypatch.setattr(visit_enter, "suggest_potential_foreign_keys", suggest_fk)
    monkeypatch.setattr(visit_enter, "get_connectors", lambda: [source])
    monkeypatch.setattr(embed, "batch_embed", deterministic)
    monkeypatch.setattr(extension_tables, "_llm_pick_parent", lambda *_: None)
    monkeypatch.setattr(semantic_fk, "_build_retriever", lambda _db: object())
    monkeypatch.setattr(semantic_fk, "_resolve_via_vdb", resolve)
    monkeypatch.setattr(semantic_fk, "is_flag_enabled", lambda _flag: False)
    monkeypatch.setattr(
        compiler,
        "build_semantic_embedder",
        lambda db: embed.SemanticEmbedder(db, EmbedParams(None, None, None), vdb),
    )
    for module in (compiler, pipeline):
        monkeypatch.setattr(module, "is_flag_enabled", lambda _flag: False)
        monkeypatch.setattr(module, "load_domain_summary", lambda _db: None)
    monkeypatch.setattr(unmatched_fks, "is_flag_enabled", lambda _flag: False)

    try:
        ingest_catalog(source)
        if not initial:
            [existing_job] = pending_semantic_refreshes(database)
            assert compiler.run_semantic_compilation(database) == 1
            _, [existing_attribute] = fetch_terms_and_attributes_for_table(
                existing_job["id"]
            )
            wrong_target = existing_attribute["id"]
            visits.clear()
            with sqlite3.connect(path) as connection:
                connection.execute("CREATE TABLE new_table (id INTEGER PRIMARY KEY)")
                connection.execute(control_sql)
            ingest_catalog(source)

        jobs = {row["name"]: row for row in pending_semantic_refreshes(database)}
        assert set(jobs) == {"new_table", "new_control"}
        job = jobs["new_table"]
        assert job["fingerprint"] and not job["previous_term_ids"]
        [pending] = catalog_refreshes.list_refreshes(database, 1)

        failed_after_commit = False

        def incomplete_vectors(rows: list[dict], params: EmbedParams) -> pd.DataFrame:
            nonlocal failed_after_commit
            term = rows[0]["metadata"]
            if term["name"] != f"{prefix} new_table":
                return deterministic(rows, params)
            [written], [attribute] = fetch_terms_and_attributes_for_table(job["id"])
            assert written["id"] == term["id"] and attribute["source_column"] == "id"
            assert len(rows) == 2
            failed_after_commit = True
            return deterministic(rows[:1], params)

        with monkeypatch.context() as fail:
            fail.setattr(embed, "batch_embed", incomplete_vectors)
            assert compiler.run_semantic_compilation(database) == 2
        assert failed_after_commit
        assert control_edges() == {"declared_ref": "new_table"}
        assert sorted(visits) == ["new_control", "new_table"]
        assert not fetch_all_tables_without_term(database)
        assert [row["id"] for row in pending_semantic_refreshes(database)] == [
            job["id"]
        ]
        [partial] = catalog_refreshes.list_refreshes(database, 1)
        assert partial["id"] == pending["id"]
        assert partial["report"]["semantic_reconciliation"] == {
            "status": "pending",
            "table_ids": [job["id"]],
            "pending_embedding_tables": ["main.new_table"],
        }
        [term_before], [attr_before] = fetch_terms_and_attributes_for_table(job["id"])
        vectors = vdb.fetch_rows_for_diff(database, ["Term", "ColumnAttribute"])
        assert term_before["id"] not in vectors and attr_before["id"] not in vectors
        [control_term], [control_attr] = fetch_terms_and_attributes_for_table(
            jobs["new_control"]["id"]
        )
        assert control_attr["source_column"] == "id"
        assert not searched
        assert {control_term["id"], control_attr["id"]} <= vectors.keys()

        assert compiler.run_semantic_compilation(database) == 1
        assert visits[2:] == ["new_table"]
        assert searched == ["new_table_ref"]
        assert control_edges() == {
            "declared_ref": "new_table",
            "new_table_ref": "new_table",
        }
        [term], [attr] = fetch_terms_and_attributes_for_table(job["id"])
        assert term["id"] == term_before["id"] and attr["id"] == attr_before["id"]
        assert term["generation_status"] == ("fallback" if fallback else "generated")
        vectors = vdb.fetch_rows_for_diff(database, ["Term", "ColumnAttribute"])
        assert len(vectors[term["id"]]) == len(vectors[attr["id"]]) == 1
        assert not pending_semantic_refreshes(database)
        [completed] = catalog_refreshes.list_refreshes(database, 1)
        assert completed["id"] == pending["id"]
        assert completed["report"]["semantic_reconciliation"]["status"] == "completed"
        assert compiler.run_semantic_compilation(database) == 0
    finally:
        catalog.wipe(database)
        for table in (s.catalog_refresh, s.semantic_table_refresh):
            store().query_write(table.delete().where(table.c.database_name == database))
        store().query_write(
            s.column_attribute.delete().where(
                s.column_attribute.c.term_name.startswith(prefix)
            )
        )
        store().query_write(s.term.delete().where(s.term.c.name.startswith(prefix)))
        source.close()
        vdb.close()
        with psycopg.connect(dsn) as connection:
            connection.execute(
                sql.SQL("DROP TABLE IF EXISTS {}").format(sql.Identifier(prefix))
            )


@pytest.mark.parametrize("target_mode", ["one-fk", "two-fks", "attached-late"])
def test_retained_attributes_allow_declared_fks_after_target_retry_and_rebuild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target_mode: str
) -> None:
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set")
    prefix = f"retryfk_{uuid4().hex[:10]}"
    path = tmp_path / f"{prefix}.sqlite"
    with sqlite3.connect(path) as connection:
        for name in ("waiting_source", "ready_source"):
            connection.execute(
                f"CREATE TABLE {name} (id INTEGER PRIMARY KEY, ref INTEGER)"
            )
    source = SQLiteDatabase(str(path))
    database = source.database_name
    dsn = get_postgres_connection_string()
    vdb = PostgresVDB(connection_string=dsn, collection_name=prefix, vector_size=3)
    tag = create_tag(name=prefix)
    retrying_target = False
    rebuilding_target = False
    multiple_targets = target_mode == "two-fks"
    attached_late = target_mode == "attached-late"
    visits: list[str] = []

    def extract(
        table: dict, _ctx: dict, specs: list[ColumnAttributeSpec], **_kwargs: object
    ) -> TableTermsResult:
        visits.append(table["name"])

        def proposal(name: str, columns: list[ColumnAttributeSpec]) -> TermProposal:
            return TermProposal(
                name=f"{prefix} {name}",
                description="One row",
                attributes=[
                    TermAttributeAssignment(
                        source_column=spec.source_column, display_name=spec.name
                    )
                    for spec in columns
                ],
            )

        if rebuilding_target and table["name"] == "new_target":
            # Replace the target key's attribute by assigning it to a new Term.
            return TableTermsResult(
                terms=[
                    proposal(
                        "new_target",
                        [spec for spec in specs if spec.source_column != "id"],
                    ),
                    proposal(
                        "new_target_key",
                        [spec for spec in specs if spec.source_column == "id"],
                    ),
                ]
            )
        return TableTermsResult(
            terms=[
                proposal(
                    table["name"],
                    [
                        spec
                        for spec in specs
                        if spec.source_column != "late_key" or retrying_target
                    ],
                )
            ]
        )

    def embed_rows(rows: list[dict], _params: EmbedParams) -> pd.DataFrame:
        if (
            rows[0]["metadata"]["name"] == f"{prefix} new_target"
            and not retrying_target
        ):
            rows = rows[:1]  # The Term exists, but its first vector set is incomplete.
        return pd.DataFrame(
            [
                {**row, "metadata": {**row["metadata"], "embedding": [1.0, 0.0, 0.0]}}
                for row in rows
            ]
        )

    def declared_edges() -> set[tuple[str, str]]:
        return {
            (row["source_table_name"], row["target_column_name"])
            for row in fetch_semantic_fk_ends(database)
        }

    monkeypatch.setattr(visit_enter, "extract_term", extract)
    monkeypatch.setattr(
        visit_enter,
        "suggest_potential_foreign_keys",
        lambda table, *_: PotentialFkResult(
            not_useful_column_names=["id"] if table["name"] == "ignored_target" else []
        ),
    )
    monkeypatch.setattr(semantic_fk, "_build_retriever", lambda _db: None)
    monkeypatch.setattr(visit_enter, "get_connectors", lambda: [source])
    monkeypatch.setattr(extension_tables, "_llm_pick_parent", lambda *_: None)
    monkeypatch.setattr(embed, "batch_embed", embed_rows)
    monkeypatch.setattr(
        compiler,
        "build_semantic_embedder",
        lambda db: embed.SemanticEmbedder(db, EmbedParams(None, None, None), vdb),
    )
    for module in (compiler, pipeline):
        monkeypatch.setattr(module, "is_flag_enabled", lambda _flag: False)
        monkeypatch.setattr(module, "load_domain_summary", lambda _db: None)
    monkeypatch.setattr(unmatched_fks, "is_flag_enabled", lambda _flag: False)

    try:
        ingest_catalog(source)
        original = {
            job["name"]: job["id"] for job in pending_semantic_refreshes(database)
        }
        assert compiler.run_semantic_compilation(database) == 2
        tagged = set()
        for table_id in original.values():
            _, attrs = fetch_terms_and_attributes_for_table(table_id)
            attr = next(row for row in attrs if row["source_column"] == "ref")
            assert attach_tag(
                tag_id=tag["id"],
                kind=TARGET_COLUMN_ATTRIBUTE,
                item_id=attr["id"],
                tagged_by="reviewer",
            )
            tagged.add(attr["id"])

        before_retry = {("ready_source", "id")}
        second_fk = ""
        late_target_fk = ""
        with sqlite3.connect(path) as connection:
            if multiple_targets:
                connection.execute(
                    "CREATE TABLE ready_target (stable_key INTEGER PRIMARY KEY)"
                )
                second_fk = ", FOREIGN KEY(ref) REFERENCES ready_target(stable_key)"
                before_retry.add(("waiting_source", "stable_key"))
            if attached_late:
                connection.execute(
                    "CREATE TABLE ignored_target (id INTEGER PRIMARY KEY, label TEXT)"
                )
                late_target_fk = " REFERENCES ignored_target(id)"
            connection.executescript(
                f"""
                CREATE TABLE new_target (
                    id INTEGER PRIMARY KEY, late_key INTEGER UNIQUE{late_target_fk}
                );
                DROP TABLE waiting_source;
                CREATE TABLE waiting_source (
                    id INTEGER PRIMARY KEY, ref INTEGER REFERENCES new_target(late_key)
                    {second_fk}
                );
                DROP TABLE ready_source;
                CREATE TABLE ready_source (
                    id INTEGER PRIMARY KEY, ref INTEGER REFERENCES new_target(id)
                );
                """
            )
        ingest_catalog(source)
        jobs = {job["name"]: job for job in pending_semantic_refreshes(database)}
        for name, table_id in original.items():
            assert jobs[name]["id"] == table_id and jobs[name]["previous_term_ids"]
        assert compiler.run_semantic_compilation(database) == (
            4 if multiple_targets or attached_late else 3
        )
        assert declared_edges() == before_retry
        assert {job["name"] for job in pending_semantic_refreshes(database)} == {
            "new_target",
            "waiting_source",
        }
        [receipt] = catalog_refreshes.list_refreshes(database, 1)
        assert receipt["report"]["semantic_reconciliation"] == {
            "status": "pending",
            "table_ids": sorted([jobs["new_target"]["id"], original["waiting_source"]]),
            "pending_embedding_tables": ["main.new_target"],
        }

        visits.clear()
        retrying_target = True
        assert compiler.run_semantic_compilation(database) == 2
        assert sorted(visits) == ["new_target", "waiting_source"]
        if attached_late:
            _, attrs = fetch_terms_and_attributes_for_table(jobs["new_target"]["id"])
            assert "late_key" in {attr["source_column"] for attr in attrs}
        assert declared_edges() == before_retry | {("waiting_source", "late_key")}
        assert not pending_semantic_refreshes(database)
        [completed] = catalog_refreshes.list_refreshes(database, 1)
        assert completed["report"]["semantic_reconciliation"]["status"] == "completed"
        if attached_late:
            return  # This case exercises the target created by unmatched attachment.

        before = {
            (edge["source_table_name"], edge["target_column_name"]): edge[
                "target_attribute_id"
            ]
            for edge in fetch_semantic_fk_ends(database)
        }
        with sqlite3.connect(path) as connection:
            connection.execute("ALTER TABLE new_target ADD COLUMN note TEXT")
        ingest_catalog(source)
        [job] = pending_semantic_refreshes(database)
        assert job["name"] == "new_target" and job["previous_term_ids"]
        visits.clear()
        rebuilding_target = True
        assert compiler.run_semantic_compilation(database) == 1
        assert visits == ["new_target"]
        _, target_attributes = fetch_terms_and_attributes_for_table(job["id"])
        replacement = next(
            attr["id"] for attr in target_attributes if attr["source_column"] == "id"
        )
        ready_edge = ("ready_source", "id")
        assert replacement != before[ready_edge]
        assert not store().query_read(
            select(s.column_attribute.c.id).where(
                s.column_attribute.c.id == before[ready_edge]
            )
        )
        assert {
            (edge["source_table_name"], edge["target_column_name"]): edge[
                "target_attribute_id"
            ]
            for edge in fetch_semantic_fk_ends(database)
        } == {**before, ready_edge: replacement}
        assert not pending_semantic_refreshes(database)
        assert {
            row["column_attribute_id"]
            for row in store().query_read(
                select(s.tag_target.c.column_attribute_id).where(
                    s.tag_target.c.tag_id == tag["id"]
                )
            )
        } == tagged
    finally:
        catalog.wipe(database)
        for table in (s.catalog_refresh, s.semantic_table_refresh):
            store().query_write(table.delete().where(table.c.database_name == database))
        store().query_write(s.tag.delete().where(s.tag.c.id == tag["id"]))
        store().query_write(
            s.column_attribute.delete().where(
                s.column_attribute.c.term_name.startswith(prefix)
            )
        )
        store().query_write(s.term.delete().where(s.term.c.name.startswith(prefix)))
        source.close()
        vdb.close()
        with psycopg.connect(dsn) as connection:
            connection.execute(
                sql.SQL("DROP TABLE IF EXISTS {}").format(sql.Identifier(prefix))
            )
