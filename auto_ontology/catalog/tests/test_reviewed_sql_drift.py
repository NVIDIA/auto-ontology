# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""D1 through real source connectors, catalog, pgvector, export and ReAct.

The small fixtures run without benchmark downloads. Set AO_D1_FIXTURES to a
directory with Mini-Dev's ``california_schools.sqlite``, ``superhero.sqlite``
and ``mini_dev_sqlite.json``, plus ``Sales.Orders.csv`` from Eval
5dac6d7ec63a0e679e87459bb66087a36182b610, to run the official data too.
For the full WWI schema, set AO_D1_WWI_TEMPLATE to the database seeded by
Eval's ``seed_wwi.py`` on the same disposable Postgres instance. The official
case clones that database instead of reading the CSV; the seed is not modified.
"""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from uuid import uuid4

import psycopg
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from psycopg import sql as pgsql
from sqlalchemy import select
from sqlalchemy.exc import DataError

from auto_ontology.catalog import ingest, ingest_catalog
from auto_ontology.catalog.tests import catalog_inspector as catalog
from auto_ontology.connectors.base import SQLDatabase
from auto_ontology.connectors.registry import create_connector
from auto_ontology.connectors.sqlite import SQLiteDatabase
from auto_ontology.dal import catalog_refreshes, reset, sql_attribute_baselines
from auto_ontology.dal import schema as s
from auto_ontology.dal.datasources import fetch_all_tables_without_term
from auto_ontology.dal.model_interchange import fetch_export_rows
from auto_ontology.dal.session import store, write_transaction
from auto_ontology.dal.sql_attribute_reviews import incompatible_reviewed_sql
from auto_ontology.dal.sql_attributes import (
    SqlAttributeNameConflict,
    fetch_sql_attribute_docs,
    find_attr_by_name,
    get_full_sql_attribute_by_id,
)
from auto_ontology.infra.postgres import get_postgres_connection_string
from auto_ontology.infra.refresh_fence import RefreshLockLost
from auto_ontology.retrieval.text_to_sql.react import catalog as react_catalog
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
from auto_ontology.retrieval.text_to_sql.react.loop import submit
from auto_ontology.semantic.constants import SQL_ATTR_SOURCE_SQL
from auto_ontology.server import sql_utils
from auto_ontology.server.sql_attributes import service
from auto_ontology.server.sql_attributes.router import router as sql_attributes_router
from auto_ontology.utils import embedding
from auto_ontology.utils.retriever import Retriever
from auto_ontology.vdb.postgres import PostgresVDB

# Opt-in at collection rather than a skip: CI fails a run with unexpected skips.
_DATASETS = [pytest.param(None, id="small")]
if _OFFICIAL := os.environ.get("AO_D1_FIXTURES"):
    _DATASETS.append(pytest.param(Path(_OFFICIAL), id="official"))


@pytest.fixture(params=_DATASETS)
def datasets(request: pytest.FixtureRequest) -> Path | None:
    return request.param


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> Iterator[ReviewWorld]:
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set")
    try:
        store().query_read(select(s.sql_attribute_review.c.attribute_id).limit(1))
    except Exception as exc:
        pytest.skip(f"Catalog migration unavailable: {exc}")
    w = ReviewWorld(get_postgres_connection_string())
    retriever = Retriever(w.vdb, embedding.get_embed_params())
    monkeypatch.setattr(service, "get_connectors", lambda: w.sources)
    monkeypatch.setattr(sql_utils, "get_connectors", lambda: w.sources)
    monkeypatch.setattr(service, "get_semantic_vdb", lambda: w.vdb)
    monkeypatch.setattr(
        embedding, "embed_texts", lambda texts, *_a, **_kw: [[1, 0, 0] for _ in texts]
    )
    monkeypatch.setattr(Retriever, "_embed_query", lambda _self, _text: [1, 0, 0])
    monkeypatch.setattr(
        react_catalog, "get_semantic_objects_retriever", lambda: retriever
    )
    monkeypatch.setattr(react_catalog, "get_data_objects_retriever", lambda: retriever)
    yield w
    for name in w.names:
        store().query_write(
            s.sql_attribute.delete().where(s.sql_attribute.c.name == name)
        )
        store().query_write(s.term.delete().where(s.term.c.name == name))
    for source in w.sources:
        store().query_write(
            s.catalog_refresh.delete().where(
                s.catalog_refresh.c.database_name == source.database_name
            )
        )
        store().query_write(
            s.catalog_refresh_checkpoint.delete().where(
                s.catalog_refresh_checkpoint.c.database_name == source.database_name
            )
        )
        catalog.wipe(source.database_name)
        source.close()
    w.vdb.close()
    with psycopg.connect(w.dsn) as pg:
        pg.execute(
            pgsql.SQL("DROP TABLE IF EXISTS {}").format(
                pgsql.Identifier(w.vdb.collection_name)
            )
        )


class ReviewWorld:
    def __init__(self, dsn: str) -> None:
        self.dsn = dsn
        self.prefix = f"d1_{uuid4().hex[:10]}"
        self.vdb = PostgresVDB(
            connection_string=dsn, collection_name=self.prefix, vector_size=3
        )
        self.sources: list[SQLDatabase] = []
        self.names: list[str] = []

    def create(
        self, source: SQLDatabase, table: str, label: str, expression: str
    ) -> str:
        name = f"{self.prefix} {label}"
        self.names.append(name)
        term_id = store().query_write(
            s.term.insert().values(name=name).returning(s.term.c.id)
        )[0]["id"]
        table_id = catalog._pg(
            "SELECT t.id FROM catalog_table t JOIN catalog_schema s ON s.id=t.schema_id "
            "JOIN catalog_database d ON d.id=s.database_id WHERE d.name=:db AND t.name=:table",
            db=source.database_name,
            table=table,
        )[0]["id"]
        store().query_write(
            s.table__term.insert().values(table_id=table_id, term_id=term_id)
        )
        row = service.create_sql_attribute(
            name=name,
            description="",
            expression=expression,
            term_id=term_id,
            connector=source.database_name,
        )
        return row["id"]

    def repair(self, source: SQLDatabase, attr_id: str, expression: str) -> None:
        old = get_full_sql_attribute_by_id(attr_id)
        assert old is not None
        row = service.update_sql_attribute(
            attr_id=attr_id,
            expression=expression,
            name=old["name"],
            term_id=old["term_id"],
            connector=source.database_name,
        )
        assert row is not None and row["id"] == attr_id
        assert not row["certified"] and row["review_status"] == "pending"
        assert _status(attr_id) == "pending"
        self.approve(attr_id)

    def approve(self, attr_id: str) -> None:
        row = service.update_sql_attribute(attr_id=attr_id, certified=True)
        assert (
            row is not None and row["review_status"] == "current" and row["certified"]
        )

    def retrieve(self, source: SQLDatabase, label: str) -> tuple[ToolContext, str]:
        ctx = ToolContext(
            connectors=[source],
            database_name=source.database_name,
            incompatible_reviewed_sql=incompatible_reviewed_sql,
        )
        return ctx, react_catalog.retrieve(
            ctx, f"{self.prefix} {label}", ["definition"]
        )

    def readback(self, source: SQLDatabase) -> tuple[list[dict], list[tuple]]:
        db_id = catalog._pg(
            "SELECT id FROM catalog_database WHERE name=:name",
            name=source.database_name,
        )[0]["id"]
        export = fetch_export_rows([db_id])["sql_attributes"]
        with psycopg.connect(self.dsn) as pg:
            vectors = pg.execute(
                pgsql.SQL(
                    "SELECT langchain_id, content, embedding::text FROM {} WHERE database_name=%s ORDER BY langchain_id"
                ).format(pgsql.Identifier(self.vdb.collection_name)),
                (source.database_name,),
            ).fetchall()
        return export, vectors

    def assert_repaired_readback(
        self, source: SQLDatabase, attr_id: str, repair: str, stale: str
    ) -> None:
        export, vectors = self.readback(source)
        assert [row["expression"] for row in export if row["id"] == attr_id] == [repair]
        assert any(repair in content for _, content, _ in vectors)
        assert all(stale not in content for _, content, _ in vectors)


def _last_review(attr_id: str) -> dict:
    return store().query_read(
        select(s.sql_attribute_review).where(
            s.sql_attribute_review.c.attribute_id == attr_id
        )
    )[0]


def _status(attr_id: str) -> str:
    row = get_full_sql_attribute_by_id(attr_id)
    assert row is not None
    assert row["certified"] is (row["review_status"] in {"current", "untracked"})
    return row["review_status"]


def _answer(ctx: ToolContext, expression: str, expected: list[dict]) -> None:
    message, result = submit(ctx, expression)
    assert result is not None and result.db_response is not None, message
    assert json.loads(result.db_response.result[0]) == expected


def _sqlite_copy(root: Path | None, dest: Path, name: str, ddl: str) -> SQLiteDatabase:
    if root:
        shutil.copyfile(root / f"{name}.sqlite", dest)
    else:
        with sqlite3.connect(dest) as db:
            db.executescript(ddl)
    return SQLiteDatabase(str(dest))


@pytest.mark.parametrize("failure", ["link", "embedding", "vector", "refresh_lock"])
def test_history_suggestion_is_retryable_after_a_failed_publication(
    world: ReviewWorld, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    source = _sqlite_copy(
        None,
        tmp_path / f"{world.prefix}.sqlite",
        "orders",
        "CREATE TABLE orders (id INTEGER PRIMARY KEY);",
    )
    world.sources.append(source)
    ingest_catalog(source)
    database = source.database_name
    name = f"{world.prefix} historical measure"
    world.names.append(name)
    [term] = store().query_write(
        s.term.insert().values(name=name).returning(s.term.c.id)
    )
    term_id = term["id"]
    expression = f"SELECT COUNT(id) AS {world.prefix} FROM orders"

    def publish() -> dict:
        return service.create_sql_attribute(
            name=name,
            description="Count from query history",
            expression=expression,
            term_id=term_id,
            connector=database,
            source=SQL_ATTR_SOURCE_SQL,
        )

    def fail_after_graph_write(attr_id: str, _term_id: str) -> None:
        assert find_attr_by_name(name, None) == {"id": attr_id, "name": name}
        raise RefreshLockLost("injected interruption before linking")

    def assert_not_published() -> None:
        assert find_attr_by_name(name, None) is None
        assert world.vdb.fetch_rows_for_diff(database, ["SqlAttribute"]) == {}
        assert not store().query_read(
            select(s.sql_query.c.id).where(s.sql_query.c.sql_full_query == expression)
        )

    with (
        catalog_refreshes.lock_refresh(database) as lock,
        monkeypatch.context() as fail,
    ):
        if failure == "link":
            fail.setattr(service, "link_to_term", fail_after_graph_write)
            expected = RefreshLockLost
        elif failure == "refresh_lock":

            def lose_lock(*_args: Any, **_kwargs: Any) -> list[list[int]]:
                with psycopg.connect(world.dsn) as pg:
                    assert pg.execute(
                        "SELECT pg_terminate_backend(%s, 5000)",
                        (lock.info.backend_pid,),
                    ).fetchone() == (True,)
                return [[1, 0, 0]]

            fail.setattr(embedding, "embed_texts", lose_lock)
            expected = RefreshLockLost
        elif failure == "embedding":
            fail.setattr(embedding, "embed_texts", lambda *_a, **_kw: [])
            expected = RuntimeError
        else:
            fail.setattr(embedding, "embed_texts", lambda *_a, **_kw: [[1]])
            expected = DataError
        with pytest.raises(expected):
            publish()
    assert_not_published()

    with catalog_refreshes.lock_refresh(database):
        row = publish()
        with pytest.raises(SqlAttributeNameConflict):
            publish()
    stored = get_full_sql_attribute_by_id(row["id"])
    assert stored is not None
    assert stored["term_id"] == term_id and stored["sql"] == expression
    [doc] = fetch_sql_attribute_docs(row["id"])
    [(content, _, _)] = world.vdb.fetch_rows_for_diff(database, ["SqlAttribute"])[
        row["id"]
    ]
    assert content == doc["text"]


def test_sqlite_retype_blocks_a_silent_wrong_answer(
    world: ReviewWorld, tmp_path: Path, datasets: Path | None
) -> None:
    path = tmp_path / f"{world.prefix}_schools.sqlite"
    schools = _sqlite_copy(
        datasets,
        path,
        "california_schools",
        """
        CREATE TABLE schools (CDSCode TEXT PRIMARY KEY, School TEXT, Virtual TEXT, StatusType TEXT, CharterNum TEXT);
        CREATE TABLE satscores (cds TEXT PRIMARY KEY REFERENCES schools(CDSCode), AvgScrMath INTEGER, AvgScrWrite INTEGER);
        INSERT INTO schools VALUES ('a','A','F','Active','1'),('b','B','F','Active','2'),
            ('c','C','F','Active','3'),('d','D','F','Closed','4');
        INSERT INTO satscores VALUES ('a',401,555),('b',410,552),('c',420,532),('d',430,500);
    """,
    )
    hero = _sqlite_copy(
        datasets,
        tmp_path / f"{world.prefix}_hero.sqlite",
        "superhero",
        """
        CREATE TABLE superhero (id INTEGER PRIMARY KEY, height_cm INTEGER);
        INSERT INTO superhero VALUES (1, 280), (2, 160);
    """,
    )
    world.sources.extend([schools, hero])
    for source in world.sources:
        ingest_catalog(source)
    official = (
        {
            int(q["question_id"]): q["SQL"]
            for q in json.loads((datasets / "mini_dev_sqlite.json").read_text())
        }
        if datasets
        else {}
    )
    q5 = official.get(
        5,
        "SELECT COUNT(DISTINCT T2.School) FROM satscores AS T1 INNER JOIN schools AS T2 ON T1.cds = T2.CDSCode WHERE T2.Virtual = 'F' AND T1.AvgScrMath > 400",
    ).rstrip(";")
    q17 = official.get(
        17,
        "SELECT T1.CharterNum, T2.AvgScrWrite, RANK() OVER (ORDER BY T2.AvgScrWrite DESC) AS WritingScoreRank FROM schools T1 JOIN satscores T2 ON T1.CDSCode = T2.cds WHERE T2.AvgScrWrite > 499",
    )
    q719 = official.get(719, "SELECT COUNT(id) FROM superhero WHERE height_cm > 200")
    control = world.create(schools, "satscores", "Writing", q17)
    other = world.create(hero, "superhero", "Strength", q719)
    world.approve(control)
    world.approve(other)
    other_rows = hero.execute(q719).iloc[0, 0]
    assert other_rows == (56 if datasets else 1)
    if datasets:
        assert hero.execute(official[733]).iloc[0, 0] == 2
    other_before = world.readback(hero)
    writing_before = schools.execute(q17).to_dict("records")
    assert len(writing_before) == (58 if datasets else 4)
    writing_ctx, _ = world.retrieve(schools, "Writing")
    _answer(writing_ctx, q17, writing_before)
    initial = schools.execute(q5)
    assert initial.iloc[0, 0] == 4
    target = world.create(schools, "satscores", "Math", q5)
    world.approve(target)
    math_ctx, _ = world.retrieve(schools, "Math")
    _answer(math_ctx, q5, initial.to_dict("records"))
    original = q5 + " AND T2.StatusType = 'Active'"
    world.repair(schools, target, original)
    approved = _last_review(target)
    assert {
        b["column_name"].lower() for b in approved["bindings"] if "column_name" in b
    } == {
        "cds",
        "cdscode",
        "school",
        "virtual",
        "avgscrmath",
        "statustype",
    }
    assert catalog.column_property(
        schools.database_name, "satscores", "AvgScrMath", "id"
    )
    assert "satscores" not in {
        r["name"] for r in fetch_all_tables_without_term(schools.database_name)
    }
    assert schools.execute(original).iloc[0, 0] == 3
    with sqlite3.connect(path) as db:
        db.execute("""
            UPDATE satscores SET AvgScrMath = 95 WHERE cds = (
              SELECT T1.cds FROM satscores T1 JOIN schools T2 ON T2.CDSCode = T1.cds
              WHERE T2.Virtual='F' AND T2.StatusType='Active' AND T1.AvgScrMath > 400
              ORDER BY T1.cds LIMIT 1)
        """)
    ingest_catalog(schools)
    assert schools.execute(original).iloc[0, 0] == 2
    assert _last_review(target) == approved
    with sqlite3.connect(path) as db:
        db.execute("ALTER TABLE satscores ADD COLUMN unused TEXT")
    ingest_catalog(schools)
    assert _last_review(target) == approved
    with sqlite3.connect(path) as db:
        db.execute("ALTER TABLE satscores RENAME COLUMN AvgScrMath TO MathScoreMean")
    ingest_catalog(schools)
    assert _status(target) == "incompatible"
    assert _last_review(target) == {**approved, "incompatible": True}
    stale = original.replace("AvgScrMath", "MathScoreMean")
    world.repair(schools, target, stale)
    before_type = _last_review(target)
    new_id = catalog.column_property(
        schools.database_name, "satscores", "MathScoreMean", "id"
    )
    with sqlite3.connect(path) as db:
        ddl = db.execute(
            "SELECT sql FROM sqlite_master WHERE name='satscores'"
        ).fetchone()[0]
        indexes = db.execute(
            "SELECT sql FROM sqlite_master WHERE tbl_name='satscores' AND type='index' AND sql IS NOT NULL"
        ).fetchall()
        rows = db.execute("SELECT COUNT(*) FROM satscores").fetchone()
        ddl = re.sub(
            r'(?i)CREATE TABLE "?satscores"?', "CREATE TABLE new_satscores", ddl
        )
        ddl = re.sub(r'(?i)("?MathScoreMean"?\s+)INTEGER', r"\1TEXT", ddl)
        db.execute(ddl)
        db.execute("INSERT INTO new_satscores SELECT * FROM satscores")
        db.execute("DROP TABLE satscores")
        db.execute("ALTER TABLE new_satscores RENAME TO satscores")
        for (index,) in indexes:
            db.execute(index)
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
        assert db.execute("SELECT COUNT(*) FROM satscores").fetchone() == rows
    ingest_catalog(schools)
    assert (
        catalog.column_property(
            schools.database_name, "satscores", "MathScoreMean", "id"
        )
        == new_id
    )
    assert _last_review(target) == {**before_type, "incompatible": True}
    assert _status(target) == "incompatible"
    assert schools.execute(stale).iloc[0, 0] == 3
    ctx, view = world.retrieve(schools, "Math")
    assert stale not in view and f"ATTRIBUTE {world.prefix} Math" not in view
    export, vectors = world.readback(schools)
    assert {row["id"] for row in export} == {target, control}
    assert any(stale in content for _, content, _ in vectors)  # No raw-vector fallback.
    message, result = submit(ctx, stale)
    assert result is None and "incompatible" in message
    assert f"{world.prefix} Math" in message
    assert "satscores.MathScoreMean changed type" in message
    reformatted = "-- reused\n" + " \n ".join(stale.split()) + " ;"
    message, result = submit(ctx, reformatted)
    assert result is None and f"{world.prefix} Math" in message
    repair = stale.replace("T1.MathScoreMean", "CAST(T1.MathScoreMean AS INTEGER)")
    oracle = """
        SELECT COUNT(DISTINCT School) FROM schools WHERE Virtual = 'F' AND StatusType = 'Active'
        AND EXISTS (SELECT 1 FROM satscores WHERE cds = CDSCode AND CAST(MathScoreMean AS INTEGER) > 400)
    """
    world.repair(schools, target, repair)
    ctx, view = world.retrieve(schools, "Math")
    assert "[certified]" in view and repair in view
    assert schools.execute(oracle).iloc[0, 0] == 2
    column = schools.execute(repair).columns[0]
    _answer(ctx, repair, [{column: 2}])
    assert _status(control) == _status(other) == "current"
    writing_ctx, _ = world.retrieve(schools, "Writing")
    _answer(writing_ctx, q17, writing_before)
    other_ctx, _ = world.retrieve(hero, "Strength")
    other_after = hero.execute(q719)
    _answer(other_ctx, q719, other_after.to_dict("records"))
    assert other_after.iloc[0, 0] == other_rows
    if datasets:
        assert hero.execute(official[733]).iloc[0, 0] == 2
    assert world.readback(hero) == other_before
    world.assert_repaired_readback(schools, target, repair, stale)
    assert {row["id"] for row in world.readback(schools)[0]} == {target, control}


def test_a_reset_source_still_refuses_its_stale_reviewed_sql(
    world: ReviewWorld, tmp_path: Path
) -> None:
    path = tmp_path / f"{world.prefix}_shop.sqlite"
    shop = _sqlite_copy(
        None,
        path,
        "shop",
        """
        CREATE TABLE orders (id INTEGER PRIMARY KEY, status TEXT);
        INSERT INTO orders VALUES (1, 'Active'), (2, 'Closed');
    """,
    )
    world.sources.append(shop)
    ingest_catalog(shop)
    original = "SELECT COUNT(*) FROM orders WHERE status = 'Active'"
    target = world.create(shop, "orders", "Active", original)
    world.approve(target)
    with write_transaction():
        reset._delete_data_rows(shop.database_name)
    ingest_catalog(shop)

    assert _status(target) == "incompatible"
    assert _last_review(target)["database_name"] == shop.database_name
    ctx, _ = world.retrieve(shop, "Active")
    message, result = submit(ctx, original)
    assert result is None and f"{world.prefix} Active" in message
    assert "source was reset" in message
    assert "no longer in the catalog" not in message


def test_a_reset_definition_recertifies_without_editing_its_sql(
    world: ReviewWorld, tmp_path: Path
) -> None:
    shop = _sqlite_copy(
        None,
        tmp_path / f"{world.prefix}_shop.sqlite",
        "shop",
        """
        CREATE TABLE orders (id INTEGER PRIMARY KEY, status TEXT);
        INSERT INTO orders VALUES (1, 'Active'), (2, 'Closed');
    """,
    )
    world.sources.append(shop)
    ingest_catalog(shop)
    original = "SELECT COUNT(*) FROM orders WHERE status = 'Active'"
    target = world.create(shop, "orders", "Active", original)
    world.approve(target)
    with write_transaction():
        reset._delete_data_rows(shop.database_name)
    ingest_catalog(shop)
    assert _status(target) == "incompatible"

    world.approve(target)

    review = _last_review(target)
    assert not review["incompatible"]
    live_table = catalog._pg(
        "SELECT t.id FROM catalog_table t JOIN catalog_schema s ON s.id=t.schema_id "
        "JOIN catalog_database d ON d.id=s.database_id WHERE d.name=:db AND t.name='orders'",
        db=shop.database_name,
    )[0]["id"]
    assert {b["table_id"] for b in review["bindings"]} == {live_table}
    ctx, view = world.retrieve(shop, "Active")
    assert "[certified]" in view and original in view
    _answer(ctx, original, shop.execute(original).to_dict("records"))


def test_certifying_refuses_sql_that_names_a_table_the_catalog_lacks(
    world: ReviewWorld, tmp_path: Path
) -> None:
    shop = _sqlite_copy(
        None,
        tmp_path / f"{world.prefix}_shop.sqlite",
        "shop",
        """
        CREATE TABLE orders (id INTEGER PRIMARY KEY, status TEXT);
        INSERT INTO orders VALUES (1, 'Active'), (2, 'Closed');
    """,
    )
    world.sources.append(shop)
    ingest_catalog(shop)
    partial = world.create(
        shop, "orders", "Partial", "SELECT COUNT(*) FROM orders CROSS JOIN missing"
    )
    with pytest.raises(service.SqlAttributeSqlError, match="missing"):
        service.update_sql_attribute(attr_id=partial, certified=True)
    assert _status(partial) == "pending"
    assert not store().query_read(
        select(s.sql_attribute_review).where(
            s.sql_attribute_review.c.attribute_id == partial
        )
    )

    with_cte = world.create(
        shop,
        "orders",
        "Active CTE",
        "WITH active AS (SELECT id FROM orders WHERE status = 'Active') "
        "SELECT COUNT(*) FROM active",
    )
    world.approve(with_cte)
    assert {b["table_name"] for b in _last_review(with_cte)["bindings"]} == {"orders"}


def test_a_refresh_that_adds_the_missing_table_baselines_untracked_sql(
    world: ReviewWorld, tmp_path: Path
) -> None:
    path = tmp_path / f"{world.prefix}_shop.sqlite"
    shop = _sqlite_copy(
        None,
        path,
        "shop",
        """
        CREATE TABLE orders (id INTEGER PRIMARY KEY, status TEXT);
        INSERT INTO orders VALUES (1, 'Active'), (2, 'Closed');
    """,
    )
    world.sources.append(shop)
    ingest_catalog(shop)
    stays_missing = world.create(
        shop, "orders", "Gone", "SELECT COUNT(*) FROM orders CROSS JOIN gone"
    )
    gets_added = world.create(
        shop, "orders", "Added", "SELECT COUNT(*) FROM orders CROSS JOIN added"
    )
    # Certified before reviews were tracked: no review row.
    store().query_write(
        s.sql_attribute.update()
        .where(s.sql_attribute.c.id.in_([stays_missing, gets_added]))
        .values(certified=True)
    )
    assert _status(stays_missing) == _status(gets_added) == "untracked"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE added (id INTEGER PRIMARY KEY)")

    ingest_catalog(shop)

    assert _status(stays_missing) == "incompatible"
    assert _status(gets_added) == "current"
    assert {b["table_name"] for b in _last_review(gets_added)["bindings"]} == {
        "orders",
        "added",
    }


def test_a_stale_baseline_candidate_keeps_a_review_written_meanwhile(
    world: ReviewWorld, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / f"{world.prefix}_shop.sqlite"
    shop = _sqlite_copy(
        None,
        path,
        "shop",
        """
        CREATE TABLE orders (id INTEGER PRIMARY KEY, amount INTEGER);
        INSERT INTO orders VALUES (1, 10), (2, 20);
    """,
    )
    world.sources.append(shop)
    ingest_catalog(shop)
    attr_id = world.create(
        shop, "orders", "Large", "SELECT COUNT(*) FROM orders WHERE amount > 15"
    )
    store().query_write(
        s.sql_attribute.update()
        .where(s.sql_attribute.c.id == attr_id)
        .values(certified=True)
    )
    # What an overlapping refresh discovered before this one baselined it.
    stale = sql_attribute_baselines.untracked_certified(shop.database_name)
    assert [row["id"] for row in stale] == [attr_id]
    with sqlite3.connect(path) as db:
        db.executescript(
            """
            CREATE TABLE new_orders (id INTEGER PRIMARY KEY, amount TEXT);
            INSERT INTO new_orders SELECT * FROM orders;
            DROP TABLE orders;
            ALTER TABLE new_orders RENAME TO orders;
        """
        )
    ingest_catalog(shop)
    assert _status(attr_id) == "incompatible"
    flagged = _last_review(attr_id)

    monkeypatch.setattr(
        sql_attribute_baselines, "untracked_certified", lambda _name: stale
    )
    result = sql_attribute_baselines.backfill_reviews(
        shop.database_name, flag_invalid=True
    )

    assert attr_id not in result["recorded"]
    assert _last_review(attr_id) == flagged
    assert _status(attr_id) == "incompatible"


@pytest.mark.parametrize("fail_first_check", [False, True])
def test_a_primary_key_change_flags_sql_that_reads_the_table(
    world: ReviewWorld,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fail_first_check: bool,
) -> None:
    path = tmp_path / f"{world.prefix}_shop.sqlite"
    shop = _sqlite_copy(
        None,
        path,
        "shop",
        """
        CREATE TABLE orders (id INTEGER PRIMARY KEY, line INTEGER, status TEXT);
        CREATE TABLE notes (id INTEGER PRIMARY KEY, body TEXT);
    """,
    )
    world.sources.append(shop)
    ingest_catalog(shop)
    regrained = world.create(shop, "orders", "Orders", "SELECT COUNT(*) FROM orders")
    elsewhere = world.create(shop, "notes", "Notes", "SELECT COUNT(*) FROM notes")
    world.approve(regrained)
    world.approve(elsewhere)
    reviewed_again = None
    if fail_first_check:
        reviewed_again = world.create(
            shop, "orders", "Review again", "SELECT COUNT(id) FROM orders"
        )
        world.approve(reviewed_again)
    with sqlite3.connect(path) as db:
        db.executescript(
            """
            CREATE TABLE new_orders (
                id INTEGER, line INTEGER, status TEXT, PRIMARY KEY (id, line)
            );
            DROP TABLE orders;
            ALTER TABLE new_orders RENAME TO orders;
        """
        )

    if fail_first_check:

        def unavailable(*args: object, **kwargs: object) -> list[str]:
            raise RuntimeError("Transient failure after the SQL review update")

        with monkeypatch.context() as active:
            active.setattr(ingest, "mark_column_reviews_reading_keys", unavailable)
            ingest_catalog(shop)
        # SQL review updates and checkpoint completion must roll back together.
        assert _status(regrained) == "current"
        [failed] = catalog_refreshes.list_refreshes(shop.database_name, 1)
        assert failed["report"]["key_check_pending"] is True
        checkpoint = catalog_refreshes.key_checkpoint(shop.database_name)
        assert checkpoint is not None
        assert reviewed_again is not None
        world.approve(reviewed_again)
        # Review eligibility is determined by publication, not by clock ordering.
        store().query_write(
            s.sql_attribute_review.update()
            .where(s.sql_attribute_review.c.attribute_id == reviewed_again)
            .values(reviewed_at=checkpoint["started_at"])
        )

    ingest_catalog(shop)

    assert _status(regrained) == "incompatible"
    assert _status(elsewhere) == "current"
    if reviewed_again is not None:
        assert _status(reviewed_again) == "current"
        assert catalog_refreshes.key_checkpoint(shop.database_name) is None
    reports = [
        r["report"]
        for r in catalog_refreshes.list_refreshes(
            shop.database_name, 2 if fail_first_check else 1
        )
    ]
    assert reports[-1]["tables"]["changed"] == [
        {
            "schema": "main",
            "table": "orders",
            "changes": {"pk": {"before": ["id"], "after": ["id", "line"]}},
        }
    ]
    assert reports[0]["incompatible"]["sql_attributes"] == [regrained]


@pytest.mark.parametrize("checkpoint_format", ["epoch", "boolean", "timestamp"])
def test_a_carried_key_check_does_not_exempt_later_sql_drift(
    world: ReviewWorld,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    checkpoint_format: str,
) -> None:
    path = tmp_path / f"{world.prefix}_shop.sqlite"
    shop = _sqlite_copy(
        None,
        path,
        "shop",
        "CREATE TABLE orders (id INTEGER PRIMARY KEY, line INTEGER, status TEXT);",
    )
    world.sources.append(shop)
    ingest_catalog(shop)
    count = world.create(shop, "orders", "Orders", "SELECT COUNT(*) FROM orders")
    world.approve(count)

    def change_pk(columns: str) -> None:
        with sqlite3.connect(path) as db:
            db.executescript(f"""
                CREATE TABLE new_orders (
                    id INTEGER, line INTEGER, status TEXT, PRIMARY KEY ({columns})
                );
                DROP TABLE orders;
                ALTER TABLE new_orders RENAME TO orders;
            """)

    def unavailable(*args: object, **kwargs: object) -> list[str]:
        raise RuntimeError("Review check unavailable")

    change_pk("id, line")
    with monkeypatch.context() as active:
        active.setattr(ingest, "mark_column_reviews_reading_keys", unavailable)
        ingest_catalog(shop)

    def use_legacy_checkpoint() -> None:
        checkpoint = catalog_refreshes.key_checkpoint(shop.database_name)
        assert checkpoint is not None
        baseline = checkpoint["baseline"]
        if checkpoint_format == "boolean":
            baseline["key_review_exemptions"]["sql_attributes"][count] = True
        else:
            baseline.pop("key_review_exemptions")
        store().query_write(
            s.catalog_refresh_checkpoint.update()
            .where(s.catalog_refresh_checkpoint.c.database_name == shop.database_name)
            .values(baseline=baseline)
        )

    if checkpoint_format == "timestamp":
        use_legacy_checkpoint()
    world.approve(count)
    assert _status(count) == "current"
    if checkpoint_format == "boolean":
        use_legacy_checkpoint()

    original = ingest.mark_column_reviews_reading_keys
    failed = False

    def fail_only_during_recovery(*args: Any, **kwargs: Any) -> list[str]:
        nonlocal failed
        if not failed:
            failed = True
            raise RuntimeError("Recovery check unavailable")
        return original(*args, **kwargs)

    change_pk("id, status")
    with monkeypatch.context() as active:
        active.setattr(
            ingest, "mark_column_reviews_reading_keys", fail_only_during_recovery
        )
        ingest_catalog(shop)

    assert failed
    assert _status(count) == "incompatible"
    assert catalog_refreshes.key_checkpoint(shop.database_name) is None
    [latest] = catalog_refreshes.list_refreshes(shop.database_name, 1)
    assert latest["report"]["incompatible"]["sql_attributes"] == [count]


def test_sql_certification_cannot_read_the_catalog_mid_publication(
    world: ReviewWorld, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / f"{world.prefix}_shop.sqlite"
    shop = _sqlite_copy(
        None, path, "shop", "CREATE TABLE orders (id INTEGER PRIMARY KEY);"
    )
    world.sources.append(shop)
    ingest_catalog(shop)
    order_count = world.create(shop, "orders", "Orders", "SELECT COUNT(id) FROM orders")
    world.approve(order_count)
    previous_review = _last_review(order_count)
    pending = world.create(shop, "orders", "Order IDs", "SELECT id FROM orders")
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE returns (order_id INTEGER REFERENCES orders(id))")

    write_catalog = ingest.populate_tabular_data

    app = FastAPI()
    app.include_router(sql_attributes_router, prefix="/api")
    with TestClient(app) as client:

        def attempt_certification(*args: object, **kwargs: object) -> dict:
            assert catalog_refreshes.key_checkpoint(shop.database_name) is not None
            for attr_id in (pending, order_count):
                response = client.patch(
                    f"/api/sql-attributes/{attr_id}", json={"certified": True}
                )
                assert response.status_code == 409
                assert "Retry certification" in response.json()["detail"]
            assert _status(pending) == "pending"
            assert _last_review(order_count) == previous_review
            return write_catalog(*args, **kwargs)

        with monkeypatch.context() as overlap:
            overlap.setattr(ingest, "populate_tabular_data", attempt_certification)
            ingest_catalog(shop)
        assert _status(pending) == "pending"
        assert _status(order_count) == "incompatible"
        for attr_id in (pending, order_count):
            response = client.patch(
                f"/api/sql-attributes/{attr_id}", json={"certified": True}
            )
            assert response.status_code == 200, response.text
            assert response.json()["data"]["review_status"] == "current"


def test_a_refresh_that_drops_the_table_of_deferred_sql_still_flags_it(
    world: ReviewWorld, tmp_path: Path
) -> None:
    path = tmp_path / f"{world.prefix}_shop.sqlite"
    shop = _sqlite_copy(
        None,
        path,
        "shop",
        """
        CREATE TABLE orders (id INTEGER PRIMARY KEY, status TEXT);
        CREATE TABLE notes (id INTEGER PRIMARY KEY);
    """,
    )
    world.sources.append(shop)
    ingest_catalog(shop)
    target = world.create(
        shop, "notes", "Gone", "SELECT COUNT(*) FROM orders CROSS JOIN missing"
    )
    store().query_write(
        s.sql_attribute.update()
        .where(s.sql_attribute.c.id == target)
        .values(certified=True)
    )
    assert _status(target) == "untracked"
    with sqlite3.connect(path) as db:
        db.execute("DROP TABLE orders")

    ingest_catalog(shop)

    assert _status(target) == "incompatible"


def test_deferred_sql_keeps_its_source_when_another_still_links_it(
    world: ReviewWorld, tmp_path: Path
) -> None:
    shop_path = tmp_path / f"{world.prefix}_shop.sqlite"
    shop = _sqlite_copy(
        None,
        shop_path,
        "shop",
        """
        CREATE TABLE orders (id INTEGER PRIMARY KEY);
        CREATE TABLE notes (id INTEGER PRIMARY KEY);
    """,
    )
    depot = _sqlite_copy(
        None,
        tmp_path / f"{world.prefix}_depot.sqlite",
        "depot",
        """
        CREATE TABLE orders (id INTEGER PRIMARY KEY);
        CREATE TABLE extra (id INTEGER PRIMARY KEY);
    """,
    )
    world.sources.extend([shop, depot])
    for source in world.sources:
        ingest_catalog(source)
    shared = "SELECT COUNT(*) FROM orders CROSS JOIN extra"
    in_shop = world.create(shop, "notes", "Shop extra", shared)
    in_depot = world.create(depot, "orders", "Depot extra", shared)
    store().query_write(
        s.sql_attribute.update()
        .where(s.sql_attribute.c.id.in_([in_shop, in_depot]))
        .values(certified=True)
    )
    with sqlite3.connect(shop_path) as db:
        db.execute("DROP TABLE orders")

    ingest_catalog(shop)

    assert _status(in_shop) == "incompatible"


def test_untracked_sql_shared_by_two_sources_is_flagged_when_one_drifts(
    world: ReviewWorld, tmp_path: Path
) -> None:
    ddl = """
        CREATE TABLE orders (id INTEGER PRIMARY KEY, status TEXT);
        INSERT INTO orders VALUES (1, 'Active'), (2, 'Closed');
    """
    depot_path = tmp_path / f"{world.prefix}_depot.sqlite"
    shop = _sqlite_copy(None, tmp_path / f"{world.prefix}_shop.sqlite", "shop", ddl)
    depot = _sqlite_copy(None, depot_path, "depot", ddl)
    world.sources.extend([shop, depot])
    for source in world.sources:
        ingest_catalog(source)
    shared = "SELECT COUNT(*) FROM orders WHERE status = 'Active'"
    in_depot = world.create(depot, "orders", "Depot active", shared)
    in_shop = world.create(shop, "orders", "Shop active", shared)
    store().query_write(
        s.sql_attribute.update()
        .where(s.sql_attribute.c.id.in_([in_depot, in_shop]))
        .values(certified=True)
    )

    ingest_catalog(shop)
    assert _status(in_shop) == _status(in_depot) == "untracked"

    with sqlite3.connect(depot_path) as db:
        db.execute("ALTER TABLE orders DROP COLUMN status")
    ingest_catalog(depot)

    assert _status(in_shop) == _status(in_depot) == "incompatible"


def test_certifying_sql_shared_by_two_sources_names_both(
    world: ReviewWorld, tmp_path: Path
) -> None:
    ddl = """
        CREATE TABLE orders (id INTEGER PRIMARY KEY, status TEXT);
        INSERT INTO orders VALUES (1, 'Active'), (2, 'Closed');
    """
    shop = _sqlite_copy(None, tmp_path / f"{world.prefix}_shop.sqlite", "shop", ddl)
    depot = _sqlite_copy(None, tmp_path / f"{world.prefix}_depot.sqlite", "depot", ddl)
    world.sources.extend([shop, depot])
    for source in world.sources:
        ingest_catalog(source)
    shared = "SELECT COUNT(*) FROM orders"
    world.create(depot, "orders", "Depot orders", shared)
    target = world.create(shop, "orders", "Shop orders", shared)

    with pytest.raises(ValueError, match="more than one source") as refused:
        service.update_sql_attribute(attr_id=target, certified=True)
    assert shop.database_name in str(refused.value)
    assert depot.database_name in str(refused.value)
    assert _status(target) == "pending"


def test_recertifying_after_a_reset_keeps_the_reviewed_source(
    world: ReviewWorld, tmp_path: Path
) -> None:
    ddl = """
        CREATE TABLE orders (id INTEGER PRIMARY KEY, status TEXT);
        INSERT INTO orders VALUES (1, 'Active'), (2, 'Closed');
    """
    shop = _sqlite_copy(None, tmp_path / f"{world.prefix}_shop.sqlite", "shop", ddl)
    depot = _sqlite_copy(None, tmp_path / f"{world.prefix}_depot.sqlite", "depot", ddl)
    world.sources.extend([shop, depot])
    for source in world.sources:
        ingest_catalog(source)
    shared = "SELECT COUNT(*) FROM orders"
    target = world.create(shop, "orders", "Shop orders", shared)
    world.approve(target)
    world.create(depot, "orders", "Depot orders", shared)
    with write_transaction():
        reset._delete_data_rows(shop.database_name)

    with pytest.raises(ValueError, match="one catalog source"):
        service.update_sql_attribute(attr_id=target, certified=True)
    assert _last_review(target)["database_name"] == shop.database_name

    ingest_catalog(shop)
    world.approve(target)
    assert _last_review(target)["database_name"] == shop.database_name


def test_postgres_retype_reports_conflict_before_warehouse_error(
    world: ReviewWorld, datasets: Path | None
) -> None:
    name = f"{world.prefix}_wwi"
    template = os.getenv("AO_D1_WWI_TEMPLATE") if datasets else None
    url = psycopg.conninfo.conninfo_to_dict(world.dsn)
    with psycopg.connect(**{**url, "dbname": "postgres"}, autocommit=True) as admin:
        create = pgsql.SQL("CREATE DATABASE {}").format(pgsql.Identifier(name))
        if template:
            create += pgsql.SQL(" TEMPLATE {}").format(pgsql.Identifier(template))
        admin.execute(create)
        source_dsn = world.dsn.rsplit("/", 1)[0] + "/" + name
        try:
            with psycopg.connect(source_dsn, autocommit=True) as db:
                if not template:
                    db.execute("CREATE SCHEMA sales")
                    db.execute(
                        "CREATE TABLE sales.orders (orderid INTEGER PRIMARY KEY, customerid INTEGER, orderdate DATE, isundersupplybackordered BOOLEAN)"
                    )
                if datasets and not template:
                    with (
                        (datasets / "Sales.Orders.csv").open(newline="") as file,
                        db.cursor().copy("COPY sales.orders FROM STDIN") as copy,
                    ):
                        for row in csv.DictReader(file):
                            copy.write_row(
                                [
                                    row[key]
                                    for key in (
                                        "OrderID",
                                        "CustomerID",
                                        "OrderDate",
                                        "IsUndersupplyBackordered",
                                    )
                                ]
                            )
                elif not template:
                    db.execute(
                        "INSERT INTO sales.orders VALUES (1, 10, '2013-01-02', TRUE), (2, 20, '2014-01-02', TRUE), (3, 30, '2014-01-02', FALSE)"
                    )
                source = create_connector(source_dsn)
                world.sources.append(source)
                ingest_catalog(source)
                original = "SELECT EXTRACT(year FROM o.orderdate)::int AS year, COUNT(DISTINCT o.customerid) AS numberofcustomerswithbackorders FROM sales.orders o WHERE o.isundersupplybackordered = true AND EXTRACT(year FROM o.orderdate) BETWEEN 2000 AND 2020 GROUP BY EXTRACT(year FROM o.orderdate) ORDER BY year"
                expected = source.execute(original).to_dict("records")
                assert [d["numberofcustomerswithbackorders"] for d in expected] == (
                    [625, 640, 657, 663] if datasets else [1, 1]
                )
                target = world.create(source, "orders", "Backorders", original)
                world.approve(target)
                ctx, view = world.retrieve(source, "Backorders")
                assert "[certified]" in view and original in view
                _answer(ctx, original, expected)
                db.execute(
                    "ALTER TABLE sales.orders RENAME COLUMN isundersupplybackordered TO backorder_pending"
                )
                ingest_catalog(source)
                assert _status(target) == "incompatible"
                stale = original.replace(
                    "isundersupplybackordered", "backorder_pending"
                )
                world.repair(source, target, stale)
                column_id = catalog.column_property(
                    name, "orders", "backorder_pending", "id"
                )
                db.execute(
                    "ALTER TABLE sales.orders ALTER COLUMN backorder_pending TYPE TEXT"
                )
                ingest_catalog(source)
                assert (
                    catalog.column_property(name, "orders", "backorder_pending", "id")
                    == column_id
                )
                assert _status(target) == "incompatible"
                ctx, view = world.retrieve(source, "Backorders")
                assert stale not in view
                message, result = submit(ctx, stale)
                assert result is None and "incompatible" in message
                assert "orders.backorder_pending changed type" in message
                repair = stale.replace(
                    "o.backorder_pending", "CAST(o.backorder_pending AS BOOLEAN)"
                )
                world.repair(source, target, repair)
                ctx, view = world.retrieve(source, "Backorders")
                assert "[certified]" in view and repair in view
                oracle = source.execute("""
                    SELECT EXTRACT(year FROM orderdate)::int AS year,
                           COUNT(DISTINCT customerid) AS numberofcustomerswithbackorders
                    FROM sales.orders
                    WHERE backorder_pending = 'true'
                      AND orderdate >= DATE '2000-01-01' AND orderdate < DATE '2021-01-01'
                    GROUP BY 1 ORDER BY 1
                """).to_dict("records")
                assert oracle == expected
                _answer(ctx, repair, oracle)
                world.assert_repaired_readback(source, target, repair, stale)
        finally:
            for source in world.sources:
                source.close()
            admin.execute(
                pgsql.SQL("DROP DATABASE {} WITH (FORCE)").format(
                    pgsql.Identifier(name)
                )
            )
