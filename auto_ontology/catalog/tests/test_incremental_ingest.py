# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Incremental re-ingest: what changes in the catalog when the source changes.

``update_diff_from_existing_schema`` decides which tables and columns are added,
dropped and updated on every scheduled re-ingest, so a wrong answer either loses
catalog entries users were querying or leaves ghosts pointing at columns that no
longer exist. The end-to-end fixture ingest exercises only the *empty database*
case, where diffing has nothing to do — and re-ingest is where the bugs were.

**These run against whichever backend the process was started with.** Assertions
go through :mod:`auto_ontology.catalog.tests.catalog_inspector`, which asks the same
question of both stores, so the file is one specification rather than two. The
switch is read once at import, so covering both means two processes::

    uv run pytest auto_ontology/catalog/tests/test_incremental_ingest.py

CI has to run both. One passing does not imply the other.

Each test owns a throwaway source database, so it can add and drop tables
without disturbing the Pagila fixture. Skips when its stores are unreachable.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, contextmanager
from threading import Event
from time import monotonic
from typing import TYPE_CHECKING

import pytest

pytest.importorskip("psycopg")
import psycopg  # noqa: E402

from auto_ontology.catalog.tests import catalog_inspector as catalog  # noqa: E402

if TYPE_CHECKING:
    from auto_ontology.vdb.postgres import PostgresVDB


def _pg_dsn(dbname: str) -> str:
    user = os.environ["POSTGRES_USER"]
    password = os.environ["POSTGRES_PASSWORD"]
    host = os.environ.get("POSTGRES_HOST", "localhost")
    port = os.environ.get("POSTGRES_PORT", "5432")
    return f"postgresql://{user}:{password}@{host}:{port}/{dbname}"


@pytest.fixture(scope="module", autouse=True)
def require_store():
    """Skip unless the *configured* store is actually reachable."""
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set (needed for the source database)")

    try:
        from auto_ontology.dal.session import store

        store().query_read("SELECT 1 FROM catalog_database LIMIT 1")
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"auto_ontology schema unavailable (alembic upgrade head): {exc}")


@pytest.fixture
def source_db() -> Iterator[str]:
    with _source_database() as name:
        yield name


@contextmanager
def _source_database() -> Iterator[str]:
    """A throwaway source database this test may freely mutate."""
    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store, write_transaction

    name = f"difftest_{uuid.uuid4().hex[:12]}"
    admin = psycopg.connect(_pg_dsn("postgres"), autocommit=True, connect_timeout=5)
    try:
        admin.execute(f'CREATE DATABASE "{name}"')
    finally:
        admin.close()

    with psycopg.connect(_pg_dsn(name), autocommit=True) as conn:
        conn.execute("CREATE SCHEMA IF NOT EXISTS shop")
        conn.execute(
            "CREATE TABLE shop.customer ("
            " customer_id integer PRIMARY KEY,"
            " name varchar(100),"
            " email varchar(200))"
        )
        conn.execute(
            "CREATE TABLE shop.orders ("
            " order_id integer PRIMARY KEY,"
            " customer_id integer REFERENCES shop.customer(customer_id),"
            " total numeric(10,2))"
        )
        conn.execute("INSERT INTO shop.customer VALUES (1, 'ada', 'a@b.c')")
        conn.execute("INSERT INTO shop.orders VALUES (1, 1, 9.99)")

    try:
        yield name
    finally:
        with write_transaction():
            catalog.wipe(name)
            for table in (
                s.catalog_refresh,
                s.catalog_refresh_checkpoint,
                s.semantic_table_refresh,
            ):
                store().query_write(table.delete().where(table.c.database_name == name))
        with psycopg.connect(
            _pg_dsn("postgres"), autocommit=True, connect_timeout=5
        ) as admin:
            admin.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


@pytest.fixture
def other_source_db() -> Iterator[str]:
    with _source_database() as name:
        yield name


@pytest.fixture
def catalog_vdb(
    source_db: str, monkeypatch: pytest.MonkeyPatch
) -> Iterator[PostgresVDB]:
    from auto_ontology.infra.postgres import get_postgres_connection_string
    from auto_ontology.utils import catalog_embed_sync
    from auto_ontology.vdb.postgres import PostgresVDB

    dsn = get_postgres_connection_string()
    vdb = PostgresVDB(
        connection_string=dsn,
        schema_name="vdb",
        collection_name=source_db,
        vector_size=3,
    )
    monkeypatch.setattr(catalog_embed_sync, "get_data_vdb", lambda: vdb)
    try:
        yield vdb
    finally:
        vdb.close()
        with psycopg.connect(dsn) as pg:
            pg.execute(
                psycopg.sql.SQL("DROP TABLE IF EXISTS {}").format(
                    psycopg.sql.Identifier(vdb.schema_name, vdb.collection_name)
                )
            )


def _ingest(database_name: str, *, deny: str | None = None) -> None:
    from auto_ontology.catalog import ingest_catalog
    from auto_ontology.catalog.table_filter import from_connection
    from auto_ontology.connectors.registry import create_connector

    connector = create_connector(
        _pg_dsn(database_name),
        table_filter=from_connection({"table_deny_regex": deny} if deny else None),
    )
    try:
        ingest_catalog(connector)
    finally:
        connector.close()


def _mutate(database_name: str, *statements: str) -> None:
    with psycopg.connect(_pg_dsn(database_name), autocommit=True) as conn:
        for statement in statements:
            conn.execute(statement)


# ---------------------------------------------------------------------------


def test_first_ingest_creates_the_catalog(source_db: str) -> None:
    _ingest(source_db)
    assert catalog.tables(source_db) == {"customer", "orders"}
    assert catalog.columns(source_db, "customer") == {
        "customer_id",
        "name",
        "email",
    }


def test_reingest_without_changes_is_a_no_op(source_db: str) -> None:
    """The scheduler re-ingests every 24h; an unchanged source must not churn.

    Compared on counts, not names: a duplicate-creating bug keeps every name
    and simply doubles the catalog.
    """
    _ingest(source_db)
    before = catalog.entity_counts(source_db)

    _ingest(source_db)
    after = catalog.entity_counts(source_db)

    assert after == before, f"re-ingest changed the catalog: {before} -> {after}"


def test_added_table_appears_with_its_columns(source_db: str) -> None:
    _ingest(source_db)
    _mutate(
        source_db,
        "CREATE TABLE shop.invoice (invoice_id integer PRIMARY KEY, amount numeric)",
    )
    _ingest(source_db)

    assert "invoice" in catalog.tables(source_db)
    assert catalog.columns(source_db, "invoice") == {"invoice_id", "amount"}


def test_dropped_table_is_removed(source_db: str) -> None:
    """A ghost table is worse than a missing one: it is offered to the SQL
    generator, which then writes queries against a relation that is gone."""
    _ingest(source_db)
    _mutate(source_db, "DROP TABLE shop.orders")
    _ingest(source_db)

    assert catalog.tables(source_db) == {"customer"}


@pytest.mark.parametrize("orders_schema", ["shop", "archive"])
def test_kyuubi_partial_refresh_updates_readable_tables_and_preserves_unreadable_ones(
    source_db: str,
    catalog_vdb: PostgresVDB,
    monkeypatch: pytest.MonkeyPatch,
    orders_schema: str,
) -> None:
    import pandas as pd

    from auto_ontology.catalog.constants import Labels
    from auto_ontology.catalog.ingest import refresh_catalog
    from auto_ontology.catalog.extract import IncompleteCatalogExtractionError
    from auto_ontology.connectors.kyuubi import KyuubiDatabase, KyuubiQueryTimeout
    from auto_ontology.dal import schema as s
    from auto_ontology.dal.catalog_refreshes import (
        catalog_snapshot,
        confirmed_empty_catalog,
        description_rows,
        list_refreshes,
    )
    from auto_ontology.dal.session import store
    from auto_ontology.utils import catalog_embed_sync
    from auto_ontology.utils.embedding import EmbedParams

    if orders_schema == "archive":
        _mutate(
            source_db,
            "CREATE SCHEMA archive",
            "ALTER TABLE shop.orders SET SCHEMA archive",
        )
    _mutate(source_db, f"CREATE TABLE {orders_schema}.legacy (id integer)")
    _ingest(source_db)

    connector = KyuubiDatabase(
        f"kyuubi://test:unused@localhost:10000/{source_db}?auth=token"
    )
    columns = {
        "customer": ["customer_id", "name", "email"],
        "orders": ["order_id", "customer_id", "total"],
    }
    listed = {
        "shop": ["customer"],
        **({"archive": []} if orders_schema == "archive" else {}),
    }
    listed[orders_schema].append("orders")
    unreadable = {"orders"}
    listing_failed = False

    def execute(sql: str) -> pd.DataFrame:
        if sql.startswith("SHOW DATABASES"):
            return pd.DataFrame({"namespace": list(listed)})
        if sql.startswith("SHOW TABLES"):
            schema = sql.rsplit("`", 2)[1]
            if listing_failed and schema == orders_schema:
                raise RuntimeError("listing unavailable")
            return pd.DataFrame({"tableName": listed[schema]})
        if sql.startswith("SHOW VIEWS"):
            return pd.DataFrame()
        assert sql.startswith("DESCRIBE TABLE")
        table = sql.rsplit("`", 2)[1]
        if table in unreadable:
            raise KyuubiQueryTimeout(1, elapsed_s=1)
        return pd.DataFrame({"col_name": columns[table], "data_type": "bigint"})

    def rows(kind: str, table: str) -> list[dict]:
        return [
            row for row in catalog_snapshot(source_db)[kind] if row["table"] == table
        ]

    def order_total_description() -> dict:
        return next(
            row
            for row in description_rows(source_db)["columns"]
            if row["key"] == (orders_schema, "orders", "total")
        )

    def embed(
        rows: list[dict], params: EmbedParams, *, label: str
    ) -> Iterator[pd.DataFrame]:
        if rows:
            vector = (
                [1.0, 0.0, 0.0] if params.model_name == "before" else [0.0, 1.0, 0.0]
            )
            yield pd.DataFrame(
                [
                    {**row, "metadata": {**row["metadata"], "embedding": vector}}
                    for row in rows
                ]
            )

    monkeypatch.setattr(catalog_embed_sync, "batch_embed_chunks", embed)
    monkeypatch.setattr(connector, "execute", execute)
    try:
        total_id = order_total_description()["id"]
        store().query_write(
            s.catalog_column.update()
            .where(s.catalog_column.c.id == total_id)
            .values(
                description="Curated total",
                source_description="Previous source comment",
            )
        )
        description = order_total_description()
        [orders] = rows("tables", "orders")
        order_cols = {row["column"]: row for row in rows("columns", "orders")}
        foreign_keys = catalog_snapshot(source_db)["foreign_keys"]
        assert orders["pk"] == ["order_id"] and foreign_keys
        assert catalog.tables(source_db) == {"customer", "orders", "legacy"}
        labels = [Labels.TABLE, Labels.COLUMN]
        assert (
            catalog_embed_sync.sync_catalog_embeddings(
                source_db, EmbedParams("before", "")
            )
            == 10
        )
        previous_vectors = catalog_vdb.fetch_rows_for_diff(source_db, labels)
        order_ids = {orders["id"], *(row["id"] for row in order_cols.values())}
        legacy_ids = {
            row["id"] for kind in ("tables", "columns") for row in rows(kind, "legacy")
        }
        columns["customer"].append("region")

        result = refresh_catalog(connector)
        assert result.unreadable_tables == {(orders_schema, "orders")}
        assert result.stored_unreadable_tables == {(orders_schema, "orders")}
        assert result.tables["table_name"].tolist() == ["customer"]
        assert catalog.tables(source_db) == {"customer", "orders"}
        assert "region" in catalog.columns(source_db, "customer")
        assert rows("tables", "orders") == [orders]
        assert {row["column"]: row for row in rows("columns", "orders")} == order_cols
        assert order_total_description() == description
        assert catalog_snapshot(source_db)["foreign_keys"] == foreign_keys
        assert (
            catalog_embed_sync.sync_catalog_embeddings(
                source_db, EmbedParams("after", "")
            )
            == 9
        )
        current_vectors = catalog_vdb.fetch_rows_for_diff(source_db, labels)
        assert legacy_ids.isdisjoint(current_vectors)
        # Rebuilt from the stored catalog under the new model, not left on the
        # old one.
        assert all(
            current_vectors[node] != previous_vectors[node]
            and all(model == "after" for _, model, _ in current_vectors[node])
            for node in order_ids
        )
        assert set(current_vectors) == {
            row["id"]
            for kind in ("tables", "columns")
            for row in catalog_snapshot(source_db)[kind]
        }
        [latest] = list_refreshes(source_db, 1)
        assert latest["report"]["unreadable_tables"] == [
            {"schema": orders_schema, "table": "orders"}
        ]
        assert not confirmed_empty_catalog(source_db)

        listing_failed = True
        with pytest.raises(
            IncompleteCatalogExtractionError, match="list.*" + orders_schema
        ):
            refresh_catalog(connector)
        assert list_refreshes(source_db, 1) == [latest]
        listing_failed = False

        unreadable.add("customer")
        assert refresh_catalog(connector).tables.empty
        assert catalog.tables(source_db) == {"customer", "orders"}
        assert not confirmed_empty_catalog(source_db)

        unreadable.clear()
        assert not refresh_catalog(connector).unreadable_tables
        assert rows("tables", "orders")[0]["id"] == orders["id"]
        assert {row["column"]: row["id"] for row in rows("columns", "orders")} == {
            name: row["id"] for name, row in order_cols.items()
        }
        assert "unreadable_tables" not in list_refreshes(source_db, 1)[0]["report"]

        listed[orders_schema].append("fresh")
        unreadable.add("fresh")
        result = refresh_catalog(connector)
        assert result.unreadable_tables == {(orders_schema, "fresh")}
        assert not result.stored_unreadable_tables
    finally:
        connector.close()


def test_refresh_lock_is_held_before_reading_the_source(
    source_db: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from auto_ontology.catalog import ingest
    from auto_ontology.connectors.base import SQLDatabase

    _ingest(source_db)
    extracted, release = Event(), Event()
    read_source = ingest.extract_tabular_db_data

    def pause_after_read(connector: SQLDatabase) -> dict:
        result = read_source(connector)
        if not extracted.is_set():
            extracted.set()
            assert release.wait(10), "timed out waiting for the overlapping refresh"
        return result

    monkeypatch.setattr(ingest, "extract_tabular_db_data", pause_after_read)
    with ThreadPoolExecutor(max_workers=1) as pool:
        earlier = pool.submit(_ingest, source_db)
        try:
            assert extracted.wait(10), "first refresh did not extract the catalog"
            _mutate(source_db, "CREATE TABLE shop.later (id integer)")
            with pytest.raises(RuntimeError, match="Catalog refresh already running"):
                _ingest(source_db)
        finally:
            release.set()
        earlier.result(timeout=10)

    _ingest(source_db)
    assert catalog.tables(source_db) == {"customer", "orders", "later"}


def test_the_refresh_lock_session_outlives_idle_timeouts(source_db: str) -> None:
    from auto_ontology.dal.catalog_refreshes import lock_refresh

    with lock_refresh(source_db) as lock:
        [(timeout,)] = lock.execute("SHOW idle_session_timeout").fetchall()
        parameters = lock.info.get_parameters()

    assert timeout == "0"
    assert parameters["keepalives"] == "1"
    assert parameters["keepalives_idle"] == "30"


def test_a_lost_refresh_cannot_overwrite_its_replacement(
    source_db: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from auto_ontology.catalog import ingest
    from auto_ontology.dal.catalog_refreshes import RefreshLockLost, key_checkpoint
    from auto_ontology.dal.session import store

    _ingest(source_db)
    sessions: list[int] = []
    publish = ingest.lock_catalog_publication
    write_catalog = ingest.populate_tabular_data

    def remember_session(
        connection: psycopg.Connection, name: str
    ) -> AbstractContextManager[None]:
        sessions.append(connection.info.backend_pid)
        return publish(connection, name)

    def replace_before_write(data: dict, num_workers: int, dialect: str) -> dict:
        if len(sessions) == 1:
            [terminated] = store().query_read(
                "SELECT pg_terminate_backend(:pid, 5000) AS terminated",
                {"pid": sessions[0]},
            )
            assert terminated["terminated"]
            _mutate(source_db, "CREATE TABLE shop.later (id integer)")
            with ThreadPoolExecutor(max_workers=1) as pool:
                pool.submit(_ingest, source_db).result(timeout=10)
        return write_catalog(data, num_workers=num_workers, dialect=dialect)

    monkeypatch.setattr(ingest, "lock_catalog_publication", remember_session)
    monkeypatch.setattr(ingest, "populate_tabular_data", replace_before_write)
    with pytest.raises(RefreshLockLost):
        _ingest(source_db)

    assert catalog.tables(source_db) == {"customer", "orders", "later"}
    assert key_checkpoint(source_db) is None


def test_replacement_waits_for_admitted_catalog_transactions(source_db: str) -> None:
    from auto_ontology.dal.catalog_refreshes import lock_refresh
    from auto_ontology.dal.catalog_review_lock import (
        CatalogReviewConflict,
        lock_catalog_publication,
        lock_review_sources,
    )
    from auto_ontology.dal.session import store, write_transaction
    from auto_ontology.infra.refresh_fence import (
        WRITE_BARRIER_NAMESPACE,
        inherit_refresh_fence,
    )

    admitted, finish_write, replacement_entered = Event(), Event(), Event()

    def write() -> None:
        with write_transaction():
            store().query_write("SELECT 1")
            admitted.set()
            assert finish_write.wait(10)

    def replace() -> None:
        with lock_refresh(source_db):
            replacement_entered.set()

    with ThreadPoolExecutor(max_workers=2) as pool:
        with lock_refresh(source_db) as lock:
            with lock_catalog_publication(lock, source_db):
                writer = pool.submit(inherit_refresh_fence(write))
                try:
                    assert admitted.wait(10)
                    [terminated] = store().query_read(
                        "SELECT pg_terminate_backend(:pid, 5000) AS terminated",
                        {"pid": lock.info.backend_pid},
                    )
                    assert terminated["terminated"]
                    lock.close()
                    with pytest.raises(CatalogReviewConflict), write_transaction():
                        lock_review_sources([source_db])

                    replacement = pool.submit(replace)
                    deadline = monotonic() + 5
                    while monotonic() < deadline:
                        if store().query_read(
                            """
                            SELECT 1 FROM pg_locks WHERE NOT granted
                              AND locktype = 'advisory' AND objsubid = 2
                              AND classid = CAST(:namespace AS oid)
                              AND objid = CAST(
                                  (CAST(hashtext(:name) AS bigint) & 4294967295) AS oid
                              )
                            """,
                            {"namespace": WRITE_BARRIER_NAMESPACE, "name": source_db},
                        ):
                            break
                        assert not replacement_entered.wait(0.02)
                    else:
                        pytest.fail("replacement did not wait for the admitted writer")
                finally:
                    finish_write.set()
        writer.result(timeout=5)
        replacement.result(timeout=5)
    assert replacement_entered.is_set()


def test_a_lost_refresh_lock_stops_the_refresh_before_reconciling(
    source_db: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from auto_ontology.catalog import ingest
    from auto_ontology.dal.catalog_refreshes import (
        RefreshLockLost,
        key_checkpoint,
        list_refreshes,
    )
    from auto_ontology.dal.semantic_reconciliation import pending_semantic_refreshes
    from auto_ontology.dal.session import store

    _ingest(source_db)
    [first] = list_refreshes(source_db, 1)
    queued = pending_semantic_refreshes(source_db)
    _mutate(source_db, "CREATE TABLE shop.invoice (invoice_id integer PRIMARY KEY)")
    sessions: list[psycopg.Connection] = []
    publish = ingest.lock_catalog_publication
    write_catalog = ingest.populate_tabular_data

    def remember_session(connection: psycopg.Connection, name: str):
        sessions.append(connection)
        return publish(connection, name)

    def drop_session_after_write(*args: object, **kwargs: object) -> dict:
        schemas = write_catalog(*args, **kwargs)
        store().query_read(
            "SELECT pg_terminate_backend(:pid)", {"pid": sessions[0].info.backend_pid}
        )
        return schemas

    with monkeypatch.context() as dropped:
        dropped.setattr(ingest, "lock_catalog_publication", remember_session)
        dropped.setattr(ingest, "populate_tabular_data", drop_session_after_write)
        with pytest.raises(RefreshLockLost):
            _ingest(source_db)

    assert "invoice" in catalog.tables(source_db)
    assert key_checkpoint(source_db) is not None
    assert pending_semantic_refreshes(source_db) == queued
    [latest] = list_refreshes(source_db, 1)
    assert latest["id"] == first["id"]

    _ingest(source_db)

    assert key_checkpoint(source_db) is None
    assert {job["name"] for job in pending_semantic_refreshes(source_db)} == {
        "customer",
        "orders",
        "invoice",
    }


def test_first_publication_recovers_its_queue_after_an_interrupted_write(
    source_db: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from auto_ontology.catalog import ingest
    from auto_ontology.dal.catalog_refreshes import key_checkpoint, list_refreshes
    from auto_ontology.dal.semantic_reconciliation import pending_semantic_refreshes

    write_catalog = ingest.populate_tabular_data

    def interrupt_after_write(*args: object, **kwargs: object) -> None:
        write_catalog(*args, **kwargs)
        raise RuntimeError("interrupted after catalog commit")

    with monkeypatch.context() as interrupted:
        interrupted.setattr(ingest, "populate_tabular_data", interrupt_after_write)
        with pytest.raises(RuntimeError, match="interrupted after catalog commit"):
            _ingest(source_db)

    assert catalog.tables(source_db) == {"customer", "orders"}
    assert key_checkpoint(source_db) is not None
    assert pending_semantic_refreshes(source_db) == []

    _ingest(source_db)

    assert key_checkpoint(source_db) is None
    pending = pending_semantic_refreshes(source_db)
    assert {job["name"] for job in pending} == {"customer", "orders"}
    [latest] = list_refreshes(source_db, 1)
    assert latest["report"]["semantic_reconciliation"] == {
        "status": "pending",
        "table_ids": sorted(job["table_id"] for job in pending),
    }


def test_first_compilation_retries_a_new_table_that_only_persisted_its_term(
    source_db: str, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    from auto_ontology.dal import schema as s
    from auto_ontology.dal.attributes import merge_column_attribute
    from auto_ontology.dal.datasources import fetch_all_tables_without_term
    from auto_ontology.dal.semantic_reconciliation import pending_semantic_refreshes
    from auto_ontology.dal.session import store, write_transaction
    from auto_ontology.dal.terms import upsert_table_term
    from auto_ontology.semantic import compile as compiler
    from auto_ontology.semantic import pipeline
    from auto_ontology.semantic.models import ProcessTableResult

    term_name = f"{source_db} customer"

    def cleanup() -> None:
        with write_transaction():
            store().query_write(
                s.column_attribute.delete().where(
                    s.column_attribute.c.term_name == term_name
                )
            )
            store().query_write(s.term.delete().where(s.term.c.name == term_name))

    request.addfinalizer(cleanup)
    _ingest(source_db)
    attempts = 0

    def visit(table: dict, _context: dict, **_kwargs: object) -> ProcessTableResult:
        nonlocal attempts
        if table["name"] == "customer":
            attempts += 1
            assert upsert_table_term(term_name, "Customer", table["id"]) is not None
            if attempts == 1:
                raise RuntimeError("interrupted after Term commit")
            assert merge_column_attribute(
                term_name=term_name,
                table_id=table["id"],
                source_column="customer_id",
                attr_name="Customer ID",
                datatype="integer",
            )
        return ProcessTableResult()

    monkeypatch.setattr(pipeline, "load_domain_summary", lambda _db: None)
    monkeypatch.setattr(pipeline, "is_flag_enabled", lambda _flag: False)
    monkeypatch.setattr(pipeline, "process_table", visit)
    monkeypatch.setattr(
        compiler, "_run_semantic_compilation", pipeline.compile_semantic_layer
    )
    with pytest.raises(pipeline.TableCompilationError, match="customer"):
        compiler.run_semantic_compilation(source_db)
    assert "customer" not in {
        row["name"] for row in fetch_all_tables_without_term(source_db)
    }
    assert {"customer", "orders"} == {
        row["name"] for row in pending_semantic_refreshes(source_db)
    }

    _ingest(source_db)
    assert compiler.run_semantic_compilation(source_db) == 2
    assert attempts == 2
    assert pending_semantic_refreshes(source_db) == []


@pytest.mark.parametrize("exclude_all", [False, True])
def test_a_confirmed_empty_source_removes_all_tables_and_records_the_refresh(
    source_db: str, exclude_all: bool
) -> None:
    from auto_ontology.dal.catalog_refreshes import (
        confirmed_empty_catalog,
        key_checkpoint,
        list_refreshes,
    )

    _ingest(source_db)
    assert not confirmed_empty_catalog(source_db)
    assert catalog.tables(source_db) == {"customer", "orders"}

    if not exclude_all:
        _mutate(source_db, "DROP TABLE shop.orders", "DROP TABLE shop.customer")
    _ingest(source_db, deny=".*" if exclude_all else None)

    assert catalog.tables(source_db) == set()
    assert confirmed_empty_catalog(source_db)
    assert key_checkpoint(source_db) is None
    [latest] = list_refreshes(source_db, 1)
    assert latest["report"]["catalog_empty"] is True
    assert latest["report"]["tables"]["removed"] == [
        {"schema": "shop", "table": "customer"},
        {"schema": "shop", "table": "orders"},
    ]

    # Emptiness remains confirmed on an unchanged refresh and is superseded
    # when the source scope has a table to ingest again.
    _ingest(source_db, deny=".*" if exclude_all else None)
    assert confirmed_empty_catalog(source_db)
    if not exclude_all:
        _mutate(source_db, "CREATE TABLE shop.customer (id integer)")
    _ingest(source_db)
    assert "customer" in catalog.tables(source_db)
    assert not confirmed_empty_catalog(source_db)


@pytest.mark.parametrize("exclude_all", [False, True], ids=["drop", "deny-all"])
def test_empty_refresh_retires_catalog_vectors_without_stale_sync_restoring_them(
    source_db: str,
    other_source_db: str,
    monkeypatch: pytest.MonkeyPatch,
    exclude_all: bool,
) -> None:
    import pandas as pd

    from auto_ontology.catalog.constants import Labels
    from auto_ontology.dal.catalog_refreshes import catalog_snapshot
    from auto_ontology.infra.postgres import get_postgres_connection_string
    from auto_ontology.utils import catalog_embed_sync
    from auto_ontology.utils.embedding import EmbedParams
    from auto_ontology.vdb.postgres import PostgresVDB

    _ingest(source_db)
    _ingest(other_source_db)
    snapshot = catalog_snapshot(source_db)
    control_snapshot = catalog_snapshot(other_source_db)
    inventory = [
        (row["id"], label, source_db)
        for kind, label in (("tables", Labels.TABLE), ("columns", Labels.COLUMN))
        for row in snapshot[kind]
    ]
    control_id = control_snapshot["tables"][0]["id"]
    dsn = get_postgres_connection_string()
    vdb = PostgresVDB(
        connection_string=dsn,
        schema_name="vdb",
        collection_name=source_db,
        vector_size=3,
    )
    monkeypatch.setattr(catalog_embed_sync, "get_data_vdb", lambda: vdb)
    labels = [Labels.TABLE, Labels.COLUMN]
    try:
        assert (
            vdb.run(
                [
                    {
                        "text": node_id,
                        "metadata": {
                            "id": node_id,
                            "label": label,
                            "database_name": database,
                            "embedding": [1.0, 0.0, 0.0],
                        },
                    }
                    for node_id, label, database in [
                        *inventory,
                        (control_id, Labels.TABLE, other_source_db),
                    ]
                ],
                upsert=True,
            )
            == len(inventory) + 1
        )
        assert set(vdb.fetch_rows_for_diff(source_db, labels)) == {
            node_id for node_id, _, _ in inventory
        }
        control_before = vdb.fetch_rows_for_diff(other_source_db, labels)
        assert set(control_before) == {control_id}
        requested, resume = Event(), Event()

        def delayed_embeddings(
            rows: list[dict], _params: EmbedParams, *, label: str
        ) -> Iterator[pd.DataFrame]:
            assert rows and label == source_db
            requested.set()
            assert resume.wait(10), "the newer catalog never finished"
            yield pd.DataFrame(
                [
                    {**row, "metadata": {**row["metadata"], "embedding": [1, 0, 0]}}
                    for row in rows
                ]
            )

        monkeypatch.setattr(
            catalog_embed_sync, "batch_embed_chunks", delayed_embeddings
        )
        params = EmbedParams("fixture", "unused")
        with ThreadPoolExecutor(max_workers=1) as pool:
            old_sync = pool.submit(
                catalog_embed_sync.sync_catalog_embeddings, source_db, params
            )
            try:
                assert requested.wait(5), "the old sync did not reach embedding"
                if not exclude_all:
                    _mutate(
                        source_db, "DROP TABLE shop.orders", "DROP TABLE shop.customer"
                    )
                _ingest(source_db, deny=".*" if exclude_all else None)
                assert catalog.tables(source_db) == set()
                assert (
                    catalog_embed_sync.sync_catalog_embeddings(source_db, params) == 0
                )
                assert vdb.fetch_rows_for_diff(source_db, labels) == {}
            finally:
                resume.set()
            old_writes = old_sync.result(timeout=10)

        assert vdb.fetch_rows_for_diff(source_db, labels) == {}
        assert old_writes == 0
        assert vdb.fetch_rows_for_diff(other_source_db, labels) == control_before
        assert catalog_snapshot(other_source_db) == control_snapshot

        if exclude_all:
            _mutate(source_db, "DROP TABLE shop.orders", "DROP TABLE shop.customer")
        _mutate(source_db, "CREATE TABLE shop.replacement (id integer)")
        _ingest(source_db)
        replacement = catalog_snapshot(source_db)
        assert catalog_embed_sync.sync_catalog_embeddings(source_db, params) == 2
        assert set(vdb.fetch_rows_for_diff(source_db, labels)) == {
            row["id"] for kind in ("tables", "columns") for row in replacement[kind]
        }
    finally:
        vdb.close()
        with psycopg.connect(dsn) as pg:
            pg.execute(
                psycopg.sql.SQL("DROP TABLE IF EXISTS {}").format(
                    psycopg.sql.Identifier(vdb.schema_name, vdb.collection_name)
                )
            )


def test_newly_denied_table_is_removed_from_the_catalog(source_db: str) -> None:
    """Adding a denylist must evict what it excludes, not just stop adding it.

    The operator's reason for excluding a table is that querying it fails, so
    leaving the already-ingested copy behind would keep retrieval offering it
    and change nothing they could observe.
    """
    _ingest(source_db)
    assert catalog.tables(source_db) == {"customer", "orders"}

    _ingest(source_db, deny="^orders$")

    assert catalog.tables(source_db) == {"customer"}
    assert catalog.columns(source_db, "orders") == set()


def test_dropped_table_takes_its_columns_with_it(source_db: str) -> None:
    _ingest(source_db)
    _mutate(source_db, "DROP TABLE shop.orders")
    _ingest(source_db)

    assert catalog.columns(source_db, "orders") == set()


def test_added_column_appears(source_db: str) -> None:
    _ingest(source_db)
    _mutate(source_db, "ALTER TABLE shop.customer ADD COLUMN phone varchar(40)")
    _ingest(source_db)

    assert "phone" in catalog.columns(source_db, "customer")


def test_dropped_column_is_removed(source_db: str) -> None:
    _ingest(source_db)
    _mutate(source_db, "ALTER TABLE shop.customer DROP COLUMN email")
    _ingest(source_db)

    assert catalog.columns(source_db, "customer") == {"customer_id", "name"}


def test_renamed_column_is_add_plus_drop(source_db: str) -> None:
    """Rename is indistinguishable from drop+add at the catalog level.

    Worth pinning: it means any curation attached to the old column — a
    description, a ColumnAttribute — does not follow the rename.
    """
    _ingest(source_db)
    _mutate(source_db, "ALTER TABLE shop.customer RENAME COLUMN email TO contact")
    _ingest(source_db)

    names = catalog.columns(source_db, "customer")
    assert "contact" in names
    assert "email" not in names


def test_changed_column_type_is_updated_in_place(source_db: str) -> None:
    """The column keeps its identity; only data_type changes."""
    _ingest(source_db)
    before_id = catalog.column_property(source_db, "customer", "name", "id")
    assert (
        catalog.column_property(source_db, "customer", "name", "data_type")
        == "character varying"
    )

    _mutate(source_db, "ALTER TABLE shop.customer ALTER COLUMN name TYPE text")
    _ingest(source_db)

    assert catalog.column_property(source_db, "customer", "name", "data_type") == "text"
    assert catalog.column_property(source_db, "customer", "name", "id") == before_id, (
        "the column was recreated rather than updated; anything referencing its "
        "id would now dangle"
    )


@pytest.mark.parametrize("tag_during_refresh", [False, True])
def test_refresh_preserves_manual_tags_on_generated_metrics(
    source_db: str, monkeypatch: pytest.MonkeyPatch, tag_during_refresh: bool
) -> None:
    from sqlalchemy import select

    from auto_ontology.catalog import ingest
    from auto_ontology.dal import schema as s
    from auto_ontology.dal.catalog_refreshes import catalog_snapshot, list_refreshes
    from auto_ontology.dal.session import store
    from auto_ontology.dal.tags import TARGET_SQL_ATTRIBUTE, attach_tag, create_tag
    from auto_ontology.dal.terms import upsert_table_term
    from auto_ontology.semantic.constants import SQL_ATTR_SOURCE_TABLE

    _ingest(source_db)
    snapshot = catalog_snapshot(source_db)
    table_id = next(
        row["id"] for row in snapshot["tables"] if row["table"] == "customer"
    )
    column_id = next(
        row["id"]
        for row in snapshot["columns"]
        if row["table_id"] == table_id and row["column"] == "name"
    )
    term_id, _ = upsert_table_term(f"Customer {source_db}", "", table_id)
    expression = f"SELECT length(name) FROM shop.customer /* {source_db} */"
    [query] = store().query_write(
        s.sql_query.insert()
        .values(sql_full_query=expression)
        .returning(s.sql_query.c.id)
    )
    store().query_write(
        s.sql_query__column.insert().values(
            sql_query_id=query["id"], column_id=column_id
        )
    )
    tag = create_tag(name=f"Important {source_db}")
    attributes = []
    try:
        for metric in ("curated", "disposable"):
            [row] = store().query_write(
                s.sql_attribute.insert()
                .values(
                    name=f"{metric} {source_db}",
                    expression=expression,
                    source=SQL_ATTR_SOURCE_TABLE,
                )
                .returning(s.sql_attribute.c.id)
            )
            attr_id = row["id"]
            attributes.append(attr_id)
            store().query_write(
                s.sql_attribute__term.insert().values(
                    attribute_id=attr_id, term_id=term_id
                )
            )
            store().query_write(
                s.sql_attribute__sql.insert().values(
                    attribute_id=attr_id, sql_query_id=query["id"]
                )
            )

        def apply_manual_tag() -> None:
            assert attach_tag(
                tag_id=tag["id"],
                kind=TARGET_SQL_ATTRIBUTE,
                item_id=attributes[0],
                tagged_by="reviewer",
            )

        if tag_during_refresh:
            retire = ingest.retire_generated_sql

            def tag_then_retire(candidates: list[dict]) -> list[str]:
                assert {c["id"] for c in candidates} == set(attributes)
                apply_manual_tag()
                return retire(candidates)

            monkeypatch.setattr(ingest, "retire_generated_sql", tag_then_retire)
        else:
            apply_manual_tag()
        _mutate(source_db, "ALTER TABLE shop.customer ALTER COLUMN name TYPE text")
        _ingest(source_db)

        [latest] = list_refreshes(source_db, 1)
        assert latest["report"]["retired_generated"]["sql_attributes"] == [
            attributes[1]
        ]
        [target] = store().query_read(
            select(s.tag_target.c.sql_attribute_id, s.tag_target.c.tagged_by).where(
                s.tag_target.c.tag_id == tag["id"]
            )
        )
        assert target == {"sql_attribute_id": attributes[0], "tagged_by": "reviewer"}
    finally:
        store().query_write(s.tag.delete().where(s.tag.c.id == tag["id"]))
        store().query_write(
            s.sql_attribute.delete().where(s.sql_attribute.c.id.in_(attributes))
        )
        store().query_write(s.term.delete().where(s.term.c.id == term_id))
        store().query_write(s.sql_query.delete().where(s.sql_query.c.id == query["id"]))


def test_added_then_dropped_table_leaves_no_trace(source_db: str) -> None:
    _ingest(source_db)
    baseline = catalog.entity_counts(source_db)

    _mutate(source_db, "CREATE TABLE shop.temp_thing (id integer PRIMARY KEY)")
    _ingest(source_db)
    assert "temp_thing" in catalog.tables(source_db)

    _mutate(source_db, "DROP TABLE shop.temp_thing")
    _ingest(source_db)

    assert "temp_thing" not in catalog.tables(source_db)
    assert catalog.entity_counts(source_db) == baseline


def test_new_schema_is_picked_up(source_db: str) -> None:
    _ingest(source_db)
    _mutate(
        source_db,
        "CREATE SCHEMA warehouse",
        "CREATE TABLE warehouse.stock (sku text PRIMARY KEY, qty integer)",
    )
    _ingest(source_db)

    assert "stock" in catalog.tables(source_db)


def test_foreign_key_survives_reingest(source_db: str) -> None:
    _ingest(source_db)
    _ingest(source_db)

    assert catalog.foreign_keys(source_db) == {("customer_id", "customer_id")}


def test_case_distinct_schemas_survive_reingestion(source_db: str) -> None:
    from auto_ontology.catalog.store.schemas import get_schemas_ids_and_names
    from auto_ontology.dal.session import store

    _mutate(
        source_db,
        'CREATE SCHEMA "Sales"',
        'CREATE TABLE "Sales".upper_orders (id integer)',
    )
    _ingest(source_db)
    database_id = store().query_read(
        "SELECT id FROM catalog_database WHERE name = :name", {"name": source_db}
    )[0]["id"]
    before = {
        row["schema_name"]: row["schema_id"]
        for row in get_schemas_ids_and_names(database_id)
    }
    _ingest(source_db)
    unchanged = {
        row["schema_name"]: row["schema_id"]
        for row in get_schemas_ids_and_names(database_id)
    }
    assert unchanged == before

    _mutate(
        source_db, "CREATE SCHEMA sales", "CREATE TABLE sales.lower_orders (id integer)"
    )
    _ingest(source_db)
    both = {
        row["schema_name"]: row["schema_id"]
        for row in get_schemas_ids_and_names(database_id)
    }
    assert both["Sales"] == before["Sales"]
    assert both["Sales"] != both["sales"]
    assert {"upper_orders", "lower_orders"} <= catalog.tables(source_db)

    _mutate(source_db, 'DROP SCHEMA "Sales" CASCADE')
    _ingest(source_db)
    after = {
        row["schema_name"]: row["schema_id"]
        for row in get_schemas_ids_and_names(database_id)
    }
    assert "Sales" not in after
    assert after["sales"] == both["sales"]
    assert "upper_orders" not in catalog.tables(source_db)
    assert "lower_orders" in catalog.tables(source_db)
