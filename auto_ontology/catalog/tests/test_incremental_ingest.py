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

import pytest

pytest.importorskip("psycopg")
import psycopg  # noqa: E402

from auto_ontology.catalog.tests import catalog_inspector as catalog  # noqa: E402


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
def source_db():
    """A throwaway source database this test may freely mutate."""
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

    yield name

    catalog.wipe(name)
    admin = psycopg.connect(_pg_dsn("postgres"), autocommit=True, connect_timeout=5)
    try:
        admin.execute(
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
            "WHERE datname = %s AND pid <> pg_backend_pid()",
            (name,),
        )
        admin.execute(f'DROP DATABASE IF EXISTS "{name}"')
    finally:
        admin.close()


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


def test_saved_sql_server_refresh_rechecks_scope_after_extraction(
    source_db: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    from auto_ontology.catalog import ingest
    from auto_ontology.catalog.extract import data_for_populate_tabular
    from auto_ontology.connectors import registry
    from auto_ontology.connectors.mssql import MSSQLDatabase
    from auto_ontology.dal.connections import insert_connection

    saved = {
        "type": "mssql",
        "database": source_db,
        "host": "db.example.com",
        "user": "reader",
        "password": "secret",
        "schemas": ["shop"],
    }
    insert_connection(database_name=source_db, connection=json.dumps(saved))
    monkeypatch.setattr(MSSQLDatabase, "ping", lambda self: None)
    loaded = []
    assert registry._load_connector(
        registry._Source(source_db), loaded, connection=saved
    )
    [older] = loaded

    # Use the fixture's real table and column frames as the SQL Server result.
    pg = registry.create_connector(_pg_dsn(source_db))
    try:
        data = data_for_populate_tabular(pg)
    finally:
        pg.close()
    with monkeypatch.context() as initial:
        initial.setattr(ingest, "extract_tabular_db_data", lambda _: data)
        ingest.ingest_catalog(older)
    assert catalog.tables(source_db) == {"customer", "orders"}

    # The first connector still holds that nonempty result when the new
    # settings and narrower nonempty catalog land.
    narrowed = {**saved, "table_deny_regex": "^orders$"}
    insert_connection(database_name=source_db, connection=json.dumps(narrowed))
    _ingest(source_db, deny="^orders$")
    assert catalog.tables(source_db) == {"customer"}
    monkeypatch.setattr(ingest, "extract_tabular_db_data", lambda _: data)
    with pytest.raises(RuntimeError, match="stale SQL Server catalog write"):
        ingest.ingest_catalog(older)
    assert catalog.tables(source_db) == {"customer"}


def test_saved_sql_server_empty_selection_reconciles_under_one_lock(
    source_db: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json
    from auto_ontology.catalog import ingest_catalog
    from auto_ontology.connectors import registry
    from auto_ontology.connectors.mssql import MSSQLDatabase
    from auto_ontology.dal.connections import insert_connection, list_connections

    _ingest(source_db)
    saved = {
        "type": "mssql",
        "database": source_db,
        "host": "db.example.com",
        "user": "reader",
        "password": "secret",
        "schemas": ["hidden"],
        "scope_version": "rev-1",
    }
    insert_connection(database_name=source_db, connection=json.dumps(saved))
    monkeypatch.setattr(MSSQLDatabase, "ping", lambda self: None)
    loaded = []
    assert registry._load_connector(
        registry._Source(source_db), loaded, connection=saved
    )
    [db] = loaded
    monkeypatch.setattr(db, "_list_user_schemas", lambda: ["shop"])
    tables, columns = ingest_catalog(db)
    assert tables.empty and columns.empty
    assert catalog.tables(source_db) == set()
    assert list_connections(database_name=source_db) == [saved]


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


def test_filtered_sql_server_empty_refresh_removes_stale_catalog(
    source_db: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock

    from auto_ontology.catalog.extract import IncompleteCatalogExtractionError
    from auto_ontology.connectors.mssql import MSSQLDatabase
    from auto_ontology.ingestion_service import ingest
    from auto_ontology.utils import catalog_embed_sync
    from auto_ontology.dal.session import store

    _ingest(source_db)
    assert catalog.tables(source_db) == {"customer", "orders"}
    monkeypatch.setattr(MSSQLDatabase, "ping", lambda self: None)
    db = MSSQLDatabase(
        f"mssql://user:secret@db.example.com/{source_db}", schemas=["hidden"]
    )
    monkeypatch.setattr(ingest, "is_flag_enabled", lambda key: False)
    monkeypatch.setattr(ingest, "get_embed_params", lambda: {})
    vdb = Mock()
    vdb.fetch_rows_for_diff.return_value = {"stale-table": [], "stale-column": []}
    monkeypatch.setattr(catalog_embed_sync, "get_data_vdb", lambda: vdb)

    def unavailable() -> list[str]:
        raise RuntimeError("catalog offline")

    monkeypatch.setattr(db, "_list_user_schemas", unavailable)
    with pytest.raises(RuntimeError, match="catalog offline"):
        ingest.run_ingest(db)
    assert catalog.tables(source_db) == {"customer", "orders"}
    vdb.delete_by_ids.assert_not_called()

    monkeypatch.setattr(db, "_list_user_schemas", lambda: ["shop"])
    with monkeypatch.context() as partial:
        partial.setattr(db, "get_tables", lambda: None)
        with pytest.raises(IncompleteCatalogExtractionError):
            ingest.run_ingest(db)
    assert catalog.tables(source_db) == {"customer", "orders"}
    vdb.delete_by_ids.assert_not_called()
    ingest.run_ingest(db)
    assert catalog.tables(source_db) == set()
    assert catalog.entity_counts(source_db) == {"Schema": 0, "Table": 0, "Column": 0}
    assert store().query_read(
        "SELECT 1 FROM catalog_database WHERE name = :name", {"name": source_db}
    )
    vdb.fetch_rows_for_diff.assert_called_once_with(
        source_db, catalog_embed_sync._LABELS
    )
    vdb.delete_by_ids.assert_called_once_with(["stale-column", "stale-table"])
    vdb.fetch_rows_for_diff.return_value = {}
    ingest.run_ingest(db)
    assert catalog.tables(source_db) == set()


def test_stale_empty_sql_server_refresh_cannot_erase_widened_scope(
    source_db: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An older empty-scope refresh must not wipe a catalog published under a newer config."""
    import json
    from unittest.mock import Mock

    from auto_ontology.connectors import registry
    from auto_ontology.connectors.mssql import MSSQLDatabase
    from auto_ontology.dal.connections import insert_connection
    from auto_ontology.ingestion_service import ingest
    from auto_ontology.utils import catalog_embed_sync

    _ingest(source_db)
    assert catalog.tables(source_db) == {"customer", "orders"}

    narrow = {
        "type": "mssql",
        "host": "db.example.com",
        "port": "1433",
        "user": "user",
        "password": "secret",
        "database": source_db,
        "schemas": ["hidden"],
        "scope_version": "rev-1",
    }
    insert_connection(connection=json.dumps(narrow), database_name=source_db)

    monkeypatch.setattr(MSSQLDatabase, "ping", lambda self: None)
    monkeypatch.setattr(ingest, "is_flag_enabled", lambda key: False)
    monkeypatch.setattr(ingest, "get_embed_params", lambda: {})
    vdb = Mock()
    vdb.fetch_rows_for_diff.return_value = {"live-table": [], "live-column": []}
    monkeypatch.setattr(catalog_embed_sync, "get_data_vdb", lambda: vdb)

    # Simulate an ingest run that captured the narrow rev-1 scope.
    stale_connector = MSSQLDatabase(
        f"mssql://user:secret@db.example.com/{source_db}", schemas=["hidden"]
    )
    stale_connector.authorized_scope_token = registry.connection_scope_token(narrow)
    monkeypatch.setattr(stale_connector, "_list_user_schemas", lambda: ["shop"])

    # Before the stale run commits, the operator widens the connection (rev-2).
    widened = {**narrow, "schemas": [], "scope_version": "rev-2"}
    insert_connection(connection=json.dumps(widened), database_name=source_db)

    # Stale empty run finishes after the widened scope is active: must be fenced.
    with pytest.raises(registry.StaleScopeError):
        ingest.run_ingest(stale_connector)
    assert catalog.tables(source_db) == {"customer", "orders"}
    vdb.delete_by_ids.assert_not_called()

    # Even if the operator later narrows back to ["hidden"] (ABA: rev-3), the
    # rev-1 connector is still fenced because its saved version is superseded.
    renarrowed = {**narrow, "schemas": ["hidden"], "scope_version": "rev-3"}
    insert_connection(connection=json.dumps(renarrowed), database_name=source_db)
    with pytest.raises(registry.StaleScopeError):
        ingest.run_ingest(stale_connector)
    assert catalog.tables(source_db) == {"customer", "orders"}
    vdb.delete_by_ids.assert_not_called()

    # A saved SQL Server login change (without changing filters) also fences the
    # earlier login's delayed empty refresh even if the scope_version were equal.
    new_login = {**renarrowed, "user": "privileged_reader"}
    insert_connection(connection=json.dumps(new_login), database_name=source_db)
    old_login_connector = MSSQLDatabase(
        f"mssql://user:secret@db.example.com/{source_db}", schemas=["hidden"]
    )
    old_login_connector.authorized_scope_token = registry.connection_scope_token(
        renarrowed
    )
    monkeypatch.setattr(old_login_connector, "_list_user_schemas", lambda: ["shop"])
    with pytest.raises(registry.StaleScopeError):
        ingest.run_ingest(old_login_connector)
    assert catalog.tables(source_db) == {"customer", "orders"}
    vdb.delete_by_ids.assert_not_called()

    # A fresh connector carrying the current token IS authorized to clear.
    current_connector = MSSQLDatabase(
        f"mssql://privileged_reader:secret@db.example.com/{source_db}",
        schemas=["hidden"],
    )
    current_connector.authorized_scope_token = registry.connection_scope_token(
        new_login
    )
    monkeypatch.setattr(current_connector, "_list_user_schemas", lambda: ["shop"])
    ingest.run_ingest(current_connector)
    assert catalog.tables(source_db) == set()
    vdb.delete_by_ids.assert_called_once_with(["live-column", "live-table"])

    # After the contraction emptied the catalog, an older non-empty refresh
    # captured under the prior widened scope must NOT republish excluded tables.
    stale_non_empty = registry.create_connector(_pg_dsn(source_db))
    stale_non_empty.authorized_scope_token = registry.connection_scope_token(widened)
    try:
        with pytest.raises(registry.StaleScopeError):
            ingest.run_ingest(stale_non_empty)
    finally:
        stale_non_empty.close()
    assert catalog.tables(source_db) == set()


def test_interrupted_empty_sql_server_cleanup_is_reconciled_by_unfiltered_successor(
    source_db: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Crash after empty catalog commit leaves a durable marker reconciled by current revision."""
    import json
    from unittest.mock import Mock

    import pandas as pd

    from auto_ontology.catalog.store.empty_cleanup import (
        has_pending_empty_vector_cleanup,
    )
    from auto_ontology.connectors import registry
    from auto_ontology.connectors.mssql import MSSQLDatabase
    from auto_ontology.dal.connections import insert_connection
    from auto_ontology.ingestion_service import ingest
    from auto_ontology.utils import catalog_embed_sync

    _ingest(source_db)
    assert catalog.tables(source_db) == {"customer", "orders"}

    narrow = {
        "type": "mssql",
        "host": "db.example.com",
        "port": "1433",
        "user": "reader",
        "password": "secret",
        "database": source_db,
        "schemas": ["hidden"],
        "scope_version": "rev-1",
    }
    insert_connection(connection=json.dumps(narrow), database_name=source_db)

    monkeypatch.setattr(MSSQLDatabase, "ping", lambda self: None)
    monkeypatch.setattr(ingest, "is_flag_enabled", lambda key: False)
    monkeypatch.setattr(ingest, "get_embed_params", lambda: {})

    vdb = Mock()
    vdb.fetch_rows_for_diff.return_value = {"stranded-table": [], "stranded-col": []}
    vdb.delete_by_ids.side_effect = RuntimeError("vdb outage")
    monkeypatch.setattr(catalog_embed_sync, "get_data_vdb", lambda: vdb)

    rev1_connector = MSSQLDatabase(
        f"mssql://reader:secret@db.example.com/{source_db}", schemas=["hidden"]
    )
    rev1_connector.authorized_scope_token = registry.connection_scope_token(narrow)
    monkeypatch.setattr(rev1_connector, "_list_user_schemas", lambda: ["shop"])

    # rev-1 commits schema deletion + pending cleanup marker, then stops on VDB outage.
    with pytest.raises(RuntimeError, match="vdb outage"):
        ingest.run_ingest(rev1_connector)
    assert catalog.tables(source_db) == set()
    assert has_pending_empty_vector_cleanup(source_db) is True

    # VDB recovers, and admin clears filters (rev-2) while source still exposes no tables.
    vdb.delete_by_ids.side_effect = None
    vdb.delete_by_ids.reset_mock()
    vdb.fetch_rows_for_diff.reset_mock()
    cleared = {**narrow, "schemas": [], "scope_version": "rev-2"}
    insert_connection(connection=json.dumps(cleared), database_name=source_db)

    # Superseded rev-1 still has no authority over rev-2 and leaves the marker intact.
    with pytest.raises(registry.StaleScopeError):
        catalog_embed_sync.sync_catalog_embeddings(
            source_db,
            {},
            confirmed_empty=True,
            authorized_scope_token=rev1_connector.authorized_scope_token,
        )
    vdb.delete_by_ids.assert_not_called()
    assert has_pending_empty_vector_cleanup(source_db) is True

    # Current unfiltered rev-2 run sees 0 tables (authoritative_empty_scope is False),
    # reconciles the recorded unfinished cleanup, deletes stranded vectors, and clears marker.
    rev2_connector = MSSQLDatabase(f"mssql://reader:secret@db.example.com/{source_db}")
    assert rev2_connector.authoritative_empty_scope is False
    rev2_connector.authorized_scope_token = registry.connection_scope_token(cleared)
    monkeypatch.setattr(rev2_connector, "get_tables", lambda: pd.DataFrame())
    monkeypatch.setattr(rev2_connector, "get_columns", lambda: pd.DataFrame())
    monkeypatch.setattr(rev2_connector, "get_views", lambda: pd.DataFrame())
    monkeypatch.setattr(rev2_connector, "get_queries", lambda: pd.DataFrame())
    monkeypatch.setattr(rev2_connector, "get_pks", lambda: pd.DataFrame())
    monkeypatch.setattr(rev2_connector, "get_fks", lambda: pd.DataFrame())
    monkeypatch.setattr(rev2_connector, "get_partition_columns", lambda: None)

    ingest.run_ingest(rev2_connector)
    vdb.delete_by_ids.assert_called_once_with(["stranded-col", "stranded-table"])
    assert has_pending_empty_vector_cleanup(source_db) is False

    # A later ordinary empty pass sees no pending marker and does not touch VDB again.
    vdb.fetch_rows_for_diff.reset_mock()
    vdb.delete_by_ids.reset_mock()
    ingest.run_ingest(rev2_connector)
    vdb.fetch_rows_for_diff.assert_not_called()
    vdb.delete_by_ids.assert_not_called()


def test_older_nonempty_extraction_cannot_overwrite_newer_nonempty_scope(
    source_db: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pause the first refresh after extraction and complete a narrower one."""
    import json

    from auto_ontology.catalog import ingest_catalog
    from auto_ontology.catalog.extract import data_for_populate_tabular
    from auto_ontology.catalog.write import populate_tabular_data
    from auto_ontology.connectors import registry
    from auto_ontology.dal.connections import insert_connection

    saved = {
        "database": source_db,
        "type": "postgresql",
        "user": os.environ["POSTGRES_USER"],
        "password": os.environ["POSTGRES_PASSWORD"],
        "host": os.environ["POSTGRES_HOST"],
        "port": os.environ["POSTGRES_PORT"],
        "scope_version": "rev-1",
    }
    insert_connection(connection=json.dumps(saved), database_name=source_db)
    loaded = []
    source = registry._Source(source_db)
    assert registry._load_connector(source, loaded, connection=saved)
    [older] = loaded
    try:
        stale = data_for_populate_tabular(older)
        assert set(stale["tables"]["table_name"]) == {"customer", "orders"}
        current = {**saved, "scope_version": "rev-2", "table_deny_regex": "^orders$"}
        insert_connection(connection=json.dumps(current), database_name=source_db)

        # A retry must use the filter and revision from the same current record.
        monkeypatch.setattr(registry, "_connectors", [])
        monkeypatch.setattr(registry, "_pending", [source])
        monkeypatch.setattr(registry, "_retry_after", 0.0)
        registry._retry_connectors([source], registry._cache_generation, set())
        [newer] = registry.get_connectors()
        try:
            assert newer.authorized_scope_token == registry.connection_scope_token(
                current
            )
            ingest_catalog(newer)
        finally:
            newer.close()
        assert catalog.tables(source_db) == {"customer"}
        with pytest.raises(registry.StaleScopeError, match="stale catalog write"):
            populate_tabular_data(stale, num_workers=1, dialect=older.dialect)
        assert catalog.tables(source_db) == {"customer"}
    finally:
        older.close()
