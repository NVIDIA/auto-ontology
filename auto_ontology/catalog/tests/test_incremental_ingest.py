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


def test_catalog_refresh_keeps_curated_search_text(
    source_db: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from auto_ontology.connectors.registry import create_connector
    from auto_ontology.dal import schema as s
    from auto_ontology.dal.datasources import (
        fetch_node_properties_by_id,
        fetch_parent_table_id_for_column,
        patch_catalog_node,
    )
    from auto_ontology.dal.session import store
    from auto_ontology.dal.tags import PII_TAG_NAME, get_or_create_tag
    from auto_ontology.ingestion_service import ingest
    from auto_ontology.server.datasources.service import update_node_properties
    from auto_ontology.utils import embedding
    from auto_ontology.utils.sample_values import parse_sample_values

    table_description = "reviewed customer registry"
    column_description = "certified display name"
    sample = "manual example 456"
    sensitive = "synthetic sensitive value"
    params = embedding.EmbedParams("fixture", "http://example.invalid")
    monkeypatch.setattr(ingest, "get_embed_params", lambda: params)
    monkeypatch.setattr(ingest, "is_flag_enabled", lambda key: False)
    monkeypatch.setattr(
        embedding,
        "embed_texts",
        lambda texts, *_a, **_kw: [[0.25] * 2048 for _ in texts],
    )

    def indexed_text() -> dict[str, str]:
        with psycopg.connect(_pg_dsn(os.environ["POSTGRES_DATABASE"])) as conn:
            return dict(
                conn.execute(
                    "SELECT langchain_metadata ->> 'id', content "
                    "FROM vdb.data_objects_layer WHERE database_name = %s",
                    (source_db,),
                ).fetchall()
            )

    with create_connector(_pg_dsn(source_db)) as connector:
        ingest.run_ingest(connector)
        name_id = catalog.column_property(source_db, "customer", "name", "id")
        email_id = catalog.column_property(source_db, "customer", "email", "id")
        table_id = fetch_parent_table_id_for_column(name_id)
        assert table_id is not None
        update_node_properties(table_id, {"description": table_description})
        update_node_properties(
            name_id, {"description": column_description, "sample_values": [sample]}
        )
        # A sample persisted before tagging must never enter the refreshed index.
        patch_catalog_node(email_id, {"sample_values": [sensitive]})
        pii_tag = get_or_create_tag(name=PII_TAG_NAME)
        store().query_write(
            s.tag_target.insert().values(tag_id=pii_tag["id"], column_id=email_id)
        )
        before = indexed_text()
        assert table_description in before[table_id]
        assert column_description in before[name_id] and sample in before[name_id]

        ingest.run_ingest(connector)
        after = indexed_text()
        table = fetch_node_properties_by_id(table_id, "Table")
        name = fetch_node_properties_by_id(name_id, "Column")
        email = fetch_node_properties_by_id(email_id, "Column")

    assert table is not None and table["description"] == table_description
    assert name is not None and name["description"] == column_description
    assert parse_sample_values(name["sample_values"]) == [sample]
    assert email is not None and parse_sample_values(email["sample_values"]) == [
        sensitive
    ]
    assert set(after) == set(before) and len(after) == 8
    assert table_description in after[table_id]
    assert (
        column_description in after[table_id] and column_description in after[name_id]
    )
    assert sample in after[name_id]
    assert sensitive not in after[email_id]

    def fail_catalog_lookup(*_args):
        raise RuntimeError("fixture: curated catalog lookup unavailable")

    monkeypatch.setattr(
        ingest, "fetch_tables_and_columns_by_node_ids", fail_catalog_lookup
    )
    with create_connector(_pg_dsn(source_db)) as connector:
        with pytest.raises(RuntimeError, match="curated catalog lookup unavailable"):
            ingest.run_ingest(connector)
    assert indexed_text() == after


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
