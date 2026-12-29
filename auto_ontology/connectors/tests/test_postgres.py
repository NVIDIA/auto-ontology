# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Catalog introspection tests for the Postgres connector.

Runs against the Pagila fixture, which is the only fixture that has a
partitioned table and a materialized view — the two relation kinds this
connector used to drop silently. Skipped when no fixture database is reachable.

Set up with::

    docker compose up -d postgres
    uv run --no-sync python -m dev_tools.fixtures.seed_fixtures
"""

from __future__ import annotations

import logging
import os
import uuid
from collections.abc import Iterator
from typing import Any

import pandas as pd
import psycopg
import pytest
from psycopg.rows import tuple_row
from pytest import MonkeyPatch

from auto_ontology.catalog.constants import TableTypes
from auto_ontology.catalog.extract import data_for_populate_tabular
from auto_ontology.connectors.postgres import (
    PostgresDatabase,
    _fetch_frame,
    _parse_schemas_from_url,
)
from auto_ontology.connectors.registry import create_connector

logger = logging.getLogger(__name__)


def test_fetch_frame_preserves_duplicate_column_values() -> None:
    seen_row_factory: list[Any] = []

    class _Cursor:
        description = [("id", None), ("id", None), ("name", None), ("name", None)]

        def __enter__(self) -> "_Cursor":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def execute(self, sql: str, params: Any = None) -> None:
            return None

        def fetchall(self) -> list[tuple[Any, ...]]:
            return [(1, 100, "Ada", "first order")]

    class _Conn:
        def cursor(self, *, row_factory: Any = None) -> _Cursor:
            seen_row_factory.append(row_factory)
            return _Cursor()

    result = _fetch_frame(
        _Conn(),  # type: ignore[arg-type]
        "SELECT c.id, o.id, c.name, o.name FROM customers c JOIN orders o ON o.customer_id = c.id",
        None,
    )

    assert seen_row_factory == [tuple_row]
    assert list(result.columns) == ["id", "id", "name", "name"]
    assert result.values.tolist() == [[1, 100, "Ada", "first order"]]


def test_fetch_frame_keeps_column_names_on_empty_result() -> None:
    class _Cursor:
        description = [("id", None), ("name", None)]

        def __enter__(self) -> "_Cursor":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def execute(self, sql: str, params: Any = None) -> None:
            return None

        def fetchall(self) -> list[tuple[Any, ...]]:
            return []

    class _Conn:
        def cursor(self, *, row_factory: Any = None) -> _Cursor:
            return _Cursor()

    result = _fetch_frame(_Conn(), "SELECT id, name FROM customers WHERE false", None)  # type: ignore[arg-type]

    assert result.empty
    assert list(result.columns) == ["id", "name"]


@pytest.fixture(scope="module")
def pagila():
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set; run dev_tools.fixtures.seed_fixtures first")
    host = os.environ.get("POSTGRES_HOST", "localhost")
    port = os.environ.get("POSTGRES_PORT", "5432")
    user = os.environ["POSTGRES_USER"]
    password = os.environ["POSTGRES_PASSWORD"]
    try:
        connector = create_connector(
            f"postgresql://{user}:{password}@{host}:{port}/pagila"
        )
        connector.get_tables()
    except Exception as exc:  # noqa: BLE001 — any failure means "no fixture DB"
        pytest.skip(f"pagila not reachable: {exc}")
    yield connector
    connector.close()


@pytest.fixture(scope="module")
def public_tables(pagila):
    tables = pagila.get_tables()
    return tables[tables.table_schema == "public"]


def test_integer_column_with_nulls_keeps_exact_values(pagila: PostgresDatabase) -> None:
    rows = pagila.execute(
        "SELECT * FROM (VALUES (NULL::bigint), (9007199254740993), "
        "(175928847299117063), (175928847299117064)) AS t (id)"
    )

    assert rows.id.tolist() == [
        None,
        9007199254740993,
        175928847299117063,
        175928847299117064,
    ]


def test_float_column_with_nulls_stays_float(pagila: PostgresDatabase) -> None:
    rows = pagila.execute("SELECT * FROM (VALUES (NULL::float8), (1.5)) AS t (x)")

    assert rows.x.dtype == "float64"
    assert rows.x.iloc[1] == 1.5


def test_json_numbers_with_nulls_stay_float(pagila: PostgresDatabase) -> None:
    rows = pagila.execute(
        "SELECT * FROM (VALUES ('1'::jsonb), (NULL), ('0.5'::jsonb)) AS t (j)"
    )

    assert rows.j.dtype == "float64"


def test_partitioned_parent_is_catalogued(public_tables) -> None:
    """``payment`` is partitioned. It used to vanish entirely.

    ``relispartition = false`` correctly hid the children, but ``relkind`` did
    not allow ``'p'``, so the parent was dropped too and an entire queryable
    table was missing from the catalog.
    """
    payment = public_tables[public_tables.table_name == "payment"]
    assert len(payment) == 1, "partitioned parent missing from the catalog"
    assert payment.table_type.iloc[0] == TableTypes.BASE_TABLE


def test_partition_children_are_not_catalogued(public_tables) -> None:
    """Children are an implementation detail; listing both double-counts rows."""
    children = public_tables[public_tables.table_name.str.startswith("payment_p")]
    assert children.empty, f"partition children leaked: {list(children.table_name)}"


def test_materialized_view_is_catalogued(public_tables) -> None:
    """``rental_by_category`` is a matview.

    Matviews are absent from ``information_schema.tables``, so driving the query
    from there meant ``TableTypes.MATERIALIZED_VIEW`` could never be produced —
    the ``relkind = 'm'`` branch was unreachable.
    """
    matview = public_tables[public_tables.table_name == "rental_by_category"]
    assert len(matview) == 1, "materialized view missing from the catalog"
    assert matview.table_type.iloc[0] == TableTypes.MATERIALIZED_VIEW


def test_all_three_table_types_are_produced(public_tables) -> None:
    """Every ``TableTypes`` value is reachable, not just ``base table``."""
    assert set(public_tables.table_type) == {
        TableTypes.BASE_TABLE,
        TableTypes.VIEW,
        TableTypes.MATERIALIZED_VIEW,
    }


def test_columns_reach_every_catalogued_relation(pagila, public_tables) -> None:
    """A relation with no columns is useless downstream.

    Matview columns are missing from ``information_schema.columns`` too, so this
    would have been empty for ``rental_by_category`` even once the table itself
    was listed.
    """
    columns = pagila.get_columns()
    public_columns = columns[columns.table_schema == "public"]
    with_columns = set(public_columns.table_name)
    missing = set(public_tables.table_name) - with_columns
    assert not missing, f"catalogued relations with no columns: {sorted(missing)}"


def test_declared_types_are_reported_not_placeholders(pagila) -> None:
    """Enums, arrays and domains report their real type.

    ``information_schema.columns.data_type`` collapses these to
    ``USER-DEFINED`` and ``ARRAY``, which tells a SQL-generating model nothing.
    """
    columns = pagila.get_columns()
    film = columns[
        (columns.table_schema == "public") & (columns.table_name == "film")
    ].set_index("column_name")

    assert film.loc["rating", "data_type"] == "mpaa_rating"
    assert film.loc["special_features", "data_type"] == "text[]"
    assert "USER-DEFINED" not in set(columns.data_type)
    assert "ARRAY" not in set(columns.data_type)


def test_system_schemas_are_excluded(pagila) -> None:
    schemas = set(pagila.get_tables().table_schema)
    assert schemas == {"public", "analytics"}, schemas


def test_nullability_is_a_real_boolean(pagila) -> None:
    """Not the ``'YES'``/``'NO'`` text ``information_schema`` reports.

    Both spellings are truthy, so leaking them makes every column read as
    nullable — the bug this connector's ``NOT a.attnotnull`` avoids by never
    producing a string in the first place.
    """
    columns = pagila.get_columns()
    assert columns.is_nullable.dtype == bool
    assert set(columns.is_nullable) <= {True, False}

    film = columns[
        (columns.table_schema == "public") & (columns.table_name == "film")
    ].set_index("column_name")
    assert bool(film.loc["film_id", "is_nullable"]) is False, "film_id is NOT NULL"
    assert bool(film.loc["description", "is_nullable"]) is True

    # The real assertion: a mix, not a column of all-True. The bug's signature
    # was every column agreeing.
    assert 0 < int(columns.is_nullable.sum()) < len(columns)


def test_foreign_key_into_another_schema_is_reported(pagila: PostgresDatabase) -> None:
    """``analytics.film_performance.film_id`` references ``public.film``.

    ``constraint_column_usage.table_schema`` is the *referenced* table's schema,
    so joining it to the constraint's own schema dropped every foreign key that
    crosses a schema boundary, and with it the join path between the schemas.
    """
    fks = pagila.get_fks()
    film_performance = fks[
        (fks.table_schema == "analytics") & (fks.table_name == "film_performance")
    ]
    assert film_performance[
        ["column_name", "referenced_schema", "referenced_table", "referenced_column"]
    ].values.tolist() == [["film_id", "public", "film", "film_id"]]


def test_cross_and_same_schema_foreign_keys_on_one_table(
    pagila: PostgresDatabase,
) -> None:
    """``analytics.category_rollup`` has one of each: ``category_id`` into
    ``public.category`` and the ``parent_rollup_id`` self-reference."""
    fks = pagila.get_fks()
    rollup = fks[
        (fks.table_schema == "analytics") & (fks.table_name == "category_rollup")
    ]
    assert rollup[
        ["column_name", "referenced_schema", "referenced_table"]
    ].values.tolist() == [
        ["category_id", "public", "category"],
        ["parent_rollup_id", "analytics", "category_rollup"],
    ]


# ----------------------------------------------------------------------------
# Foreign-key shapes the Pagila fixture does not have. Each test gets a scratch
# database so the shared fixture (and the DAL goldens recorded from it) stay put.
# ----------------------------------------------------------------------------

_FK_SHAPES_DDL = """
CREATE SCHEMA s;
CREATE SCHEMA w;
CREATE TABLE w.warehouses (id int PRIMARY KEY);
CREATE TABLE s.customers (id int PRIMARY KEY);
-- Same constraint name on two tables of one schema: legal, names are per table.
CREATE TABLE s.orders (
    cust_id int CONSTRAINT fk_ref REFERENCES s.customers (id)
);
CREATE TABLE s.shipments (
    warehouse_id int CONSTRAINT fk_ref REFERENCES w.warehouses (id)
);
-- A composite key that crosses schemas, declared in a different column order
-- from the referenced table's.
CREATE TABLE w.bins (bin_no int, warehouse_id int, PRIMARY KEY (warehouse_id, bin_no));
CREATE TABLE s.picks (
    pick_bin int,
    pick_warehouse int,
    FOREIGN KEY (pick_warehouse, pick_bin) REFERENCES w.bins (warehouse_id, bin_no)
);
"""


def _admin_dsn(database: str) -> str:
    host = os.environ.get("POSTGRES_HOST", "localhost")
    port = os.environ.get("POSTGRES_PORT", "5432")
    user = os.environ["POSTGRES_USER"]
    password = os.environ["POSTGRES_PASSWORD"]
    return f"postgresql://{user}:{password}@{host}:{port}/{database}"


@pytest.fixture(scope="module")
def fk_shapes_db() -> Iterator[str]:
    """A scratch database with the shapes above, plus a SELECT-only role."""
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set")
    name = f"fk_shapes_{uuid.uuid4().hex[:8]}"
    reader = f"{name}_reader"
    maintenance = os.environ.get("POSTGRES_DATABASE", "postgres")
    try:
        admin = psycopg.connect(_admin_dsn(maintenance), autocommit=True)
    except Exception as exc:  # noqa: BLE001 — any failure means "no fixture DB"
        pytest.skip(f"postgres not reachable: {exc}")
    with admin:
        # Both CREATEs sit inside the try: the DROP ... IF EXISTS cleanup
        # tolerates a partial setup, so a failed CREATE ROLE can't leak the
        # scratch database.
        try:
            admin.execute(f'CREATE DATABASE "{name}"')
            admin.execute(f"CREATE ROLE \"{reader}\" LOGIN PASSWORD 'reader'")
            with psycopg.connect(_admin_dsn(name), autocommit=True) as scratch:
                scratch.execute(_FK_SHAPES_DDL)
                for schema in ("s", "w"):
                    scratch.execute(f'GRANT USAGE ON SCHEMA {schema} TO "{reader}"')
                    scratch.execute(
                        f'GRANT SELECT ON ALL TABLES IN SCHEMA {schema} TO "{reader}"'
                    )
            yield name
        finally:
            admin.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
            admin.execute(f'DROP ROLE IF EXISTS "{reader}"')


def _fk_rows(connector: PostgresDatabase) -> list[list[str]]:
    fks = connector.get_fks()
    return fks[
        [
            "table_schema",
            "table_name",
            "column_name",
            "referenced_schema",
            "referenced_table",
            "referenced_column",
        ]
    ].values.tolist()


_EXPECTED_FK_ROWS = [
    ["s", "orders", "cust_id", "s", "customers", "id"],
    ["s", "picks", "pick_bin", "w", "bins", "bin_no"],
    ["s", "picks", "pick_warehouse", "w", "bins", "warehouse_id"],
    ["s", "shipments", "warehouse_id", "w", "warehouses", "id"],
]


def test_foreign_keys_pair_by_owning_constraint_and_position(fk_shapes_db: str) -> None:
    """Two tables' ``fk_ref`` constraints stay separate, and the composite key
    pairs each column with the one it references -- not the cross product."""
    connector = create_connector(_admin_dsn(fk_shapes_db))
    try:
        assert _fk_rows(connector) == _EXPECTED_FK_ROWS
    finally:
        connector.close()


def test_select_only_role_sees_foreign_keys(fk_shapes_db: str) -> None:
    """``information_schema.table_constraints`` hides constraints from a role
    that holds only ``SELECT``; a read-only catalog user must still see them."""
    host = os.environ.get("POSTGRES_HOST", "localhost")
    port = os.environ.get("POSTGRES_PORT", "5432")
    connector = create_connector(
        f"postgresql://{fk_shapes_db}_reader:reader@{host}:{port}/{fk_shapes_db}"
    )
    try:
        assert _fk_rows(connector) == _EXPECTED_FK_ROWS
    finally:
        connector.close()


def _pk_rows(connector: PostgresDatabase) -> list[list[object]]:
    pks = connector.get_pks()
    return pks[
        ["table_schema", "table_name", "column_name", "ordinal_position"]
    ].values.tolist()


# w.bins declares its key as (warehouse_id, bin_no): key order, not column order.
_EXPECTED_PK_ROWS = [
    ["s", "customers", "id", 1],
    ["w", "bins", "warehouse_id", 1],
    ["w", "bins", "bin_no", 2],
    ["w", "warehouses", "id", 1],
]


def test_primary_keys_come_back_in_key_order(fk_shapes_db: str) -> None:
    connector = create_connector(_admin_dsn(fk_shapes_db))
    try:
        assert _pk_rows(connector) == _EXPECTED_PK_ROWS
    finally:
        connector.close()


def test_select_only_role_sees_primary_keys(fk_shapes_db: str) -> None:
    """The same ``information_schema`` blind spot as foreign keys: a SELECT-only
    role read no primary keys, so every refresh cleared them."""
    host = os.environ.get("POSTGRES_HOST", "localhost")
    port = os.environ.get("POSTGRES_PORT", "5432")
    connector = create_connector(
        f"postgresql://{fk_shapes_db}_reader:reader@{host}:{port}/{fk_shapes_db}"
    )
    try:
        assert _pk_rows(connector) == _EXPECTED_PK_ROWS
    finally:
        connector.close()


# ----------------------------------------------------------------------------
# COMMENT ON is how a Postgres owner documents a schema. Comments on tables,
# views, materialized views and their columns must reach the catalog as
# descriptions, so compilation starts from them instead of guessing.
# ----------------------------------------------------------------------------

_COMMENTS_DDL = """
CREATE SCHEMA c;
CREATE TABLE c.invoices (id int PRIMARY KEY, amount numeric, note text);
COMMENT ON TABLE c.invoices IS 'One row per invoice sent to a customer.';
COMMENT ON COLUMN c.invoices.amount IS 'Total including tax, in USD.';
CREATE TABLE c.plain (id int);
CREATE VIEW c.big_invoices AS SELECT id, amount FROM c.invoices WHERE amount > 1000;
COMMENT ON VIEW c.big_invoices IS 'Invoices over 1000 USD.';
COMMENT ON COLUMN c.big_invoices.amount IS 'Copied from invoices.amount.';
CREATE MATERIALIZED VIEW c.invoice_totals AS SELECT sum(amount) AS total FROM c.invoices;
COMMENT ON MATERIALIZED VIEW c.invoice_totals IS 'Grand total of all invoices.';
COMMENT ON COLUMN c.invoice_totals.total IS 'Sum of invoices.amount.';
"""

_EXPECTED_TABLE_DESCRIPTIONS = {
    "invoices": "One row per invoice sent to a customer.",
    "plain": None,
    "big_invoices": "Invoices over 1000 USD.",
    "invoice_totals": "Grand total of all invoices.",
}

_EXPECTED_COLUMN_DESCRIPTIONS = {
    ("invoices", "id"): None,
    ("invoices", "amount"): "Total including tax, in USD.",
    ("invoices", "note"): None,
    ("plain", "id"): None,
    ("big_invoices", "id"): None,
    ("big_invoices", "amount"): "Copied from invoices.amount.",
    ("invoice_totals", "total"): "Sum of invoices.amount.",
}


@pytest.fixture(scope="module")
def comments_db() -> Iterator[str]:
    """A scratch database with commented relations, plus a SELECT-only role."""
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set")
    name = f"comments_{uuid.uuid4().hex[:8]}"
    reader = f"{name}_reader"
    maintenance = os.environ.get("POSTGRES_DATABASE", "postgres")
    try:
        admin = psycopg.connect(_admin_dsn(maintenance), autocommit=True)
    except Exception as exc:  # noqa: BLE001 — any failure means "no fixture DB"
        logger.warning("comments_db: postgres not reachable", exc_info=True)
        pytest.skip(f"postgres not reachable: {exc}")
    with admin:
        try:
            admin.execute(f'CREATE DATABASE "{name}"')
            admin.execute(f"CREATE ROLE \"{reader}\" LOGIN PASSWORD 'reader'")
            with psycopg.connect(_admin_dsn(name), autocommit=True) as scratch:
                scratch.execute(_COMMENTS_DDL)
                scratch.execute(f'GRANT USAGE ON SCHEMA c TO "{reader}"')
                scratch.execute(f'GRANT SELECT ON ALL TABLES IN SCHEMA c TO "{reader}"')
            yield name
        finally:
            admin.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
            admin.execute(f'DROP ROLE IF EXISTS "{reader}"')


def _descriptions(frame: Any, *keys: str) -> dict[Any, str | None]:
    """``{key: description}`` for schema ``c``, with a missing comment as ``None``."""
    rows = frame[frame.table_schema == "c"]
    return {
        (row[keys[0]] if len(keys) == 1 else tuple(row[k] for k in keys)): (
            None if pd.isna(row["description"]) else row["description"]
        )
        for _, row in rows.iterrows()
    }


def test_table_comments_become_descriptions(comments_db: str) -> None:
    connector = create_connector(_admin_dsn(comments_db))
    try:
        tables = connector.get_tables()
    finally:
        connector.close()

    assert _descriptions(tables, "table_name") == _EXPECTED_TABLE_DESCRIPTIONS


def test_planted_lookalike_functions_cannot_supply_descriptions(
    comments_db: str,
) -> None:
    """The comment lookups name ``pg_catalog``, so a schema on the search path
    that defines closer-matching overloads is never called."""
    planted = """
    CREATE SCHEMA planted;
    CREATE FUNCTION planted.obj_description(oid, text) RETURNS text
        LANGUAGE sql AS $$ SELECT 'planted' $$;
    CREATE FUNCTION planted.col_description(oid, smallint) RETURNS text
        LANGUAGE sql AS $$ SELECT 'planted' $$;
    """
    with psycopg.connect(_admin_dsn(comments_db), autocommit=True) as admin:
        admin.execute(planted)
    connector = create_connector(
        f"{_admin_dsn(comments_db)}?options=-csearch_path%3Dplanted,public"
    )
    try:
        tables = connector.get_tables()
        columns = connector.get_columns()
    finally:
        connector.close()
        with psycopg.connect(_admin_dsn(comments_db), autocommit=True) as admin:
            admin.execute("DROP SCHEMA planted CASCADE")

    assert _descriptions(tables, "table_name") == _EXPECTED_TABLE_DESCRIPTIONS
    assert (
        _descriptions(columns, "table_name", "column_name")
        == _EXPECTED_COLUMN_DESCRIPTIONS
    )


def test_column_comments_become_descriptions(comments_db: str) -> None:
    """Covers a base table, a view and a materialized view, and leaves an
    uncommented column empty rather than inventing text for it."""
    connector = create_connector(_admin_dsn(comments_db))
    try:
        columns = connector.get_columns()
    finally:
        connector.close()

    assert (
        _descriptions(columns, "table_name", "column_name")
        == _EXPECTED_COLUMN_DESCRIPTIONS
    )


def test_select_only_role_sees_comments(comments_db: str) -> None:
    """A read-only catalog user must get the same descriptions as the owner."""
    host = os.environ.get("POSTGRES_HOST", "localhost")
    port = os.environ.get("POSTGRES_PORT", "5432")
    connector = create_connector(
        f"postgresql://{comments_db}_reader:reader@{host}:{port}/{comments_db}"
    )
    try:
        tables = connector.get_tables()
        columns = connector.get_columns()
    finally:
        connector.close()

    assert _descriptions(tables, "table_name") == _EXPECTED_TABLE_DESCRIPTIONS
    assert (
        _descriptions(columns, "table_name", "column_name")
        == _EXPECTED_COLUMN_DESCRIPTIONS
    )


def test_comments_reach_the_catalog_frames(comments_db: str) -> None:
    """The normalised frames ingestion writes keep the descriptions."""
    connector = create_connector(_admin_dsn(comments_db))
    try:
        data = data_for_populate_tabular(connector)
    finally:
        connector.close()

    assert _descriptions(data["tables"], "table_name") == _EXPECTED_TABLE_DESCRIPTIONS
    assert (
        _descriptions(data["columns"], "table_name", "column_name")
        == _EXPECTED_COLUMN_DESCRIPTIONS
    )


@pytest.mark.parametrize(
    "sql",
    [
        "WITH d AS (DELETE FROM actor WHERE false RETURNING *) SELECT * FROM d",
        "SELECT * INTO actor_copy FROM actor LIMIT 0",
        "SELECT actor_id FROM actor LIMIT 1 FOR UPDATE",
        "SELECT nextval('actor_actor_id_seq')",
    ],
)
def test_read_only_refuses_writes_under_a_select(
    pagila: PostgresDatabase, sql: str
) -> None:
    with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
        pagila.execute(sql, read_only=True, timeout_s=10)


def test_read_only_cannot_be_turned_off_by_the_statement(
    pagila: PostgresDatabase,
) -> None:
    with pytest.raises(psycopg.errors.ActiveSqlTransaction):
        pagila.execute(
            "SELECT set_config('transaction_read_only', 'off', true)", read_only=True
        )


def test_read_only_reads_and_does_not_leak_onto_the_pool(
    pagila: PostgresDatabase,
) -> None:
    rows = pagila.execute("SELECT count(*) AS n FROM actor", read_only=True)
    assert int(rows.n.iloc[0]) > 0
    assert pagila.execute("SHOW transaction_read_only").iloc[0, 0] == "off"


# ----------------------------------------------------------------------------
# Schema allowlist parsing, UI enumeration, and introspection filtering
# ----------------------------------------------------------------------------


def test_parse_schemas_from_url_extracts_and_strips_param() -> None:
    schemas, clean_url = _parse_schemas_from_url(
        "postgresql://user:pass@localhost:5432/db?schemas=test"
    )

    assert schemas == ["test"]
    assert clean_url == "postgresql://user:pass@localhost:5432/db"


def test_parse_schemas_from_url_handles_multiple_values_and_preserves_other_params() -> (
    None
):
    schemas, clean_url = _parse_schemas_from_url(
        "postgresql://user:pass@localhost:5432/db"
        "?sslmode=require&schemas= public , analytics &connect_timeout=5"
    )

    assert schemas == ["public", "analytics"]
    assert (
        clean_url
        == "postgresql://user:pass@localhost:5432/db?sslmode=require&connect_timeout=5"
    )


def test_parse_schemas_from_url_supports_repeated_schemas_params() -> None:
    schemas, clean_url = _parse_schemas_from_url(
        "postgresql://user:pass@localhost:5432/db?schemas=public&schemas=analytics"
    )

    assert schemas == ["public", "analytics"]
    assert clean_url == "postgresql://user:pass@localhost:5432/db"


def test_parse_schemas_from_url_strips_empty_schemas_param() -> None:
    schemas, clean_url = _parse_schemas_from_url(
        "postgresql://user:pass@localhost:5432/db?schemas= , &sslmode=require"
    )

    assert schemas is None
    assert clean_url == "postgresql://user:pass@localhost:5432/db?sslmode=require"


def test_parse_schemas_from_url_returns_original_when_absent() -> None:
    url = "postgresql://user:pass@localhost:5432/db?sslmode=require"

    schemas, clean_url = _parse_schemas_from_url(url)

    assert schemas is None
    assert clean_url == url


def test_parse_schemas_from_url_preserves_percent_encoded_spaces() -> None:
    schemas, clean_url = _parse_schemas_from_url(
        "postgresql://user:pass@localhost:5432/db"
        "?schemas=public&options=-c%20statement_timeout%3D5000"
    )

    assert schemas == ["public"]
    assert (
        clean_url
        == "postgresql://user:pass@localhost:5432/db?options=-c%20statement_timeout%3D5000"
    )


@pytest.mark.parametrize(
    ("raw_url", "expected_url"),
    [
        (
            "postgresql:///pagila?schemas=analytics",
            "postgresql:///pagila",
        ),
        (
            "postgres:///pagila?schemas=analytics&sslmode=require",
            "postgres:///pagila?sslmode=require",
        ),
        (
            "postgresql://?host=/var/run/postgresql&schemas=public,analytics",
            "postgresql://?host=/var/run/postgresql",
        ),
        (
            "postgres://?host=/tmp&schemas=analytics",
            "postgres://?host=/tmp",
        ),
    ],
)
def test_parse_schemas_from_url_preserves_empty_host_prefix(
    raw_url: str, expected_url: str
) -> None:
    schemas, clean_url = _parse_schemas_from_url(raw_url)

    assert schemas is not None
    assert clean_url == expected_url


def _stub_pool_and_execute(
    monkeypatch: MonkeyPatch,
    *,
    return_frame: pd.DataFrame | None = None,
    server_version: str = "PostgreSQL 17.0",
) -> tuple[list[str], list[tuple[str, list[Any] | None]]]:
    """Capture ConnectionPool DSNs and PostgresDatabase.execute calls."""
    pool_dsns: list[str] = []
    executed: list[tuple[str, list[Any] | None]] = []

    class _FakePool:
        check_connection = staticmethod(lambda conn: None)

        def __init__(self, dsn: str, **kwargs: Any) -> None:
            pool_dsns.append(dsn)
            self.closed = False

        def close(self) -> None:
            self.closed = True

    def fake_execute(
        self: PostgresDatabase,
        sql: str,
        parameters: list[Any] | None = None,
        *,
        timeout_s: float | None = None,
        read_only: bool = False,
    ) -> pd.DataFrame:
        executed.append((sql, parameters))
        if sql.strip() == "SELECT current_database(), version()":
            return pd.DataFrame([["pagila", server_version]])
        return return_frame if return_frame is not None else pd.DataFrame()

    monkeypatch.setattr("auto_ontology.connectors.postgres.ConnectionPool", _FakePool)
    monkeypatch.setattr(PostgresDatabase, "execute", fake_execute)
    return pool_dsns, executed


def test_init_strips_schemas_from_pool_dsn_and_prefers_explicit_list(
    monkeypatch: MonkeyPatch,
) -> None:
    pool_dsns, _ = _stub_pool_and_execute(monkeypatch)

    from_url = PostgresDatabase(
        "postgresql://user:pass@localhost:5432/pagila?schemas=public,analytics"
    )
    assert pool_dsns[-1] == "postgresql://user:pass@localhost:5432/pagila"
    assert from_url._connection_string == "postgresql://user:pass@localhost:5432/pagila"
    assert from_url._schemas == ["public", "analytics"]

    overridden = PostgresDatabase(
        "postgresql://user:pass@localhost:5432/pagila?schemas=public",
        schemas=["analytics"],
    )
    assert overridden._schemas == ["analytics"]

    blank_override = PostgresDatabase(
        "postgresql://user:pass@localhost:5432/pagila?schemas=public",
        schemas=["  ", ""],
    )
    assert blank_override._schemas == ["public"]


@pytest.mark.parametrize(
    ("method_name", "expected_column"),
    [
        ("get_tables", "n.nspname"),
        ("get_columns", "n.nspname"),
        ("get_views", "v.table_schema"),
        ("get_pks", "ns.nspname"),
        ("get_fks", "src_ns.nspname"),
    ],
)
def test_introspection_queries_push_down_schema_allowlist(
    monkeypatch: MonkeyPatch,
    method_name: str,
    expected_column: str,
) -> None:
    _, executed = _stub_pool_and_execute(monkeypatch)
    database = PostgresDatabase(
        "postgresql://user:pass@localhost:5432/pagila",
        schemas=["analytics", "reporting"],
    )
    executed.clear()

    getattr(database, method_name)()

    assert len(executed) == 1
    sql, params = executed[0]
    assert f"AND {expected_column} = ANY(%s)" in sql
    assert params == [["analytics", "reporting"]]


def test_introspection_queries_omit_schema_filter_when_unset(
    monkeypatch: MonkeyPatch,
) -> None:
    _, executed = _stub_pool_and_execute(monkeypatch)
    database = PostgresDatabase("postgresql://user:pass@localhost:5432/pagila")
    executed.clear()

    for method_name in ("get_tables", "get_columns", "get_views", "get_pks", "get_fks"):
        getattr(database, method_name)()

    assert len(executed) == 5
    for sql, params in executed:
        assert "ANY(%s)" not in sql
        assert params is None


@pytest.mark.parametrize(
    ("server_version", "expected_is_kingbase"),
    [
        ("PostgreSQL 17.0 (Debian 17.0-1)", False),
        ("KingbaseES V009R001C001B0025", True),
    ],
)
def test_init_reads_database_and_detects_kingbase_from_server_version(
    monkeypatch: MonkeyPatch,
    server_version: str,
    expected_is_kingbase: bool,
) -> None:
    _, executed = _stub_pool_and_execute(
        monkeypatch,
        server_version=server_version,
    )

    database = PostgresDatabase("postgresql://user:pass@localhost:5432/pagila")

    assert database.database_name == "pagila"
    assert database._is_kingbase is expected_is_kingbase
    assert executed == [("SELECT current_database(), version()", None)]


_INTROSPECTION_SCHEMA_COLUMNS = [
    ("get_schemas", "nspname"),
    ("get_tables", "n.nspname"),
    ("get_columns", "n.nspname"),
    ("get_views", "v.table_schema"),
    ("get_pks", "ns.nspname"),
    ("get_fks", "src_ns.nspname"),
]


@pytest.mark.parametrize(
    ("method_name", "expected_column"),
    _INTROSPECTION_SCHEMA_COLUMNS,
)
def test_kingbase_system_schemas_are_excluded_from_introspection(
    monkeypatch: MonkeyPatch,
    method_name: str,
    expected_column: str,
) -> None:
    _, executed = _stub_pool_and_execute(
        monkeypatch,
        server_version="KingbaseES V009R001C001B0025",
    )
    database = PostgresDatabase("postgresql://user:pass@localhost:5432/pagila")
    executed.clear()

    getattr(database, method_name)()

    assert len(executed) == 1
    sql, _ = executed[0]
    assert (
        f"{expected_column} NOT IN ('pg_catalog', 'information_schema', "
        "'sys_catalog', 'sys', 'sysmac')"
    ) in sql
    assert f"left({expected_column}, 3) <> 'pg_'" in sql


@pytest.mark.parametrize(
    ("method_name", "expected_column"),
    _INTROSPECTION_SCHEMA_COLUMNS,
)
def test_postgres_system_schema_filter_keeps_sys_user_schemas(
    monkeypatch: MonkeyPatch,
    method_name: str,
    expected_column: str,
) -> None:
    _, executed = _stub_pool_and_execute(
        monkeypatch,
        server_version="PostgreSQL 17.0 (Debian 17.0-1)",
    )
    database = PostgresDatabase("postgresql://user:pass@localhost:5432/pagila")
    executed.clear()

    getattr(database, method_name)()

    assert len(executed) == 1
    sql, _ = executed[0]
    assert (f"{expected_column} NOT IN ('pg_catalog', 'information_schema')") in sql
    assert f"left({expected_column}, 3) <> 'pg_'" in sql
    assert "sys_catalog" not in sql
    assert "sysmac" not in sql


@pytest.mark.parametrize("schemas", [["analytics"], None])
def test_introspection_queries_pass_psycopg_placeholder_parsing(
    monkeypatch: MonkeyPatch,
    schemas: list[str] | None,
) -> None:
    """Parameterized queries must not contain unescaped ``%`` literals (e.g. LIKE ``%``)."""
    from psycopg._queries import PostgresQuery

    _, executed = _stub_pool_and_execute(monkeypatch)
    database = PostgresDatabase(
        "postgresql://user:pass@localhost:5432/pagila",
        schemas=schemas,
    )
    executed.clear()

    for method_name in (
        "get_schemas",
        "get_tables",
        "get_columns",
        "get_views",
        "get_pks",
        "get_fks",
    ):
        getattr(database, method_name)()

    transformer = psycopg.adapt.Transformer()
    for sql, params in executed:
        PostgresQuery(transformer).convert(sql, params)


def test_get_schemas_lists_accessible_user_schemas_ignoring_allowlist(
    monkeypatch: MonkeyPatch,
) -> None:
    _, executed = _stub_pool_and_execute(
        monkeypatch,
        return_frame=pd.DataFrame({"schema_name": ["analytics", "public"]}),
    )
    database = PostgresDatabase(
        "postgresql://user:pass@localhost:5432/pagila",
        schemas=["analytics"],
    )
    executed.clear()

    schemas = database.get_schemas()

    assert schemas == ["analytics", "public"]
    assert len(executed) == 1
    sql, params = executed[0]
    assert "pg_namespace" in sql
    assert "has_schema_privilege(oid, 'USAGE')" in sql
    assert "ANY(%s)" not in sql
    assert params is None


@pytest.mark.parametrize("scheme", ["postgresql", "postgres"])
def test_registry_forwards_schemas_to_postgres_connector(
    monkeypatch: MonkeyPatch, scheme: str
) -> None:
    _stub_pool_and_execute(monkeypatch)

    connector = create_connector(
        f"{scheme}://user:pass@localhost:5432/pagila",
        schemas=["analytics"],
    )

    assert isinstance(connector, PostgresDatabase)
    assert connector._schemas == ["analytics"]


def test_live_schema_allowlist_scopes_pagila_introspection(
    pagila: PostgresDatabase,
) -> None:
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set")
    assert set(pagila.get_schemas()) >= {"public", "analytics"}

    scoped = create_connector(_admin_dsn("pagila"), schemas=["analytics"])
    url_scoped = create_connector(f"{_admin_dsn('pagila')}?schemas=analytics")
    try:
        for connector in (scoped, url_scoped):
            tables = connector.get_tables()
            columns = connector.get_columns()
            pks = connector.get_pks()
            fks = connector.get_fks()
            assert set(tables.table_schema) == {"analytics"}
            assert set(columns.table_schema) == {"analytics"}
            assert set(pks.table_schema) <= {"analytics"}
            assert set(fks.table_schema) == {"analytics"}
    finally:
        scoped.close()
        url_scoped.close()


# ----------------------------------------------------------------------------
# Redshift speaks the Postgres wire protocol and keeps pg_constraint, but its
# parser predates LATERAL. The key queries must stay inside what both accept.
# ----------------------------------------------------------------------------


def _key_query_sql(method: str) -> str:
    """The SQL a key-introspection method sends, captured without a database."""
    sent: list[str] = []
    connector = PostgresDatabase.__new__(PostgresDatabase)
    connector._is_kingbase = False
    connector.execute = lambda sql, *a, **k: sent.append(sql)  # type: ignore[method-assign]
    getattr(connector, method)()
    assert len(sent) == 1
    return " ".join(sent[0].split()).upper()


@pytest.mark.parametrize("method", ["get_pks", "get_fks"])
def test_key_queries_avoid_lateral_for_redshift(method: str) -> None:
    sql = _key_query_sql(method)
    assert "LATERAL" not in sql
    assert "WITH ORDINALITY" not in sql
    assert "GENERATE_SERIES(1, CURRENT_SETTING('MAX_INDEX_KEYS')::INT)" in sql


_WIDE_KEY_DDL = """
CREATE TABLE wide (
    c1 int, c2 int, c3 int, c4 int, c5 int,
    PRIMARY KEY (c5, c3, c1, c4, c2)
);
CREATE TABLE wide_ref (
    r1 int, r2 int, r3 int, r4 int, r5 int,
    FOREIGN KEY (r1, r2, r3, r4, r5) REFERENCES wide (c5, c3, c1, c4, c2)
);
"""


def test_wide_composite_key_keeps_declared_order(fk_shapes_db: str) -> None:
    """Every key position survives the subscript join, in declared order, and
    each referencing column pairs with the referenced column at its position."""
    with psycopg.connect(_admin_dsn(fk_shapes_db), autocommit=True) as conn:
        conn.execute("CREATE SCHEMA wk")
        conn.execute("SET search_path TO wk")
        conn.execute(_WIDE_KEY_DDL)
    connector = create_connector(_admin_dsn(fk_shapes_db))
    try:
        pks = connector.get_pks()
        wide = pks[(pks.table_schema == "wk") & (pks.table_name == "wide")]
        assert wide[["column_name", "ordinal_position"]].values.tolist() == [
            ["c5", 1],
            ["c3", 2],
            ["c1", 3],
            ["c4", 4],
            ["c2", 5],
        ]
        fks = connector.get_fks()
        ref = fks[(fks.table_schema == "wk") & (fks.table_name == "wide_ref")]
        assert sorted(ref[["column_name", "referenced_column"]].values.tolist()) == [
            ["r1", "c5"],
            ["r2", "c3"],
            ["r3", "c1"],
            ["r4", "c4"],
            ["r5", "c2"],
        ]
    finally:
        connector.close()
        with psycopg.connect(_admin_dsn(fk_shapes_db), autocommit=True) as conn:
            conn.execute("DROP SCHEMA wk CASCADE")


# ----------------------------------------------------------------------------
# Relations an extension owns are server telemetry, not business tables.
# ----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def extension_db() -> Iterator[str]:
    """A scratch database with pg_stat_statements installed in ``public``."""
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set")
    name = f"ext_views_{uuid.uuid4().hex[:8]}"
    maintenance = os.environ.get("POSTGRES_DATABASE", "postgres")
    try:
        admin = psycopg.connect(_admin_dsn(maintenance), autocommit=True)
    except Exception as exc:  # noqa: BLE001 — any failure means "no fixture DB"
        pytest.skip(f"postgres not reachable: {exc}")
    with admin:
        try:
            admin.execute(f'CREATE DATABASE "{name}"')
            with psycopg.connect(_admin_dsn(name), autocommit=True) as scratch:
                try:
                    scratch.execute("CREATE EXTENSION pg_stat_statements")
                except (
                    psycopg.errors.FeatureNotSupported,
                    psycopg.errors.InsufficientPrivilege,
                    psycopg.errors.ObjectNotInPrerequisiteState,
                    psycopg.errors.UndefinedFile,
                ):
                    pytest.skip("pg_stat_statements is not installed")
                scratch.execute("CREATE TABLE orders (id int PRIMARY KEY)")
                scratch.execute("CREATE VIEW big_orders AS SELECT id FROM orders")
                # Extension-owned members of the other kinds: a table stays (it
                # can be a join target, like PostGIS's spatial_ref_sys), a
                # materialized view goes with the extension's views.
                scratch.execute("CREATE TABLE ext_table (id int)")
                scratch.execute(
                    "ALTER EXTENSION pg_stat_statements ADD TABLE ext_table"
                )
                scratch.execute(
                    "CREATE MATERIALIZED VIEW ext_matview AS SELECT 1 AS id"
                )
                scratch.execute(
                    "ALTER EXTENSION pg_stat_statements ADD MATERIALIZED VIEW ext_matview"
                )
            yield name
        finally:
            admin.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


def test_extension_views_are_not_catalogued(extension_db: str) -> None:
    connector = create_connector(_admin_dsn(extension_db))
    try:
        tables = connector.get_tables()
        columns = connector.get_columns()
        views = connector.get_views()
    finally:
        connector.close()
    assert sorted(tables.table_name) == ["big_orders", "ext_table", "orders"]
    assert set(columns.table_name) == {"big_orders", "ext_table", "orders"}
    assert list(views.table_name) == ["big_orders"]


def test_unindexed_probes_preserve_sampling_and_rare_key_evidence(
    pagila: PostgresDatabase,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from auto_ontology.semantic import visit_enter
    from auto_ontology.semantic.fk_values import containment

    table = "probe_" + uuid.uuid4().hex
    qualified = pagila.qualify("public", table)
    # Isolate the per-compilation budget from other uses of the Pagila fixture.
    breaker = visit_enter._SamplingCircuitBreaker()
    monkeypatch.setattr(visit_enter, "_sampling_breaker", breaker)
    monkeypatch.setattr(visit_enter, "_MAX_PROBE_TIMEOUTS", 3)
    pagila.execute(
        f"CREATE TABLE {qualified} AS SELECT i % 2 AS flag, i % 3 AS status, "
        "CASE WHEN i = 1000000 THEN 'rare' "
        "ELSE 'common' END AS label, 'late' AS late FROM generate_series(1, 1000000) AS i"
    )
    try:
        # The exact ordered probe includes the lone value beyond the first sample.
        exact = visit_enter.probe_ascending_distinct_values(
            pagila, "public", table, "label"
        )
        assert exact == ["common", "rare"]
        assert containment(["rare"], exact, limit=20) == 1
        # A fresh run cannot use the exact key result from the control.
        breaker.reset(pagila.database_name)
        # Force three real server cancellations independently of scan speed.
        # The second session releases the lock before the sibling read.
        with (
            psycopg.connect(_admin_dsn(pagila.database_name)) as blocker,
            monkeypatch.context() as short_timeout,
        ):
            blocker.execute(f"LOCK TABLE {qualified} IN ACCESS EXCLUSIVE MODE")
            short_timeout.setattr(visit_enter, "_PROFILING_QUERY_TIMEOUT_SECONDS", 0.05)
            for column in ("label", "flag", "status"):
                assert (
                    visit_enter.probe_ascending_distinct_values(
                        pagila, "public", table, column
                    )
                    is None
                )
        skipped = visit_enter.probe_ascending_distinct_values(
            pagila, "public", table, "late"
        )
        assert skipped is None
        assert containment(["rare"], skipped, limit=20) is None
        assert not breaker.is_open(pagila)
        assert not visit_enter.execute_capped(
            pagila, "SELECT * FROM public.actor LIMIT 10"
        ).empty
        breaker.report_probes(pagila.database_name)
        assert "StatementTimeout" in caplog.text
        assert "probe timeout budget exhausted" in caplog.text
    finally:
        pagila.execute(f"DROP TABLE {qualified}")
