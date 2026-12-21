# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests against a real Hologres server with isolated, synthetic data."""

from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import os
import re

import psycopg

import pytest

from auto_ontology.catalog.extract import data_for_populate_tabular
from auto_ontology.catalog.store.schemas import get_schema_tables
from auto_ontology.catalog.write import populate_tabular_data
from auto_ontology.connectors.registry import create_connector
from auto_ontology.connectors.base import StatementTimeout
from auto_ontology.connectors.hologres import HologresSession


def test_connection(hg_url, sandbox, monkeypatch):
    session = HologresSession(hg_url)
    try:
        assert session.database_name == os.environ["HG_DATABASE"]
        assert session.version >= (4, 0)
        assert sandbox.conn.autocommit
        with session._pool.connection() as conn:
            assert conn.autocommit
            assert (
                conn.execute("SELECT hg_version()").fetchone()[0].startswith("Hologres")
            )
        with monkeypatch.context() as m:
            m.setattr(
                "auto_ontology.connectors.hologres._version", lambda _: fail_version()
            )
            with pytest.raises(ValueError, match="version rejected"):
                HologresSession(hg_url)
        with session._pool.connection() as conn:
            assert conn.execute("SELECT 1").fetchone() == (1,)
    finally:
        session.close()
    assert session._pool.closed


def fail_version():
    raise ValueError("version rejected")


def test_read_only_and_timeout(hg_url, sandbox):
    ref = sandbox.create("TABLE", "readonly", "(id bigint)")
    session = HologresSession(hg_url)
    try:
        with session._pool.connection() as conn:
            with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
                conn.execute(f"INSERT INTO {ref} VALUES (1)")
            before = conn.execute("SHOW statement_timeout").fetchone()
        assert session.execute(f"SELECT count(*) FROM {ref}").iat[0, 0] == 0
        result = session.execute(
            "SELECT %s::bigint AS n, 1.23::numeric AS n, now() AS ts UNION ALL SELECT NULL, NULL, NULL",
            [2**60 + 1],
            read_only=True,
        )
        assert list(result.columns) == ["n", "n", "ts"]
        assert result.iat[0, 0] == 2**60 + 1 and result.iat[1, 0] is None
        assert result.iat[0, 1] == Decimal("1.23")
        assert result.iat[0, 2].tzinfo
        with pytest.raises(StatementTimeout):
            session.execute("SELECT pg_sleep(0.25)", timeout_s=0.05)
        with session._pool.connection() as conn:
            assert conn.execute("SHOW statement_timeout").fetchone() == before
        with ThreadPoolExecutor(2) as workers:
            slow = workers.submit(
                session.execute, "SELECT pg_sleep(0.25)", timeout_s=0.05
            )
            session.execute("SELECT pg_sleep(0.15)", timeout_s=2)
            with pytest.raises(StatementTimeout):
                slow.result()
        assert session.execute("SELECT 1").iat[0, 0] == 1
    finally:
        session.close()


def test_catalog(hg_url, sandbox, sandbox_factory, catalog):
    other = sandbox_factory()
    other.create("TABLE", "excluded", "(id int)")
    ref = sandbox.create(
        "TABLE",
        "Orders",
        "(a int NOT NULL, b int NOT NULL, label text, PRIMARY KEY (b,a))",
    )
    sandbox.conn.execute(f"COMMENT ON TABLE {ref} IS 'orders'")
    sandbox.conn.execute(f"COMMENT ON COLUMN {ref}.label IS 'item'")
    sandbox.create("VIEW", "report", f"AS SELECT a FROM {ref}")
    with create_connector(hg_url, schemas=[sandbox.name]) as db:
        assert db.get_schemas() == [sandbox.name]
        assert db.dialect == "postgres"
        for _ in range(2):
            data = data_for_populate_tabular(db)
            tables = data["tables"].set_index("table_name")
            assert tables["table_type"].to_dict() == {
                "Orders": "base table",
                "report": "view",
            }
            assert tables.loc["Orders", "description"] == "orders"
            columns = data["columns"].query("table_name == 'Orders'")
            assert columns.column_name.tolist() == ["a", "b", "label"]
            assert columns.is_nullable.tolist() == [False, False, True]
            assert columns.iloc[2].description == "item"
            assert data["pks"].column_name.tolist() == ["b", "a"]
            assert data["pks"].ordinal_position.tolist() == [1, 2]
            assert "Orders" in data["views"].iloc[0].view_definition
            data["database_name"] = catalog
            populate_tabular_data(data, 1, db.dialect)
            assert set(get_schema_tables(catalog, sandbox.name).table_name) == {
                "Orders",
                "report",
            }


def test_partitions_and_ddl(hg_url, sandbox):
    physical = sandbox.create(
        "TABLE",
        "Physical Orders",
        '(id int NOT NULL, "日期" text NOT NULL, PRIMARY KEY ("日期", id)) PARTITION BY LIST ("日期")',
    )
    sandbox.create("TABLE", "child", f"PARTITION OF {physical} FOR VALUES IN ('today')")
    logical = sandbox.create(
        "TABLE",
        "logical_orders",
        "(id int NOT NULL, ds text NOT NULL, PRIMARY KEY (id,ds)) LOGICAL PARTITION BY LIST (ds)",
    )
    sandbox.create("TABLE", "plain", "(id int)")
    with create_connector(hg_url, schemas=[sandbox.name]) as db:
        data = data_for_populate_tabular(db)
        parts = data["partitions"].set_index("table_name").partition_columns.to_dict()
        assert parts == {
            "Physical Orders": ["日期"],
            "logical_orders": ["ds"],
            "plain": [],
        }
        for table, ref in [("Physical Orders", physical), ("logical_orders", logical)]:
            ddl = sandbox.conn.execute("SELECT hg_dump_script(%s)", (ref,)).fetchone()[
                0
            ]
            normalized = re.sub(r'[\s"]+', "", ddl.lower())
            cols = data["columns"].query("table_name == @table").column_name.tolist()
            pk = data["pks"].query("table_name == @table").column_name.tolist()
            # Assert booleans separately to avoid printing scripts in test output.
            has_columns = all(name in normalized for name in cols)
            has_key = f"primarykey({','.join(pk)})" in normalized
            has_partition = f"partitionbylist({parts[table][0]})" in normalized
            assert has_columns and has_key and has_partition


def test_dynamic_tables(hg_url, sandbox, sandbox_factory, catalog):
    from auto_ontology.server.exploration.router import get_data_exploration_graph
    from auto_ontology.dal.schema import catalog_database
    from auto_ontology.dal.session import get_engine
    from sqlalchemy import select

    other = sandbox_factory()
    other.create("TABLE", "daily", "(id int)")
    ref = sandbox.create("TABLE", "orders", "(id int)")
    dynamic = sandbox.create(
        "DYNAMIC TABLE",
        "daily",
        f"WITH (freshness='1 hour', auto_refresh_mode='full',auto_refresh_enable=false) AS SELECT id FROM {ref}",
    )
    with create_connector(hg_url, schemas=[sandbox.name, other.name]) as db:
        for _ in range(2):
            data = data_for_populate_tabular(db)
            assert len(data["tables"]) == 3
            types = (
                data["tables"]
                .set_index(["table_schema", "table_name"])
                .table_type.to_dict()
            )
            assert types[(sandbox.name, "daily")] == "dynamic table"
            assert types[(other.name, "daily")] == "base table"
            data["database_name"] = catalog
            populate_tabular_data(data, 1, db.dialect)
        with get_engine().connect() as conn:
            dbid = conn.scalar(
                select(catalog_database.c.id).where(catalog_database.c.name == catalog)
            )
        nodes = get_data_exploration_graph(limit=20, database_id=dbid)["data"]["nodes"]
        assert [n["name"] for n in nodes if n["table_type"] == "dynamic table"] == [
            "daily"
        ]
        assert db.execute(f"SELECT count(*) FROM {dynamic}").iat[0, 0] == 0
