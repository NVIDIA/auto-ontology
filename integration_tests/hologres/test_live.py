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
            assert conn.pgconn.ssl_in_use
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


def test_registry_recovers_after_failed_probe(hg_url, sandbox, monkeypatch):
    from auto_ontology.connectors import registry

    monkeypatch.setattr(registry, "_connectors", None)
    monkeypatch.setattr("auto_ontology.dal.connections.list_connections", lambda: [])
    monkeypatch.setenv("CONNECTION_STRINGS", f"{hg_url}?schema={sandbox.name}")
    monkeypatch.setattr(registry, "monotonic", lambda: 0)
    try:
        with monkeypatch.context() as m:
            m.setattr(
                "auto_ontology.connectors.hologres._version", lambda _: fail_version()
            )
            assert registry.get_connectors() == []
        assert registry.get_connectors() == []
        monkeypatch.setattr(registry, "monotonic", lambda: 60)
        (db,) = registry.get_connectors()
        assert db.get_schemas() == [sandbox.name]
    finally:
        registry.invalidate_connectors_cache()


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
    with create_connector(
        hg_url + "?include_query_history=false", schemas=[sandbox.name]
    ) as db:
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
    with create_connector(
        hg_url + "?include_query_history=false", schemas=[sandbox.name]
    ) as db:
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
    with create_connector(
        hg_url + "?include_query_history=false", schemas=[sandbox.name, other.name]
    ) as db:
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


def test_history(hg_url, sandbox, catalog, caplog):
    import time
    from sqlalchemy import select
    from auto_ontology.connectors.hologres_history import read_history
    from auto_ontology.dal.schema import sql_query, sql_query__table, sql_query__column
    from auto_ontology.dal.session import get_engine

    ref = sandbox.create("TABLE", "orders", "(id int, label text)")
    items = sandbox.create("TABLE", "items", "(id int)")
    sandbox.conn.execute(f"INSERT INTO {ref} VALUES (1,'demo')")
    sandbox.conn.execute(f"INSERT INTO {items} VALUES (1)")
    app = sandbox.conn.execute("SHOW application_name").fetchone()[0]
    # The synthetic delay clears the default slow-log threshold even when
    # aggregation of short statements is disabled on the test server.
    for _ in range(3):
        sandbox.conn.execute(f"""SELECT o.id, i.id FROM {ref} o JOIN {items} i ON o.id=i.id
           WHERE pg_sleep(0.2) IS NULL OR o.label='private_value' /*private_note*/""").fetchall()
    # Use a generated, unquoted name to exercise PostgreSQL case folding.
    upper_items = f"{sandbox.name}.items".upper()
    sandbox.conn.execute(
        f"SELECT id FROM {upper_items} WHERE pg_sleep(0.2) IS NULL"
    ).fetchall()
    with create_connector(hg_url, schemas=[sandbox.name]) as db:
        assert db.include_query_history
        for _ in range(32):
            history = read_history(db, 1, app)
            if len(history) == 2:
                break
            time.sleep(3)
        assert len(history) == 2
        assert "JOIN" in history.query_text.iloc[0]
        assert "private_" not in str(history.query_text.tolist()) + caplog.text
        db.include_query_history = False
        data = data_for_populate_tabular(db)
        data.update(database_name=catalog, queries=history)
        engine = get_engine()
        own = sql_query.c.sql_full_query.contains(sandbox.name, autoescape=True)
        try:
            for _ in range(2):
                populate_tabular_data(data, 1, db.dialect)
            with engine.connect() as conn:
                stored = conn.execute(select(sql_query).where(own)).mappings().all()
                assert len(stored) == 2 and all(
                    "private_" not in r["sql_full_query"] for r in stored
                )
                join = next(r for r in stored if r["join_count"] == 1)
                for links in (sql_query__table, sql_query__column):
                    assert (
                        len(
                            conn.execute(
                                select(links).where(links.c.sql_query_id == join["id"])
                            ).all()
                        )
                        >= 2
                    )
        finally:
            with engine.begin() as conn:
                conn.execute(sql_query.delete().where(own))


def test_foreign_scope_and_empty_catalog(hg_url, sandbox, catalog):
    from auto_ontology.vdb import get_data_vdb
    from auto_ontology.vdb.postgres import _embed_dimensions
    import pandas as pd

    sandbox.create("TABLE", "keep", "(id int)")
    sandbox.create("TABLE", "previous", "(id int)")
    for option in ("", "&include_foreign_tables=true", "&include_foreign_tables=false"):
        with create_connector(
            hg_url + "?include_query_history=false" + option, schemas=[sandbox.name]
        ) as db:
            assert db.include_foreign_tables == option.endswith("true")
            assert not db.excluded_relations()
            data = data_for_populate_tabular(db)
            assert set(data["tables"].table_name) == {"keep", "previous"}
            data["database_name"] = catalog
            populate_tabular_data(data, 1, db.dialect)
    # Exercise the catalog's empty-result safeguard independently from the
    # upstream foreign server. Only a positive exclusion may remove a row.
    old = (
        get_schema_tables(catalog, sandbox.name)
        .set_index("table_name")
        .loc["previous", "id"]
    )
    vdb = get_data_vdb()
    try:
        vdb.run(
            [
                {
                    "content": "previous",
                    "metadata": {
                        "id": old,
                        "label": "Table",
                        "database_name": catalog,
                        "embedding": [1.0] * _embed_dimensions(),
                    },
                }
            ]
        )
        empty = {
            "database_name": catalog,
            "tables": pd.DataFrame(),
            "columns": pd.DataFrame(),
        }
        populate_tabular_data(empty, 1, "postgres")
        assert old in vdb.fetch_rows_for_diff(catalog, ["Table"])
        empty["excluded_relations"] = {(sandbox.name, "previous")}
        populate_tabular_data(empty, 1, "postgres")
        assert old not in vdb.fetch_rows_for_diff(catalog, ["Table"])
        assert list(get_schema_tables(catalog, sandbox.name).table_name) == ["keep"]
    finally:
        vdb.delete_by_ids([old])
