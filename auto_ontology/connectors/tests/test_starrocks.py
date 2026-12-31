# SPDX-FileCopyrightText: Copyright (c) 2026, xiaochen.zhou
# SPDX-License-Identifier: Apache-2.0

"""StarRocks connection, session and catalog contracts."""

from __future__ import annotations

from unittest.mock import MagicMock, call

import duckdb
import mysql.connector
import pandas as pd
import pytest

from auto_ontology.catalog.extract import data_for_populate_tabular
from auto_ontology.connectors.base import StatementTimeout
from auto_ontology.connectors.registry import create_connector
from auto_ontology.connectors.starrocks import StarRocksDatabase
from auto_ontology.connectors.tests.settings import LiveConnectorSettings

_URI = "starrocks://user%40team:p%40ss%2Fword@fe/sales"


@pytest.fixture
def driver(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    connect = MagicMock()
    monkeypatch.setattr(mysql.connector, "connect", connect)
    return connect


def test_registry_uses_fe_port_and_starrocks_dialect(driver: MagicMock) -> None:
    with create_connector(_URI) as db:
        assert isinstance(db, StarRocksDatabase)
        assert db.dialect == "starrocks"
        assert db.database_name == "sales"
        assert db.qualify("sales", "order") == "`sales`.`order`"
        assert db.supports_statement_timeout and not db.supports_read_only
    driver.assert_called_once_with(
        host="fe", port=9030, user="user@team", password="p@ss/word", database="sales"
    )
    driver.return_value.ping.assert_called_once_with(reconnect=False)
    driver.return_value.close.assert_called_once()


@pytest.mark.parametrize(
    "uri", ["mysql://fe/sales", "starrocks:///sales", "starrocks://fe"]
)
def test_invalid_uri_fails_before_connecting(driver: MagicMock, uri: str) -> None:
    with pytest.raises(ValueError, match="StarRocks"):
        StarRocksDatabase(uri)
    driver.assert_not_called()


def test_query_timeout_uses_whole_seconds_on_the_query_session(
    driver: MagicMock,
) -> None:
    db = StarRocksDatabase("starrocks://reader@fe:9031/sales")
    cursor = driver.return_value.cursor.return_value
    cursor.description = None
    db.execute("SELECT %s", [7], timeout_s=1.2)
    assert driver.call_args.kwargs["port"] == 9031
    assert cursor.execute.call_args_list == [
        call("SET SESSION query_timeout = %s", (2,)),
        call("SELECT %s", [7]),
    ]
    with pytest.raises(NotImplementedError):
        db.execute("SELECT 1", read_only=True)


@pytest.mark.parametrize(
    ("errno", "msg", "expected"),
    [
        (5024, "execution timed out", StatementTimeout),
        (
            1064,
            "Query reached its timeout of 1 seconds, please increase query_timeout",
            StatementTimeout,
        ),
        (1064, "Unknown column 'x'", mysql.connector.Error),
    ],
)
def test_timeout_and_error_cleanup(
    driver: MagicMock, errno: int, msg: str, expected: type[Exception]
) -> None:
    db = StarRocksDatabase(_URI)
    driver.reset_mock()
    cursor = driver.return_value.cursor.return_value
    cursor.execute.side_effect = [None, mysql.connector.Error(msg=msg, errno=errno)]
    with pytest.raises(expected):
        db.execute("SELECT x", timeout_s=0.5)
    assert cursor.execute.call_args_list[0] == call(
        "SET SESSION query_timeout = %s", (1,)
    )
    cursor.close.assert_called_once()
    driver.return_value.close.assert_called_once()


def test_extract_starrocks_catalog(
    driver: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run the metadata SQL against representative StarRocks system rows."""
    db = StarRocksDatabase(_URI)
    with duckdb.connect() as con:
        con.execute("""
            CREATE MACRO database() AS 'sales';
            CREATE SCHEMA fixture;
            CREATE TABLE fixture.tables(table_schema VARCHAR, table_name VARCHAR,
                table_type VARCHAR, engine VARCHAR, table_comment VARCHAR);
            INSERT INTO fixture.tables VALUES
                ('sales','orders','BASE TABLE','StarRocks','Order history'),
                ('sales','paid','VIEW',NULL,''),
                ('sales','daily','VIEW','StarRocks',''),
                ('sales','events','BASE TABLE','StarRocks',''),
                ('sales','items','BASE TABLE','StarRocks',''),
                ('sales','stats','BASE TABLE','StarRocks',''),
                ('other','orders','BASE TABLE','StarRocks','');
            CREATE TABLE fixture.views(table_schema VARCHAR, table_name VARCHAR, view_definition VARCHAR);
            INSERT INTO fixture.views VALUES ('sales','paid','SELECT id FROM orders'), ('other','v','SELECT 1');
            CREATE TABLE fixture.columns(table_schema VARCHAR, table_name VARCHAR, column_name VARCHAR,
                data_type VARCHAR, is_nullable VARCHAR, ordinal_position INT, column_key VARCHAR);
            INSERT INTO fixture.columns VALUES
                ('sales','orders','id','bigint','NO',2,'PRI'),
                ('sales','orders','dt','date','NO',1,'PRI'),
                ('sales','orders','amount','decimal','YES',3,''),
                ('sales','paid','id','bigint','NO',1,''),
                ('sales','daily','dt','date','NO',1,'DUP'),
                ('sales','events','id','bigint','NO',1,'DUP'),
                ('sales','items','id','bigint','NO',1,'UNI'),
                ('sales','stats','id','bigint','NO',1,'AGG'),
                ('other','orders','secret','bigint','NO',1,'PRI');
            ALTER TABLE fixture.columns ADD COLUMN column_comment VARCHAR DEFAULT '';
            UPDATE fixture.columns SET column_comment = 'Total paid' WHERE column_name = 'amount';
            CREATE TABLE fixture.tables_config(table_schema VARCHAR, table_name VARCHAR, partition_key VARCHAR);
            INSERT INTO fixture.tables_config VALUES
                ('sales','orders','`dt`, `id`'), ('sales','items',''),
                ('sales','events',NULL), ('sales','stats','unknown'),
                ('other','orders','`secret`');
        """)

        def execute(sql: str) -> pd.DataFrame:
            return con.execute(sql.replace("information_schema.", "fixture.")).fetchdf()

        monkeypatch.setattr(db, "execute", execute)
        data = data_for_populate_tabular(db)

    assert set(data["tables"]["table_schema"]) == {"sales"}
    tables = data["tables"].set_index("table_name")
    assert tables.loc["orders", "table_type"] == "base table"
    assert tables.loc["orders", "description"] == "Order history"
    assert pd.isna(tables.loc["events", "description"])
    assert tables.loc["paid", "table_type"] == "view"
    assert tables.loc["daily", "table_type"] == "materialized view"
    assert data["views"]["view_definition"].tolist() == ["SELECT id FROM orders"]
    assert data["pks"]["column_name"].tolist() == ["dt", "id"]
    assert data["pks"]["ordinal_position"].tolist() == [1, 2]
    columns = data["columns"]
    assert columns.set_index("column_name").loc["amount", "description"] == "Total paid"
    assert pd.isna(
        columns.loc[
            (columns["table_name"] == "orders") & (columns["column_name"] == "id"),
            "description",
        ].iloc[0]
    )
    assert set(columns["table_schema"]) == {"sales"}
    assert columns.loc[columns["table_name"] == "orders", "is_nullable"].tolist() == [
        False,
        False,
        True,
    ]
    assert data["partitions"].set_index("table_name")[
        "partition_columns"
    ].to_dict() == {"orders": ["dt", "id"], "items": []}
    assert data["fks"].empty
    assert data["queries"].empty


def test_live_starrocks_connector() -> None:
    """Opt in with the URI of a non-empty database on a StarRocks cluster."""
    uri = LiveConnectorSettings().starrocks_uri
    if not uri:
        pytest.skip(
            "Set AUTO_ONTOLOGY_LIVE_STARROCKS_URI to run the live StarRocks test"
        )
    with StarRocksDatabase(uri) as db:
        result = db.execute(
            "SELECT DATABASE() AS db, @@query_timeout AS seconds", timeout_s=5
        )
        assert result.iloc[0].tolist() == [db.database_name, 5]
        data = data_for_populate_tabular(db)
        assert not data["tables"].empty
        assert set(data["tables"]["table_schema"]) == {db.database_name}
        assert not data["columns"].empty
