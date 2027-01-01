# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import sqlite3
from contextlib import closing
from typing import Any

import pandas as pd
import pytest
from mysql.connector import FieldType
from pytest import MonkeyPatch

from auto_ontology.catalog.normalize import normalize_columns, normalize_tables
from auto_ontology.connectors.connection_string_factory import build_connection_string
from auto_ontology.connectors.mysql import MySQLDatabase, _parse_connection_string
from auto_ontology.connectors.registry import create_connector


def _connection_string(password: str = "secret") -> str:
    return f"mysql://user:{password}@localhost:3306/beaver"


def test_parse_connection_string() -> None:
    kwargs = _parse_connection_string(
        "mysql://user%40domain:secret%2Fvalue@example.com:3307/beaver%20db"
    )

    assert kwargs == {
        "host": "example.com",
        "port": 3307,
        "user": "user@domain",
        "password": "secret/value",
        "database": "beaver db",
    }


def test_build_connection_string() -> None:
    connection_string = build_connection_string(
        {
            "type": "mysql",
            "host": "localhost",
            "port": "3307",
            "user": "user@domain",
            "password": "secret/value",
            "database": "beaver db",
        }
    )

    assert (
        connection_string
        == "mysql://user%40domain:secret%2Fvalue@localhost:3307/beaver%20db"
    )


def test_registry_creates_mysql_connector(monkeypatch: MonkeyPatch) -> None:
    connections: list[Connection] = []

    def connect(**_kwargs: Any) -> "Connection":
        connection = Connection()
        connections.append(connection)
        return connection

    monkeypatch.setattr(
        "auto_ontology.connectors.mysql.mysql.connector.connect", connect
    )

    database = create_connector(_connection_string())

    assert isinstance(database, MySQLDatabase)
    assert database.dialect == "mysql"
    assert database.database_name == "beaver"
    assert connections[0].pinged
    assert connections[0].closed


def test_execute_returns_dataframe_and_closes_connection(
    monkeypatch: MonkeyPatch,
) -> None:
    connections: list[Connection] = []

    def connect(**kwargs: Any) -> "Connection":
        connection = Connection(connect_kwargs=kwargs)
        connections.append(connection)
        return connection

    monkeypatch.setattr(
        "auto_ontology.connectors.mysql.mysql.connector.connect", connect
    )
    database = MySQLDatabase(_connection_string())

    result = database.execute("SELECT %s AS value", [1])

    assert result.to_dict(orient="records") == [{"value": 1}]
    assert connections[1].connect_kwargs["database"] == "beaver"
    assert connections[1].cursor_instance.executed == ("SELECT %s AS value", [1])
    assert connections[1].closed


def test_execute_preserves_duplicate_column_values(
    monkeypatch: MonkeyPatch,
) -> None:
    def connect(**kwargs: Any) -> "Connection":
        connection = Connection(connect_kwargs=kwargs)
        connection.cursor_instance.description = [
            _column("id", FieldType.LONG),
            _column("id", FieldType.LONG),
            _column("name", FieldType.VAR_STRING),
            _column("name", FieldType.VAR_STRING),
        ]
        connection.cursor_instance.rows = [(1, 100, "Ada", "first order")]
        return connection

    monkeypatch.setattr(
        "auto_ontology.connectors.mysql.mysql.connector.connect", connect
    )
    database = MySQLDatabase(_connection_string())

    result = database.execute(
        "SELECT c.id, o.id, c.name, o.name "
        "FROM customers c JOIN orders o ON o.customer_id = c.id"
    )

    assert list(result.columns) == ["id", "id", "name", "name"]
    assert result.values.tolist() == [[1, 100, "Ada", "first order"]]


def _execute_rows(
    monkeypatch: MonkeyPatch,
    description: list[tuple[Any, ...]],
    rows: list[tuple[Any, ...]],
) -> pd.DataFrame:
    def connect(**kwargs: Any) -> "Connection":
        connection = Connection(connect_kwargs=kwargs)
        connection.cursor_instance.description = description
        connection.cursor_instance.rows = rows
        return connection

    monkeypatch.setattr(
        "auto_ontology.connectors.mysql.mysql.connector.connect", connect
    )
    return MySQLDatabase(_connection_string()).execute("SELECT id FROM t")


@pytest.mark.parametrize("type_code", [FieldType.LONGLONG, FieldType.BIT])
def test_integer_column_with_a_null_keeps_exact_values(
    monkeypatch: MonkeyPatch, type_code: int
) -> None:
    """pandas would read the column as float64, rounding ids above 2**53."""
    big = 2**53 + 1

    result = _execute_rows(monkeypatch, [_column("id", type_code)], [(big,), (None,)])

    assert result["id"].tolist() == [big, None]


def test_duplicate_integer_columns_with_nulls_are_each_kept_exact(
    monkeypatch: MonkeyPatch,
) -> None:
    big = 2**53 + 1

    result = _execute_rows(
        monkeypatch,
        [_column("id", FieldType.LONGLONG), _column("id", FieldType.LONGLONG)],
        [(big, None), (None, big)],
    )

    assert result.values.tolist() == [[big, None], [None, big]]


def test_float_column_with_a_null_stays_float(monkeypatch: MonkeyPatch) -> None:
    result = _execute_rows(
        monkeypatch, [_column("ratio", FieldType.DOUBLE)], [(0.5,), (None,)]
    )

    assert result["ratio"].dtype == "float64"


def test_mysql_comments_reach_catalog_descriptions(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setattr(MySQLDatabase, "ping", lambda self: None)
    database = MySQLDatabase(_connection_string())

    # Run the connector's metadata queries against representative rows. Both
    # SELECTs use portable SQL except for DATABASE(), which identifies the source.
    with closing(sqlite3.connect(":memory:")) as metadata:
        metadata.create_function("DATABASE", 0, lambda: "beaver")
        metadata.executescript(
            """
            ATTACH DATABASE ':memory:' AS information_schema;
            CREATE TABLE information_schema.tables (
                table_schema, table_name, table_type, table_comment
            );
            INSERT INTO information_schema.tables VALUES
                ('beaver', 'orders', 'BASE TABLE', 'Commandes réglées'),
                ('beaver', 'plain', 'BASE TABLE', ''),
                ('beaver', 'orders_view', 'VIEW', 'VIEW'),
                ('other', 'orders', 'BASE TABLE', 'Wrong database');
            CREATE TABLE information_schema.columns (
                table_schema, table_name, column_name, data_type, is_nullable,
                ordinal_position, column_comment
            );
            INSERT INTO information_schema.columns VALUES
                ('beaver', 'orders', 'id', 'int', 'NO', 1, ''),
                ('beaver', 'orders', 'total', 'decimal', 'YES', 2, 'Net d''impôt'),
                ('other', 'orders', 'total', 'decimal', 'YES', 1, 'Wrong database');
            """
        )
        monkeypatch.setattr(database, "execute", lambda sql: pd.read_sql(sql, metadata))
        tables = normalize_tables(database.get_tables()).set_index("table_name")
        columns = normalize_columns(database.get_columns()).set_index("column_name")

    assert list(tables.index) == ["orders", "orders_view", "plain"]
    assert tables.loc["orders", "description"] == "Commandes réglées"
    assert tables.loc["orders_view", "table_type"] == "view"
    assert pd.isna(tables.loc["orders_view", "description"])
    assert pd.isna(tables.loc["plain", "description"])
    assert list(columns.index) == ["id", "total"]
    assert pd.isna(columns.loc["id", "description"])
    assert columns.loc["total", "description"] == "Net d'impôt"


def _live_connection() -> dict[str, Any]:
    # Opt in explicitly so pytest never dials a real server just because MYSQL_*
    # happens to be exported in the shell.
    if os.environ.get("AUTO_ONTOLOGY_LIVE_MYSQL") != "1":
        pytest.skip("Set AUTO_ONTOLOGY_LIVE_MYSQL=1 to run the live MySQL test")

    environment_fields = {
        "host": "MYSQL_HOST",
        "user": "MYSQL_USER",
        "password": "MYSQL_PASSWORD",
        "database": "MYSQL_DATABASE",
    }
    missing = [
        environment_name
        for environment_name in environment_fields.values()
        if not os.environ.get(environment_name)
    ]
    if missing:
        pytest.skip("Live MySQL credentials are not configured: " + ", ".join(missing))

    connection: dict[str, Any] = {
        "type": "mysql",
        **{
            field: os.environ[environment_name]
            for field, environment_name in environment_fields.items()
        },
    }
    port = os.environ.get("MYSQL_PORT")
    if port:
        connection["port"] = port
    return connection


def test_live_mysql_connector_end_to_end() -> None:
    connection = _live_connection()
    database = create_connector(build_connection_string(connection))

    try:
        assert isinstance(database, MySQLDatabase)
        assert database.dialect == "mysql"
        assert database.database_name == connection["database"]

        database.ping()
        assert database.execute("SELECT 1 AS value").iloc[0]["value"] == 1
        assert database.execute("SELECT %s AS value", ["x"]).iloc[0]["value"] == "x"

        metadata_frames = [
            database.get_tables(),
            database.get_columns(),
            database.get_views(),
            database.get_pks(),
            database.get_fks(),
            database.get_queries(),
        ]
        assert all(isinstance(frame, pd.DataFrame) for frame in metadata_frames)

        tables = database.get_tables()
        assert not tables.empty
        assert set(tables.columns) == {
            "table_schema",
            "table_name",
            "table_type",
            "description",
        }
        # MySQL has no schema namespace, so the catalog reports every table's
        # TABLE_SCHEMA as the connected database. This is what makes
        # ``qualify_table`` collapse the duplicate rather than emit db.db.table.
        assert set(tables["table_schema"]) == {database.database_name}
        assert set(tables["table_type"]) <= {"base table", "view"}

        columns = database.get_columns()
        assert not columns.empty
        assert "description" in columns.columns
        assert set(columns["table_name"]) <= set(tables["table_name"])

        # A database-qualified reference must run; a schema-qualified one built
        # by naively joining all three catalog parts must not.
        table_name = str(tables.iloc[0]["table_name"])
        qualified = f"`{database.database_name}`.`{table_name}`"
        assert (
            database.execute(f"SELECT COUNT(*) AS n FROM {qualified}").iloc[0]["n"] >= 0
        )
    finally:
        database.close()


def _column(name: str, type_code: int) -> tuple[Any, ...]:
    """A ``cursor.description`` entry as mysql-connector reports it."""
    return (name, type_code, None, None, None, None, True, 0, 63)


class Cursor:
    description = [_column("value", FieldType.LONGLONG)]
    rows: list[tuple[Any, ...]] = [(1,)]
    executed: tuple[str, list[int] | None] | None = None
    closed = False

    def execute(self, statement: str, parameters: list[int] | None = None) -> None:
        self.executed = (statement, parameters)

    def fetchall(self) -> list[tuple[Any, ...]]:
        return self.rows

    def close(self) -> None:
        self.closed = True


class Connection:
    def __init__(self, connect_kwargs: dict[str, Any] | None = None) -> None:
        self.connect_kwargs = connect_kwargs or {}
        self.cursor_instance = Cursor()
        self.pinged = False
        self.closed = False

    def cursor(self, *, dictionary: bool = False) -> Cursor:
        assert not dictionary
        return self.cursor_instance

    def ping(self, *, reconnect: bool = False) -> None:
        assert not reconnect
        self.pinged = True

    def close(self) -> None:
        self.closed = True


@pytest.mark.parametrize("read_only", [True, False])
def test_read_only_sets_the_session_before_the_statement(
    monkeypatch: MonkeyPatch, read_only: bool
) -> None:
    from unittest.mock import MagicMock

    cursor = MagicMock()
    cursor.description = None
    connection = MagicMock()
    connection.cursor.return_value = cursor
    monkeypatch.setattr(
        "auto_ontology.connectors.mysql.mysql.connector.connect",
        lambda **_kwargs: connection,
    )
    database = MySQLDatabase(_connection_string())
    cursor.reset_mock()

    database.execute("SELECT 1", read_only=read_only)

    statements = [call.args[0] for call in cursor.execute.call_args_list]
    if read_only:
        assert statements == ["SET SESSION TRANSACTION READ ONLY", "SELECT 1"]
    else:
        assert statements == ["SELECT 1"]
