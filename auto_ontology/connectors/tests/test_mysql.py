# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import uuid
from typing import Any

import mysql.connector
import pandas as pd
import pytest
from pytest import MonkeyPatch

from auto_ontology.connectors.connection_string_factory import build_connection_string
from auto_ontology.connectors.mysql import MySQLDatabase, _parse_connection_string
from auto_ontology.connectors.registry import create_connector
from auto_ontology.retrieval.text_to_sql.chat_sql import execute_chat_sql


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
    assert database.supports_read_only is True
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
            ("id",),
            ("id",),
            ("name",),
            ("name",),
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


def test_execute_read_only_starts_transaction_and_closes_connection(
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

    result = database.execute("SELECT %s AS value", [1], read_only=True)

    assert result.to_dict(orient="records") == [{"value": 1}]
    assert connections[1].cursor_instance.statements == [
        ("START TRANSACTION READ ONLY", None),
        ("SELECT %s AS value", [1]),
    ]
    assert connections[1].cursor_instance.closed
    assert connections[1].closed


def test_chat_sql_executes_mysql_read_only_and_capped(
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

    result = execute_chat_sql(database, "SELECT 1 AS value", timeout_s=5)

    assert result.to_dict(orient="records") == [{"value": 1}]
    assert connections[1].cursor_instance.statements == [
        ("SET SESSION max_execution_time = %s", (5000,)),
        ("START TRANSACTION READ ONLY", None),
        ("SELECT 1 AS value", None),
    ]
    assert connections[1].closed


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
        assert set(tables.columns) == {"table_schema", "table_name", "table_type"}
        # MySQL has no schema namespace, so the catalog reports every table's
        # TABLE_SCHEMA as the connected database. This is what makes
        # ``qualify_table`` collapse the duplicate rather than emit db.db.table.
        assert set(tables["table_schema"]) == {database.database_name}
        assert set(tables["table_type"]) <= {"base table", "view"}

        columns = database.get_columns()
        assert not columns.empty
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


_ER_CANT_EXECUTE_IN_READ_ONLY_TRANSACTION = 1792
_ER_CANT_CHANGE_TX_CHARACTERISTICS = 1568
_PRIVILEGE_OR_ENGINE_ERRNOS = frozenset({1044, 1142, 1286, 1419, 3161})


def test_live_mysql_read_only_refuses_writes() -> None:
    connection = _live_connection()
    database = create_connector(build_connection_string(connection))

    try:
        assert isinstance(database, MySQLDatabase)
        rows = database.execute("SELECT 1 AS value", read_only=True)
        assert rows.iloc[0]["value"] == 1

        with pytest.raises(mysql.connector.Error) as caught:
            database.execute("SET TRANSACTION READ WRITE", read_only=True)
        assert caught.value.errno == _ER_CANT_CHANGE_TX_CHARACTERISTICS

        tables = database.get_tables()
        base_tables = tables[tables["table_type"] == "base table"]
        if not base_tables.empty:
            table_name = str(base_tables.iloc[0]["table_name"])
            qualified = f"`{database.database_name}`.`{table_name}`"
            with pytest.raises(mysql.connector.Error) as lock_err:
                database.execute(
                    f"SELECT * FROM {qualified} LIMIT 1 FOR UPDATE",
                    read_only=True,
                    timeout_s=10,
                )
            assert lock_err.value.errno == _ER_CANT_EXECUTE_IN_READ_ONLY_TRANSACTION
    finally:
        database.close()


def test_live_mysql_read_only_blocks_nontransactional_writes() -> None:
    """Verify ``START TRANSACTION READ ONLY`` stops writes to InnoDB and MyISAM.

    MyISAM is nontransactional, so closing the connection cannot undo a write
    that was allowed to run; the server must reject the write up front (errno
    1792), including when triggered by a stored function invoked from a view.
    """
    connection = _live_connection()
    database = create_connector(build_connection_string(connection))
    suffix = uuid.uuid4().hex[:8]
    innodb_table = f"ao_ro_innodb_{suffix}"
    myisam_table = f"ao_ro_myisam_{suffix}"
    writer_fn = f"ao_ro_write_{suffix}"
    writer_view = f"ao_ro_view_{suffix}"

    try:
        assert isinstance(database, MySQLDatabase)
        try:
            database.execute(f"CREATE TABLE `{innodb_table}` (id INT) ENGINE=InnoDB")
            database.execute(f"CREATE TABLE `{myisam_table}` (id INT) ENGINE=MyISAM")
        except mysql.connector.Error as exc:
            if exc.errno in _PRIVILEGE_OR_ENGINE_ERRNOS:
                pytest.skip(f"Live MySQL cannot create InnoDB/MyISAM tables: {exc}")
            raise

        for table in (innodb_table, myisam_table):
            with pytest.raises(mysql.connector.Error) as caught:
                database.execute(
                    f"INSERT INTO `{table}` VALUES (1)",
                    read_only=True,
                    timeout_s=10,
                )
            assert caught.value.errno == _ER_CANT_EXECUTE_IN_READ_ONLY_TRANSACTION
            rows = database.execute(f"SELECT COUNT(*) AS n FROM `{table}`")
            assert rows.iloc[0]["n"] == 0

        try:
            database.execute(
                f"CREATE FUNCTION `{writer_fn}`() RETURNS INT MODIFIES SQL DATA "
                f"BEGIN INSERT INTO `{myisam_table}` VALUES (1); RETURN 1; END"
            )
            database.execute(
                f"CREATE VIEW `{writer_view}` AS SELECT `{writer_fn}`() AS v"
            )
        except mysql.connector.Error as exc:
            if exc.errno in _PRIVILEGE_OR_ENGINE_ERRNOS:
                return
            raise

        with pytest.raises(mysql.connector.Error) as view_err:
            database.execute(
                f"SELECT * FROM `{writer_view}`",
                read_only=True,
                timeout_s=10,
            )
        assert view_err.value.errno == _ER_CANT_EXECUTE_IN_READ_ONLY_TRANSACTION
        rows = database.execute(f"SELECT COUNT(*) AS n FROM `{myisam_table}`")
        assert rows.iloc[0]["n"] == 0
    finally:
        for ddl in (
            f"DROP VIEW IF EXISTS `{writer_view}`",
            f"DROP FUNCTION IF EXISTS `{writer_fn}`",
            f"DROP TABLE IF EXISTS `{myisam_table}`",
            f"DROP TABLE IF EXISTS `{innodb_table}`",
        ):
            try:
                database.execute(ddl)
            except mysql.connector.Error:
                pass
        database.close()


class Cursor:
    description = [("value",)]
    rows: list[tuple[Any, ...]] = [(1,)]
    executed: tuple[str, list[int] | None] | None = None
    closed = False

    def __init__(self) -> None:
        self.statements: list[tuple[str, Any]] = []

    def execute(self, statement: str, parameters: Any = None) -> None:
        self.executed = (statement, parameters)
        self.statements.append((statement, parameters))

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
