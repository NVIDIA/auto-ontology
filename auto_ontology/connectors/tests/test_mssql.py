# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from configparser import ConfigParser
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pymssql
import pytest
from pytest import MonkeyPatch

from auto_ontology.connectors.base import StatementTimeout
from auto_ontology.connectors.connection_string_factory import build_connection_string
from auto_ontology.connectors.mssql import (
    MSSQLDatabase,
    _MSSQL_OPERATION_LOCK,
    _odbc_connection_string,
    _parse_connection_string,
)
from auto_ontology.connectors.registry import CONNECTOR_REGISTRY


def test_mssql_connector_is_registered() -> None:
    assert "mssql" in CONNECTOR_REGISTRY
    assert CONNECTOR_REGISTRY["mssql"].__name__ == "MSSQLDatabase"


def test_sqlserver_alias_is_registered() -> None:
    assert CONNECTOR_REGISTRY["sqlserver"] is CONNECTOR_REGISTRY["mssql"]


def test_build_mssql_connection_string_encodes_credentials() -> None:
    connection_string = build_connection_string(
        {
            "type": "mssql",
            "host": "db.example.com",
            "user": "analyst@domain",
            "password": "p@ss/word",
            "database": "sales data",
        }
    )

    assert connection_string == (
        "mssql://analyst%40domain:p%40ss%2Fword@db.example.com:1433/sales%20data"
    )


def test_parse_mssql_connection_string_decodes_components() -> None:
    assert _parse_connection_string(
        "mssql+pymssql://analyst%40domain:p%40ss%2Fword@db.example.com:2046/sales%20data"
    ) == {
        "server": "db.example.com",
        "port": 2046,
        "user": "analyst@domain",
        "password": "p@ss/word",
        "database": "sales data",
    }


def test_parse_mssql_odbc_url_selects_the_opt_in_driver() -> None:
    assert _parse_connection_string(
        "mssql+pyodbc://analyst:secret@db.example.com/sales"
    ) == {
        "server": "db.example.com",
        "port": 1433,
        "user": "analyst",
        "password": "secret",
        "database": "sales",
    }


def test_odbc_connection_string_escapes_values_and_requires_tls() -> None:
    connection_string = _odbc_connection_string(
        {
            "server": "db.example.com",
            "port": 1433,
            "database": "sales;archive",
            "user": "analyst",
            "password": "p}ss",
        }
    )

    assert "Encrypt=yes" in connection_string
    assert "TrustServerCertificate=no" in connection_string
    assert "Database={sales;archive}" in connection_string
    assert "PWD={p}}ss}" in connection_string


def test_parse_mssql_connection_string_requires_host_and_database() -> None:
    with pytest.raises(ValueError, match="missing a host"):
        _parse_connection_string("mssql:///sales")
    with pytest.raises(ValueError, match="missing a database"):
        _parse_connection_string("mssql://analyst:secret@db.example.com")


def test_registry_creates_read_only_mssql_connector(monkeypatch: MonkeyPatch) -> None:
    connections: list[FakeConnection] = []
    connect_kwargs: list[dict[str, Any]] = []

    def connect(**kwargs: Any) -> FakeConnection:
        connect_kwargs.append(kwargs)
        connection = FakeConnection()
        connections.append(connection)
        return connection

    monkeypatch.setattr("auto_ontology.connectors.mssql.pymssql.connect", connect)
    database = MSSQLDatabase("mssql://analyst:secret@db.example.com/SALES")

    assert database.database_name == "SALES"
    assert database.bound_catalog == "sales"
    assert database.dialect == "tsql"
    assert connections[0].cursor_instance.executed == ("SELECT DB_NAME()", None)
    assert connect_kwargs[0]["read_only"] is True
    assert connect_kwargs[0]["encryption"] == "require"
    assert connect_kwargs[0]["login_timeout"] == 15
    assert connect_kwargs[0]["timeout"] == 30
    assert connect_kwargs[0]["autocommit"] is True
    assert connections[0].closed


def test_execute_returns_dataframe_binds_parameters_and_closes(
    monkeypatch: MonkeyPatch,
) -> None:
    connections: list[FakeConnection] = []
    connect_kwargs: list[dict[str, Any]] = []

    def connect(**kwargs: Any) -> FakeConnection:
        connect_kwargs.append(kwargs)
        connection = FakeConnection()
        connections.append(connection)
        return connection

    monkeypatch.setattr("auto_ontology.connectors.mssql.pymssql.connect", connect)
    database = MSSQLDatabase("mssql://analyst:secret@db.example.com/sales")
    result = database.execute("SELECT %s AS value", ["hello"], timeout_s=1.2)

    assert isinstance(result, pd.DataFrame)
    assert result.to_dict(orient="records") == [{"value": "hello"}]
    assert connections[1].cursor_instance.executed == (
        "SELECT %s AS value",
        ("hello",),
    )
    assert connect_kwargs[1]["login_timeout"] == 2
    assert connect_kwargs[1]["timeout"] == 2
    assert connect_kwargs[1]["read_only"] is True
    assert connections[1].query_timeouts == [2, 0]
    assert connections[1].cursor_instance.as_dict is False
    assert connections[1].cursor_instance.closed
    assert connections[1].closed


@pytest.mark.parametrize(
    ("description", "row", "expected_columns"),
    [
        ([("",)], [(9,)], [""]),
        ([("id",), ("id",)], [(1, 2)], ["id", "id"]),
    ],
    ids=["unnamed-expression", "duplicate-column-name"],
)
def test_execute_preserves_positional_result_values(
    monkeypatch: MonkeyPatch,
    description: list[tuple[str]],
    row: list[tuple[int, ...]],
    expected_columns: list[str],
) -> None:
    def connect(**_kwargs: Any) -> FakeConnection:
        return FakeConnection(cursor=FakeCursor(description=description, rows=row))

    monkeypatch.setattr("auto_ontology.connectors.mssql.pymssql.connect", connect)
    database = MSSQLDatabase("mssql://analyst:secret@db.example.com/sales")

    result = database.execute("SELECT 1, 2")

    assert result.columns.tolist() == expected_columns
    assert result.iloc[0].tolist() == list(row[0])


def test_metadata_methods_return_expected_empty_shapes(
    monkeypatch: MonkeyPatch,
) -> None:
    statements: list[str] = []

    def connect(**_kwargs: Any) -> FakeConnection:
        return FakeConnection(statements)

    monkeypatch.setattr("auto_ontology.connectors.mssql.pymssql.connect", connect)
    database = MSSQLDatabase("mssql://analyst:secret@db.example.com/sales")
    statements.clear()

    assert list(database.get_queries().columns) == ["end_time", "query_text"]
    for method in (
        database.get_tables,
        database.get_columns,
        database.get_views,
        database.get_pks,
        database.get_fks,
    ):
        assert isinstance(method(), pd.DataFrame)

    assert "INFORMATION_SCHEMA.TABLES" in statements[0]
    assert "'view'" in statements[0]
    assert "'base table'" in statements[0]
    assert "IS_NULLABLE" in statements[1]
    assert "AS BIT" in statements[1]
    assert "INFORMATION_SCHEMA.VIEWS" in statements[2]
    assert "PRIMARY KEY" in statements[3]
    assert "sys.foreign_key_columns" in statements[4]
    assert "parent_column_id" in statements[4]
    assert "referenced_column_id" in statements[4]
    assert "INFORMATION_SCHEMA.KEY_COLUMN_USAGE" not in statements[4]


def test_get_fks_discovers_reference_to_standalone_unique_index(
    monkeypatch: MonkeyPatch,
) -> None:
    statements: list[str] = []
    fk_row = (
        "dbo",
        "orders",
        "customer_code",
        "dbo",
        "customers",
        "external_code",
    )

    def connect(**_kwargs: Any) -> FakeConnection:
        cursor = FakeCursor(
            statements,
            description=[
                ("table_schema",),
                ("table_name",),
                ("column_name",),
                ("referenced_schema",),
                ("referenced_table",),
                ("referenced_column",),
            ],
            rows=[fk_row],
        )
        return FakeConnection(statements, cursor=cursor)

    monkeypatch.setattr("auto_ontology.connectors.mssql.pymssql.connect", connect)
    database = MSSQLDatabase("mssql://analyst:secret@db.example.com/sales")
    statements.clear()

    result = database.get_fks()

    assert result.to_dict(orient="records") == [
        {
            "table_schema": "dbo",
            "table_name": "orders",
            "column_name": "customer_code",
            "referenced_schema": "dbo",
            "referenced_table": "customers",
            "referenced_column": "external_code",
        }
    ]
    sql = statements[0]
    assert "sys.foreign_key_columns" in sql
    assert "fk.referenced_column_id = target_column.column_id" in sql


def test_freetds_config_requires_trusted_hostname_validation() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    config = ConfigParser()
    config.read(repo_root / "freetds.conf", encoding="utf-8")
    settings = config["global"]

    assert settings["ca file"] == "system"
    assert settings.getint("timeout") == 30
    assert settings.getboolean("check certificate hostname")
    assert "certificate hostname" not in settings
    dockerfile = (repo_root / "Dockerfile").read_text(encoding="utf-8")
    assert "COPY freetds.conf /etc/freetds/freetds.conf" in dockerfile
    assert "FREETDSCONF=/etc/freetds/freetds.conf" in dockerfile


def test_execute_maps_driver_query_timeout(monkeypatch: MonkeyPatch) -> None:
    calls = 0
    connections: list[FakeConnection] = []

    def connect(**_kwargs: Any) -> FakeConnection:
        nonlocal calls
        calls += 1
        if calls == 1:
            connection = FakeConnection()
        else:
            connection = FakeConnection(cursor=TimeoutCursor())
        connections.append(connection)
        return connection

    monkeypatch.setattr("auto_ontology.connectors.mssql.pymssql.connect", connect)
    database = MSSQLDatabase("mssql://analyst:secret@db.example.com/sales")

    with pytest.raises(StatementTimeout):
        database.execute("SELECT 1", timeout_s=1)

    assert connections[-1].query_timeouts == [1, 0]


def test_login_timeout_reports_connection_setup(monkeypatch: MonkeyPatch) -> None:
    def connect(**_kwargs: Any) -> FakeConnection:
        raise pymssql.OperationalError("login timeout")

    monkeypatch.setattr("auto_ontology.connectors.mssql.pymssql.connect", connect)
    with pytest.raises(StatementTimeout, match="opening the SQL Server connection"):
        MSSQLDatabase("mssql://analyst:secret@db.example.com/sales")


def test_operation_without_explicit_budget_uses_finite_default(
    monkeypatch: MonkeyPatch,
) -> None:
    connections: list[FakeConnection] = []

    def connect(**_kwargs: Any) -> FakeConnection:
        connection = FakeConnection()
        connections.append(connection)
        return connection

    monkeypatch.setattr("auto_ontology.connectors.mssql.pymssql.connect", connect)
    database = MSSQLDatabase("mssql://analyst:secret@db.example.com/sales")

    database.execute("SELECT 1", timeout_s=2)
    database.execute("SELECT 2")

    assert connections[1].query_timeouts == [2, 0]
    assert connections[2].query_timeouts == [30, 0]


def test_mssql_operations_share_a_process_wide_timeout_lock(
    monkeypatch: MonkeyPatch,
) -> None:
    connect_started = threading.Event()
    connections: list[FakeConnection] = []

    def connect(**_kwargs: Any) -> FakeConnection:
        connect_started.set()
        connection = FakeConnection()
        connections.append(connection)
        return connection

    monkeypatch.setattr("auto_ontology.connectors.mssql.pymssql.connect", connect)
    database = MSSQLDatabase("mssql://analyst:secret@db.example.com/sales")
    connect_started.clear()
    operation_started = threading.Event()

    def execute() -> None:
        operation_started.set()
        database.execute("SELECT 1")

    with _MSSQL_OPERATION_LOCK:
        worker = threading.Thread(target=execute)
        worker.start()
        assert operation_started.wait(timeout=1)
        assert not connect_started.wait(timeout=0.05)

    assert connect_started.wait(timeout=1)
    worker.join(timeout=1)
    assert not worker.is_alive()


def test_operation_times_out_waiting_for_another_connection(
    monkeypatch: MonkeyPatch,
) -> None:
    connections: list[FakeConnection] = []

    def connect(**_kwargs: Any) -> FakeConnection:
        connection = FakeConnection()
        connections.append(connection)
        return connection

    monkeypatch.setattr("auto_ontology.connectors.mssql.pymssql.connect", connect)
    database = MSSQLDatabase("mssql://analyst:secret@db.example.com/sales")

    with ThreadPoolExecutor(max_workers=1) as worker, _MSSQL_OPERATION_LOCK:
        operation = worker.submit(database.execute, "SELECT 1", timeout_s=0.05)
        with pytest.raises(StatementTimeout, match="was busy"):
            operation.result(timeout=1)

    assert len(connections) == 1
    assert not database.execute("SELECT 1").empty


@pytest.mark.parametrize("connect_elapsed", [2.4, 5.0])
def test_connection_setup_consumes_operation_budget(
    monkeypatch: MonkeyPatch, connect_elapsed: float
) -> None:
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(
        "auto_ontology.connectors.mssql.time",
        SimpleNamespace(monotonic=lambda: clock.now),
    )
    connections: list[FakeConnection] = []

    def connect(**_kwargs: Any) -> FakeConnection:
        if connections:
            clock.now += connect_elapsed
        connection = FakeConnection()
        connections.append(connection)
        return connection

    monkeypatch.setattr("auto_ontology.connectors.mssql.pymssql.connect", connect)
    database = MSSQLDatabase("mssql://analyst:secret@db.example.com/sales")

    if connect_elapsed == 5.0:
        with pytest.raises(StatementTimeout, match="before the statement started"):
            database.execute("SELECT 1", timeout_s=5)
        assert connections[1].cursor_instance.executed is None
        assert connections[1].query_timeouts == [0]
    else:
        database.execute("SELECT 1", timeout_s=5)
        assert connections[1].query_timeouts == [3, 0]
    assert connections[1].closed


def test_odbc_poc_binds_parameters_and_scopes_query_timeout(
    monkeypatch: MonkeyPatch,
) -> None:
    class FakeODBCError(Exception):
        pass

    executions: list[tuple[str, tuple[Any, ...] | None, int]] = []
    connects: list[tuple[str, dict[str, Any]]] = []
    query_error: BaseException | None = None
    connect_error: BaseException | None = None

    class ODBCCursor:
        description = [("value",)]

        def __init__(self, connection: "ODBCConnection") -> None:
            self.connection = connection
            self.timeout = connection.timeout
            self.closed = False
            self.rows: list[tuple[Any, ...]] = []

        def execute(
            self, statement: str, parameters: tuple[Any, ...] | None = None
        ) -> None:
            if query_error is not None:
                raise query_error
            executions.append((statement, parameters, self.timeout))
            self.rows = [("sales",)] if statement == "SELECT DB_NAME()" else [("ok",)]

        def fetchall(self) -> list[tuple[Any, ...]]:
            return self.rows

        def close(self) -> None:
            self.closed = True

    class ODBCConnection:
        def __init__(self) -> None:
            self.timeout = 0
            self.closed = False

        def cursor(self) -> ODBCCursor:
            return ODBCCursor(self)

        def close(self) -> None:
            self.closed = True

    def connect(connection_string: str, **kwargs: Any) -> ODBCConnection:
        if connect_error is not None:
            raise connect_error
        connects.append((connection_string, kwargs))
        return ODBCConnection()

    monkeypatch.setitem(
        sys.modules,
        "pyodbc",
        SimpleNamespace(Error=FakeODBCError, connect=connect),
    )
    database = MSSQLDatabase("mssql+pyodbc://analyst:p%7Dss@db.example.com/sales")
    result = database.execute("SELECT ? AS value", ["hello"], timeout_s=2.1)

    assert result.to_dict(orient="records") == [{"value": "ok"}]
    assert connects[-1][1] == {"autocommit": True, "timeout": 3}
    assert "Driver={ODBC Driver 18 for SQL Server}" in connects[0][0]
    assert "Encrypt=yes" in connects[0][0]
    assert "TrustServerCertificate=no" in connects[0][0]
    assert executions[-1] == ("SELECT ? AS value", ("hello",), 3)

    query_error = FakeODBCError("HYT00", "Query timeout expired")
    with pytest.raises(StatementTimeout):
        database.execute("SELECT 1", timeout_s=2)

    connect_error = FakeODBCError("HYT00", "Login timeout expired")
    with pytest.raises(StatementTimeout, match="opening the SQL Server connection"):
        MSSQLDatabase("mssql+pyodbc://analyst:secret@db.example.com/sales")


class FakeCursor:
    def __init__(
        self,
        statements: list[str] | None = None,
        *,
        description: list[tuple[str]] | None = None,
        rows: list[tuple[Any, ...]] | None = None,
    ) -> None:
        self.statements = statements
        self.description = description if description is not None else [("value",)]
        self.rows = rows if rows is not None else [("hello",)]
        self.as_dict = False
        self.closed = False
        self.executed: tuple[str, tuple[Any, ...] | None] | None = None

    def execute(
        self, statement: str, parameters: tuple[Any, ...] | None = None
    ) -> None:
        self.executed = (statement, parameters)
        if self.statements is not None:
            self.statements.append(statement)

    def fetchone(self) -> tuple[str]:
        return ("sales",)

    def fetchall(self) -> list[tuple[Any, ...]]:
        return self.rows

    def close(self) -> None:
        self.closed = True


class FakeConnection:
    def __init__(
        self,
        statements: list[str] | None = None,
        cursor: FakeCursor | None = None,
    ) -> None:
        self.cursor_instance = cursor or FakeCursor(statements)
        self.closed = False
        self.query_timeouts: list[int] = []
        self._conn = FakeMSSQLConnection(self.query_timeouts)

    def cursor(self, *, as_dict: bool = False) -> FakeCursor:
        self.cursor_instance.as_dict = as_dict
        return self.cursor_instance

    def close(self) -> None:
        self.closed = True


class FakeMSSQLConnection:
    def __init__(self, query_timeouts: list[int]) -> None:
        self._query_timeouts = query_timeouts

    @property
    def query_timeout(self) -> int:
        return self._query_timeouts[-1] if self._query_timeouts else 0

    @query_timeout.setter
    def query_timeout(self, value: int) -> None:
        self._query_timeouts.append(value)


class TimeoutCursor(FakeCursor):
    def execute(
        self, statement: str, parameters: tuple[Any, ...] | None = None
    ) -> None:
        raise pymssql.OperationalError("query timeout")
