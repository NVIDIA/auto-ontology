# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import struct
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest
from pytest import MonkeyPatch

from auto_ontology.connectors.base import StatementTimeout
from auto_ontology.connectors.connection_string_factory import build_connection_string
from auto_ontology.connectors.mssql import (
    MSSQLDatabase,
    _TABLE_COLUMNS,
    _COLUMN_COLUMNS,
    _VIEW_COLUMNS,
    _PK_COLUMNS,
    _FK_COLUMNS,
    _SQL_SS_TIMESTAMPOFFSET,
    _SQL_SS_UDT,
    _odbc_connection_string,
    _parse_connection_string,
)
from auto_ontology.connectors.registry import CONNECTOR_REGISTRY, create_connector


_PING_SQL = (
    "SELECT DB_NAME(), CONVERT(int, SERVERPROPERTY('ComparisonStyle')) & 1, "
    "CASE WHEN N'a' = N'A' THEN 1 ELSE 0 END"
)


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
        "mssql://analyst%40domain:p%40ss%2Fword@db.example.com:2046/sales%20data"
    ) == {
        "server": "db.example.com",
        "port": 2046,
        "user": "analyst@domain",
        "password": "p@ss/word",
        "database": "sales data",
    }


@pytest.mark.parametrize("scheme", ["mssql+pymssql", "sqlserver+pymssql"])
def test_parse_legacy_pymssql_url_with_odbc_backend(scheme: str) -> None:
    assert _parse_connection_string(
        f"{scheme}://analyst:secret@db.example.com/sales"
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

    assert "Driver={ODBC Driver 18 for SQL Server}" in connection_string
    assert "Encrypt=yes" in connection_string
    assert "TrustServerCertificate=no" in connection_string
    assert "ApplicationIntent=ReadOnly" in connection_string
    assert "Database={sales;archive}" in connection_string
    assert "PWD={p}}ss}" in connection_string


def test_parse_mssql_connection_string_requires_host_and_database() -> None:
    with pytest.raises(ValueError, match="missing a host"):
        _parse_connection_string("mssql:///sales")
    with pytest.raises(ValueError, match="missing a database"):
        _parse_connection_string("mssql://analyst:secret@db.example.com")
    with pytest.raises(ValueError, match="invalid port"):
        _parse_connection_string("mssql://analyst:secret@db.example.com:0/sales")
    assert (
        _parse_connection_string("mssql://analyst:secret@db.example.com/sales")["port"]
        == 1433
    )


@pytest.mark.parametrize(
    "scheme",
    [
        "mssql",
        "sqlserver",
        "mssql+pyodbc",
        "sqlserver+pyodbc",
        "mssql+pymssql",
        "sqlserver+pymssql",
    ],
)
def test_registry_creates_read_only_mssql_connector(
    monkeypatch: MonkeyPatch, scheme: str
) -> None:
    connections: list[FakeConnection] = []
    connects: list[tuple[str, dict[str, Any]]] = []

    def connect(connection_string: str, **kwargs: Any) -> FakeConnection:
        connects.append((connection_string, kwargs))
        connection = FakeConnection()
        connections.append(connection)
        return connection

    _mock_pyodbc(monkeypatch, connect)
    database = create_connector(f"{scheme}://analyst:secret@db.example.com/SALES")

    assert isinstance(database, MSSQLDatabase)
    assert database.database_name == "SALES"
    assert database.bound_catalog == "sales"
    assert database.dialect == "tsql"
    assert "Server={tcp:db.example.com,1433}" in connects[0][0]
    assert connects[0][1] == {"autocommit": True, "timeout": 15}
    assert database.catalog_case_sensitive is False
    assert database.identifier_case_sensitive is True
    assert connections[0].cursor_instance.executed == (_PING_SQL, None)
    assert connections[0].cursor_instance.timeout == 30
    assert connections[0].cursor_instance.closed
    assert connections[0].closed


def test_execute_returns_dataframe_binds_parameters_and_closes(
    monkeypatch: MonkeyPatch,
) -> None:
    connections: list[FakeConnection] = []
    connect_kwargs: list[dict[str, Any]] = []

    def connect(_connection_string: str, **kwargs: Any) -> FakeConnection:
        connect_kwargs.append(kwargs)
        connection = FakeConnection()
        connections.append(connection)
        return connection

    _mock_pyodbc(monkeypatch, connect)
    database = MSSQLDatabase("mssql://analyst:secret@db.example.com/sales")
    result = database.execute("SELECT ? AS value", ["hello"], timeout_s=1.2)

    assert isinstance(result, pd.DataFrame)
    assert result.to_dict(orient="records") == [{"value": "hello"}]
    assert connections[1].cursor_instance.executed == (
        "SELECT ? AS value",
        ("hello",),
    )
    assert connect_kwargs[1] == {"autocommit": True, "timeout": 2}
    assert connections[1].cursor_instance.timeout == 2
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
    def connect(_connection_string: str, **_kwargs: Any) -> FakeConnection:
        return FakeConnection(cursor=FakeCursor(description=description, rows=row))

    _mock_pyodbc(monkeypatch, connect)
    database = MSSQLDatabase("mssql://analyst:secret@db.example.com/sales")

    result = database.execute("SELECT 1, 2")

    assert result.columns.tolist() == expected_columns
    assert result.iloc[0].tolist() == list(row[0])


def test_nullable_bigint_keeps_precision_and_duplicate_labels(
    monkeypatch: MonkeyPatch,
) -> None:
    large = 2**53 + 1

    def connect(_url: str, **_kwargs: Any) -> FakeConnection:
        return FakeConnection(
            cursor=FakeCursor(
                description=[("id",), ("id",)], rows=[(large, None), (None, -large)]
            )
        )

    _mock_pyodbc(monkeypatch, connect)
    result = MSSQLDatabase("mssql://analyst:secret@db.example.com/sales").execute(
        "SELECT id, id FROM t"
    )
    assert list(result.columns) == ["id", "id"]
    assert result.values.tolist() == [[large, None], [None, -large]]


def test_schema_picker_lists_visible_schemas_without_saved_filter(
    monkeypatch: MonkeyPatch,
) -> None:
    def connect(_url: str, **_kwargs: Any) -> FakeConnection:
        return FakeConnection(
            cursor=FakeCursor(description=[("name",)], rows=[("Sales",), ("ops",)])
        )

    _mock_pyodbc(monkeypatch, connect)
    db = MSSQLDatabase("mssql://analyst:secret@db.example.com/sales", schemas=["Sales"])
    assert db.get_schemas() == ["Sales", "ops"]


_METADATA_COLUMNS = {
    "get_tables": _TABLE_COLUMNS,
    "get_columns": _COLUMN_COLUMNS,
    "get_views": _VIEW_COLUMNS,
    "get_pks": _PK_COLUMNS,
    "get_fks": _FK_COLUMNS,
}


def _assert_empty_metadata(database: MSSQLDatabase) -> None:
    for method, columns in _METADATA_COLUMNS.items():
        frame = getattr(database, method)()
        assert frame.empty, method
        assert frame.columns.tolist() == columns, method


def test_metadata_methods_return_expected_empty_shapes(
    monkeypatch: MonkeyPatch,
) -> None:
    statements: list[str] = []
    descriptions = iter([[], *_METADATA_COLUMNS.values()])  # ping, then metadata

    def connect(_connection_string: str, **_kwargs: Any) -> FakeConnection:
        cursor = FakeCursor(
            statements, description=[(name,) for name in next(descriptions)], rows=[]
        )
        return FakeConnection(cursor=cursor)

    _mock_pyodbc(monkeypatch, connect)
    database = MSSQLDatabase("mssql://analyst:secret@db.example.com/sales")
    statements.clear()
    assert list(database.get_queries().columns) == ["end_time", "query_text"]
    _assert_empty_metadata(database)

    assert "INFORMATION_SCHEMA.TABLES" in statements[0]
    assert "'view'" in statements[0]
    assert "'base table'" in statements[0]
    assert "IS_NULLABLE" in statements[1]
    assert "AS BIT" in statements[1]
    views_sql = statements[2]
    assert "FROM sys.views AS v" in views_sql
    assert "JOIN sys.schemas AS s ON s.schema_id = v.schema_id" in views_sql
    assert "LEFT JOIN sys.sql_modules AS m ON m.object_id = v.object_id" in views_sql
    assert "m.definition AS view_definition" in views_sql
    assert "s.name NOT IN ('INFORMATION_SCHEMA', 'sys')" in views_sql
    assert "v.is_ms_shipped = 0" in views_sql
    assert "PRIMARY KEY" in statements[3]
    assert "sys.foreign_key_columns" in statements[4]
    assert "OBJECT_NAME(fk.constraint_object_id) AS constraint_name" in statements[4]
    assert "parent_column_id" in statements[4]
    assert "referenced_column_id" in statements[4]
    assert "INFORMATION_SCHEMA.KEY_COLUMN_USAGE" not in statements[4]


def test_get_views_preserves_long_and_unavailable_definitions(
    monkeypatch: MonkeyPatch,
) -> None:
    definition = "CREATE VIEW dbo.long_view AS SELECT '" + "x" * 5000 + "' AS value"
    columns = ["table_schema", "table_name", "view_definition"]
    rows = [("dbo", "long_view", definition), ("dbo", "private_view", None)]

    def connect(_connection_string: str, **_kwargs: Any) -> FakeConnection:
        return FakeConnection(
            cursor=FakeCursor(description=[(column,) for column in columns], rows=rows)
        )

    _mock_pyodbc(monkeypatch, connect)
    database = MSSQLDatabase("mssql://analyst:secret@db.example.com/sales")

    result = database.get_views()

    assert result.columns.tolist() == columns
    assert list(result.itertuples(index=False, name=None)) == rows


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
        "fk_external_code",
    )

    def connect(_connection_string: str, **_kwargs: Any) -> FakeConnection:
        cursor = FakeCursor(
            statements,
            description=[
                ("table_schema",),
                ("table_name",),
                ("column_name",),
                ("referenced_schema",),
                ("referenced_table",),
                ("referenced_column",),
                ("constraint_name",),
            ],
            rows=[fk_row],
        )
        return FakeConnection(statements, cursor=cursor)

    _mock_pyodbc(monkeypatch, connect)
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
            "constraint_name": "fk_external_code",
        }
    ]
    sql = statements[0]
    assert "sys.foreign_key_columns" in sql
    assert "fk.referenced_column_id = target_column.column_id" in sql


@pytest.mark.parametrize("sqlstate", ["HYT00", "HYT01"])
def test_execute_maps_driver_query_timeout(
    monkeypatch: MonkeyPatch, sqlstate: str
) -> None:
    connections: list[FakeConnection] = []

    def connect(_connection_string: str, **_kwargs: Any) -> FakeConnection:
        cursor = TimeoutCursor(sqlstate) if connections else FakeCursor()
        connection = FakeConnection(cursor=cursor)
        connections.append(connection)
        return connection

    _mock_pyodbc(monkeypatch, connect)
    database = MSSQLDatabase("mssql://analyst:secret@db.example.com/sales")

    with pytest.raises(StatementTimeout):
        database.execute("SELECT 1", timeout_s=1)

    assert connections[-1].cursor_instance.timeout == 1
    assert connections[-1].cursor_instance.closed
    assert connections[-1].closed


def test_login_timeout_reports_connection_setup(monkeypatch: MonkeyPatch) -> None:
    def connect(_connection_string: str, **_kwargs: Any) -> FakeConnection:
        raise FakeODBCError("HYT00", "Login timeout expired")

    _mock_pyodbc(monkeypatch, connect)
    with pytest.raises(StatementTimeout, match="opening the SQL Server connection"):
        MSSQLDatabase("mssql://analyst:secret@db.example.com/sales")


def test_operation_without_explicit_budget_leaves_statement_timeout_uncapped(
    monkeypatch: MonkeyPatch,
) -> None:
    """Catalog reads pass timeout_s=None and must not inherit a 30s query cap."""
    connections: list[FakeConnection] = []

    def connect(_connection_string: str, **_kwargs: Any) -> FakeConnection:
        connection = FakeConnection()
        connections.append(connection)
        return connection

    _mock_pyodbc(monkeypatch, connect)
    database = MSSQLDatabase("mssql://analyst:secret@db.example.com/sales")

    database.execute("SELECT 1", timeout_s=2)
    database.execute("SELECT 2")

    assert connections[1].cursor_instance.timeout == 2
    assert connections[2].cursor_instance.timeout == 0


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

    def connect(_connection_string: str, **_kwargs: Any) -> FakeConnection:
        if connections:
            clock.now += connect_elapsed
        connection = FakeConnection()
        connections.append(connection)
        return connection

    _mock_pyodbc(monkeypatch, connect)
    database = MSSQLDatabase("mssql://analyst:secret@db.example.com/sales")

    if connect_elapsed == 5.0:
        with pytest.raises(StatementTimeout) as error:
            database.execute("SELECT 1", timeout_s=5)
        assert error.value.timeout_s == 5
        assert connections[1].cursor_instance.timeout is None
        assert connections[1].cursor_instance.executed is None
    else:
        database.execute("SELECT 1", timeout_s=5)
        assert connections[1].cursor_instance.timeout == 3
    assert connections[1].closed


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
        self.timeout: int | None = None
        self.closed = False
        self.executed: tuple[str, tuple[Any, ...] | None] | None = None

    def execute(
        self, statement: str, parameters: tuple[Any, ...] | None = None
    ) -> None:
        self.executed = (statement, parameters)
        if statement == _PING_SQL:
            self.description = [("name",), ("ignore_case",), ("db_ignore_case",)]
            self.rows = [("sales", 1, 0)]
        if self.statements is not None:
            self.statements.append(statement)

    def fetchall(self) -> list[tuple[Any, ...]]:
        return self.rows

    def __iter__(self) -> Iterator[tuple[Any, ...]]:
        return iter(self.rows)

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
        self.timeout = 0
        self.output_converters: dict[int, Callable[[bytes], Any]] = {}

    def add_output_converter(self, sqltype: int, func: Callable[[bytes], Any]) -> None:
        self.output_converters[sqltype] = func

    def cursor(self) -> FakeCursor:
        self.cursor_instance.timeout = self.timeout
        return self.cursor_instance

    def close(self) -> None:
        self.closed = True


def test_execute_registers_output_converters_for_special_sql_server_types(
    monkeypatch: MonkeyPatch,
) -> None:
    connections: list[FakeConnection] = []

    def connect(_connection_string: str, **_kwargs: Any) -> FakeConnection:
        connection = FakeConnection()
        connections.append(connection)
        return connection

    _mock_pyodbc(monkeypatch, connect)
    database = MSSQLDatabase("mssql://analyst:secret@db.example.com/sales")
    assert database.requires_bound_catalog is True

    converters = connections[0].output_converters
    assert set(converters) == {
        _SQL_SS_TIMESTAMPOFFSET,
        _SQL_SS_UDT,
    }

    positive_raw = struct.pack("<h5HI2h", 2026, 4, 15, 10, 30, 45, 123_456_000, 5, 30)
    assert converters[_SQL_SS_TIMESTAMPOFFSET](positive_raw) == datetime(
        2026, 4, 15, 10, 30, 45, 123456, tzinfo=timezone(timedelta(hours=5, minutes=30))
    )

    negative_raw = struct.pack("<h5HI2h", 2026, 4, 15, 10, 30, 45, 0, -5, -30)
    assert converters[_SQL_SS_TIMESTAMPOFFSET](negative_raw) == datetime(
        2026, 4, 15, 10, 30, 45, 0, tzinfo=timezone(timedelta(hours=-5, minutes=-30))
    )

    assert converters[_SQL_SS_UDT](b"\x01\xab") == "0x01ab"


def test_schema_allowlist_restricts_all_catalog_reads(monkeypatch: MonkeyPatch) -> None:
    executed: list[tuple[str, tuple[Any, ...] | None]] = []

    class _SchemaAwareCursor(FakeCursor):
        def execute(
            self, statement: str, parameters: tuple[Any, ...] | None = None
        ) -> None:
            self.executed = (statement, parameters)
            executed.append((statement, parameters))
            if statement == _PING_SQL:
                self.description = [("name",), ("ignore_case",), ("db_ignore_case",)]
                self.rows = [("sales", 1, 0)]
            elif "FROM sys.schemas" in statement:
                self.description = [("name",)]
                self.rows = [("Sales",), ("sales",), ("finance",), ("hr",)]
            elif "FROM INFORMATION_SCHEMA.TABLES" in statement:
                self.description = [
                    ("table_schema",),
                    ("table_name",),
                    ("table_type",),
                ]
                self.rows = [
                    ("Sales", "orders", "base table"),
                    ("sales", "shadow_orders", "base table"),
                    ("finance", "invoices", "base table"),
                    ("hr", "employees", "base table"),
                ]
            elif "FROM INFORMATION_SCHEMA.COLUMNS" in statement:
                self.description = [
                    ("table_schema",),
                    ("table_name",),
                    ("column_name",),
                    ("data_type",),
                    ("is_nullable",),
                    ("ordinal_position",),
                ]
                self.rows = [
                    ("Sales", "orders", "id", "int", 0, 1),
                    ("finance", "invoices", "id", "int", 0, 1),
                    ("hr", "employees", "id", "int", 0, 1),
                ]
            elif "FROM sys.views" in statement:
                self.description = [
                    ("table_schema",),
                    ("table_name",),
                    ("view_definition",),
                ]
                self.rows = [
                    ("finance", "v_invoices", "CREATE VIEW finance.v_invoices AS ..."),
                    ("hr", "v_employees", "CREATE VIEW hr.v_employees AS ..."),
                ]
            elif "PRIMARY KEY" in statement:
                self.description = [
                    ("table_schema",),
                    ("table_name",),
                    ("column_name",),
                    ("ordinal_position",),
                ]
                self.rows = [
                    ("finance", "invoices", "id", 1),
                    ("hr", "employees", "id", 1),
                ]
            elif "FROM sys.foreign_key_columns" in statement:
                self.description = [
                    ("table_schema",),
                    ("table_name",),
                    ("column_name",),
                    ("referenced_schema",),
                    ("referenced_table",),
                    ("referenced_column",),
                    ("constraint_name",),
                ]
                self.rows = [
                    (
                        "finance",
                        "invoices",
                        "order_id",
                        "Sales",
                        "orders",
                        "id",
                        "fk_order",
                    ),
                    (
                        "finance",
                        "invoices",
                        "emp_id",
                        "hr",
                        "employees",
                        "id",
                        "fk_employee",
                    ),
                    (
                        "hr",
                        "employees",
                        "mgr_id",
                        "hr",
                        "employees",
                        "id",
                        "fk_manager",
                    ),
                ]

    _mock_pyodbc(
        monkeypatch,
        lambda _cs, **_kwargs: FakeConnection(cursor=_SchemaAwareCursor()),
    )
    database = create_connector(
        "mssql://analyst:secret@db.example.com/sales",
        schemas=["Sales", "FINANCE"],
    )
    assert isinstance(database, MSSQLDatabase)
    executed.clear()

    tables = database.get_tables()
    columns = database.get_columns()
    views = database.get_views()
    pks = database.get_pks()
    fks = database.get_fks()

    # Exact match keeps only "Sales" (not "sales"), casefold fallback resolves "FINANCE" -> "finance".
    assert tables["table_schema"].tolist() == ["Sales", "finance"]
    assert columns["table_schema"].tolist() == ["Sales", "finance"]
    assert views["table_schema"].tolist() == ["finance"]
    assert pks["table_schema"].tolist() == ["finance"]
    assert fks.to_dict(orient="records") == [
        {
            "table_schema": "finance",
            "table_name": "invoices",
            "column_name": "order_id",
            "referenced_schema": "Sales",
            "referenced_table": "orders",
            "referenced_column": "id",
            "constraint_name": "fk_order",
        }
    ]
    # sys.schemas was queried once; every metadata query pushed parameterized IN (?, ?).
    assert sum("FROM sys.schemas" in sql for sql, _ in executed) == 1
    meta_params = [params for sql, params in executed if "FROM sys.schemas" not in sql]
    assert meta_params == [
        ("Sales", "finance"),
        ("Sales", "finance"),
        ("Sales", "finance"),
        ("Sales", "finance"),
        ("Sales", "finance", "Sales", "finance"),
    ]


def test_unmatched_schema_allowlist_returns_empty_frames(
    monkeypatch: MonkeyPatch,
) -> None:
    executed: list[str] = []

    class _SchemasCursor(FakeCursor):
        def execute(
            self, statement: str, parameters: tuple[Any, ...] | None = None
        ) -> None:
            executed.append(statement)
            if statement == _PING_SQL:
                self.description = [("name",), ("ignore_case",), ("db_ignore_case",)]
                self.rows = [("sales", 1, 0)]
            elif "FROM sys.schemas" in statement:
                self.description = [("name",)]
                self.rows = [("dbo",)]

    _mock_pyodbc(
        monkeypatch,
        lambda _cs, **_kwargs: FakeConnection(cursor=_SchemasCursor()),
    )
    database = MSSQLDatabase(
        "mssql://analyst:secret@db.example.com/sales", schemas=["nonexistent"]
    )
    executed.clear()

    _assert_empty_metadata(database)
    # Only the single sys.schemas lookup ran; no metadata queries were needed.
    assert len(executed) == 1
    assert "FROM sys.schemas" in executed[0]


@pytest.mark.parametrize("schemas", [None, [], ["  "]])
def test_empty_schema_allowlist_keeps_all_non_system_schemas(
    monkeypatch: MonkeyPatch, schemas: list[str] | None
) -> None:
    statements: list[str] = []
    _mock_pyodbc(
        monkeypatch, lambda _cs, **_kwargs: FakeConnection(statements=statements)
    )
    database = MSSQLDatabase(
        "mssql://analyst:secret@db.example.com/sales", schemas=schemas
    )
    statements.clear()

    database.get_tables()
    assert len(statements) == 1
    assert "FROM sys.schemas" not in statements[0]
    assert "TABLE_SCHEMA IN" not in statements[0]


class FakeODBCError(Exception):
    pass


class TimeoutCursor(FakeCursor):
    def __init__(self, sqlstate: str) -> None:
        super().__init__()
        self.sqlstate = sqlstate

    def execute(
        self, statement: str, parameters: tuple[Any, ...] | None = None
    ) -> None:
        raise FakeODBCError(self.sqlstate, "Query timeout expired")


def _mock_pyodbc(
    monkeypatch: MonkeyPatch, connect: Callable[..., FakeConnection]
) -> None:
    monkeypatch.setattr(
        "auto_ontology.connectors.mssql._import_pyodbc",
        lambda: SimpleNamespace(Error=FakeODBCError, connect=connect),
    )


def test_ingest_session_is_thread_local_and_reconnects_after_failure(
    monkeypatch: MonkeyPatch,
) -> None:
    connections: list[FakeConnection] = []

    def connect(_url: str, **kwargs: Any) -> FakeConnection:
        connection = FakeConnection()
        connections.append(connection)
        return connection

    _mock_pyodbc(monkeypatch, connect)
    database = MSSQLDatabase("mssql://analyst:secret@db.example.com/sales")
    assert connections[0].closed  # constructor ping
    with database.reuse_connection():
        database.execute("SELECT 1", timeout_s=2)
        session = connections[1]
        assert session.timeout == 2
        with database.reuse_connection():
            database.execute("SELECT 2")
        assert len(connections) == 2
        assert session.timeout == 0
        assert not session.closed
        with ThreadPoolExecutor(max_workers=1) as worker:
            worker.submit(database.execute, "SELECT 3").result()
        assert connections[2].closed
        session.cursor_instance = TimeoutCursor("08S01")
        with pytest.raises(FakeODBCError):
            database.execute("SELECT 4")
        assert session.closed
        assert len(connections) == 3
        database.execute("SELECT 5")
        assert not connections[3].closed
    assert connections[3].closed
    database.execute("SELECT 6")
    assert connections[4].closed


def test_build_connection_string_preserves_sql_server_password_whitespace() -> None:
    from auto_ontology.connectors.connection_string_factory import (
        build_connection_string,
    )
    from auto_ontology.connectors.mssql import (
        _odbc_connection_string,
        _parse_connection_string,
    )

    url = build_connection_string(
        {
            "type": "mssql",
            "host": "sql.example.com",
            "port": "1433",
            "user": "reader",
            "password": " StrongPass9! ",
            "database": "sales",
        }
    )
    parsed = _parse_connection_string(url)
    assert parsed["password"] == " StrongPass9! "
    assert "PWD={ StrongPass9! };" in _odbc_connection_string(parsed)


@pytest.mark.parametrize(
    ("host", "port", "match"),
    [
        ("sql.example.com/master#", "1433", "host"),
        ("sql.example.com?Encrypt=no", "1433", "host"),
        ("evil@sql.example.com", "1433", "host"),
        ("sql.example.com:1433", "1433", "host"),
        ("sql.example.com", "0", "port"),
        ("sql.example.com", "65536", "port"),
        ("sql.example.com", "1433/master", "port"),
        ("sql.example.com", "abc", "port"),
    ],
)
def test_build_connection_string_rejects_invalid_sql_server_endpoint(
    host: str, port: str, match: str
) -> None:
    from auto_ontology.connectors.connection_string_factory import (
        build_connection_string,
    )

    with pytest.raises(ValueError, match=match):
        build_connection_string(
            {
                "type": "mssql",
                "host": host,
                "port": port,
                "user": "reader",
                "password": "secret",
                "database": "sales",
            }
        )


def test_build_connection_string_brackets_ipv6_sql_server_host() -> None:
    from auto_ontology.connectors.connection_string_factory import (
        build_connection_string,
    )
    from auto_ontology.connectors.mssql import _parse_connection_string

    url = build_connection_string(
        {
            "type": "mssql",
            "host": "2001:db8::1",
            "port": "1433",
            "user": "reader",
            "password": "secret",
            "database": "sales",
        }
    )
    parsed = _parse_connection_string(url)
    assert parsed["server"] == "2001:db8::1"
    assert parsed["port"] == 1433


def test_get_schemas_excludes_fixed_database_role_and_guest_schemas(
    monkeypatch: MonkeyPatch,
) -> None:
    queries: list[str] = []

    def execute(
        self: MSSQLDatabase, sql: str, *args: Any, **kwargs: Any
    ) -> pd.DataFrame:
        queries.append(sql)
        return pd.DataFrame({"name": ["dbo", "sales"]})

    monkeypatch.setattr(MSSQLDatabase, "ping", lambda self: None)
    monkeypatch.setattr(MSSQLDatabase, "execute", execute)
    db = MSSQLDatabase("mssql://reader:secret@sql.example.com/sales")

    assert db.get_schemas() == ["dbo", "sales"]
    assert len(queries) == 1
    assert "'guest'" in queries[0]
    assert "schema_id NOT BETWEEN 16384 AND 16399" in queries[0]


@pytest.mark.parametrize(
    ("url", "secret_fragments"),
    [
        (
            "mssql://sa:p@sswordSecret@db.example.com:1433/sales",
            ("sswordSecret", "p@sswordSecret"),
        ),
        (
            "mssql://sa:p@ssSecret/tail@db.example.com:1433/sales",
            ("ssSecret", "tail"),
        ),
        (
            "mssql://sa:p@ssSecret?q=1@db.example.com:1433/sales",
            ("ssSecret", "q=1"),
        ),
        (
            "mssql://sa:p@ssSecret#frag@db.example.com:1433/sales",
            ("ssSecret", "frag"),
        ),
        (
            "mssql://sa:p@ss:secretPort/sales",
            ("secretPort",),
        ),
        (
            "mssql://sa:p[secretBracket]@db.example.com:1433/sales",
            ("secretBracket",),
        ),
    ],
)
def test_unencoded_reserved_chars_in_env_url_are_rejected_without_leaking_password(
    url: str,
    secret_fragments: tuple[str, ...],
    caplog: pytest.LogCaptureFixture,
) -> None:
    with pytest.raises(ValueError) as exc_info:
        _parse_connection_string(url)
    assert exc_info.value.__cause__ is None
    for fragment in secret_fragments:
        assert fragment not in str(exc_info.value)

    caplog.clear()
    with caplog.at_level("ERROR"), pytest.raises(ValueError):
        create_connector(url)
    for fragment in secret_fragments:
        assert fragment not in caplog.text
