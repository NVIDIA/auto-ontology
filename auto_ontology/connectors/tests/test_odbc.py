# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generic ODBC connector, against a fake pyodbc.

The ``odbc`` extra is optional and CI does not install it, so every unit test
swaps in a fake ``pyodbc`` module. The live tests, against a real DBMS, are in
``test_odbc_live.py`` and run only when ``AUTO_ONTOLOGY_ODBC_TEST_URL`` names a
real ``odbc://`` connection.
"""

from __future__ import annotations

import sys
from decimal import Decimal, InvalidOperation
from types import SimpleNamespace
from typing import Any

import pytest
from pytest import MonkeyPatch
from sqlglot.dialects import DIALECTS

from auto_ontology.connectors.base import StatementTimeout
from auto_ontology.connectors.connection_string_factory import build_connection_string
from auto_ontology.connectors.odbc import (
    _DECIMAL_CHECK_SQL,
    ODBCConfigurationError,
    ODBCDatabase,
    _dialect_for,
    _nullable,
    _odbc_connection_string,
    _odbc_value,
    _label,
    _parse_connection_string,
    _text,
)
from auto_ontology.connectors.registry import (
    CONNECTOR_REGISTRY,
    create_connector,
    redact_connection_string,
)

URL = "odbc://dba:s3cret@/?dsn=MyDSN"


class FakeError(Exception):
    """Stands in for ``pyodbc.Error``: SQLSTATE first, then the message."""


class FakeCursor:
    def __init__(self, conn: "FakeConnection") -> None:
        self.conn = conn
        self.description: Any = None
        self._rows: list[tuple[Any, ...]] = []

    def execute(self, sql: str, *params: Any) -> "FakeCursor":
        self.conn.executed.append((sql, params, self.conn.timeout))
        if self.conn.fail_with:
            raise FakeError(self.conn.fail_with, "boom")
        result = self.conn.responses.get(sql)
        if result is None:
            self.description, self._rows = None, []
        else:
            names, rows = result
            self.description = [(n, int, None, None, None, None, None) for n in names]
            self._rows = rows
        return self

    def _catalog(self, name: str, **kwargs: Any) -> "FakeCursor":
        if name in self.conn.unsupported:
            raise FakeError("HYC00", "optional feature not implemented")
        self.conn.catalog_calls.append((name, kwargs))
        if name == "tables" and kwargs.get("catalog") == "%":
            self._rows = [(c, None, None, None, None) for c in self.conn.catalogs]
        else:
            self._rows = self.conn.catalog.get(name, [])
        return self

    # ODBC 2 / 3 column names are deliberately inconsistent, like real drivers.
    def tables(self, **kwargs: Any) -> "FakeCursor":
        return self._catalog("tables", **kwargs)

    def columns(self, **kwargs: Any) -> "FakeCursor":
        return self._catalog("columns", **kwargs)

    def primaryKeys(self, **kwargs: Any) -> "FakeCursor":  # noqa: N802
        return self._catalog("primaryKeys", **kwargs)

    def foreignKeys(self, **kwargs: Any) -> "FakeCursor":  # noqa: N802
        return self._catalog("foreignKeys", **kwargs)

    def getTypeInfo(self, *_: Any) -> "FakeCursor":  # noqa: N802
        self._rows = [(self.conn.varchar_name,)]
        return self

    def fetchall(self) -> list[tuple[Any, ...]]:
        return list(self._rows)

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._rows[0] if self._rows else None

    def close(self) -> None:
        pass


class FakeConnection:
    def __init__(self, dbms: str, catalog: str) -> None:
        # 92 is SQL_CATALOG_USAGE: 17 = catalog allowed in DML and table definitions.
        self.info = {17: dbms, 18: "1.0", 29: '"', 16: catalog, 41: ".", 92: 17}
        self.timeout = 0
        self.executed: list[tuple[str, tuple[Any, ...], int]] = []
        self.responses: dict[str, tuple[list[str], list[tuple[Any, ...]]]] = {}
        self.catalog: dict[str, list[tuple[Any, ...]]] = {}
        self.unsupported: set[str] = set()
        self.catalogs: list[str] = ["Demo", "Other"]
        self.catalog_calls: list[tuple[str, dict[str, Any]]] = []
        self.attrs: list[tuple[int, str]] = []

        self.fail_with: str | None = None
        self.varchar_name = "varchar"
        self.closed = False

    def getinfo(self, key: int) -> Any:
        if key not in self.info:  # as a driver reports an unsupported type
            raise FakeError("HY096", f"info type {key} not supported")
        return self.info[key]

    def set_attr(self, attr: int, value: str) -> None:
        self.attrs.append((attr, value))
        self.info[16] = value

    def cursor(self) -> FakeCursor:
        return FakeCursor(self)

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def fake(monkeypatch: MonkeyPatch) -> SimpleNamespace:
    state = SimpleNamespace(conn=FakeConnection("OpenLink Virtuoso", "Demo"), seen=None)

    def connect(connection_string: str, **kwargs: Any) -> FakeConnection:
        state.seen = (connection_string, kwargs)
        return state.conn

    module = SimpleNamespace(
        connect=connect,
        Error=FakeError,
        SQL_VARCHAR=12,
    )
    monkeypatch.setitem(sys.modules, "pyodbc", module)
    return state


def _populate(conn: FakeConnection) -> None:
    conn.catalog["tables"] = [
        ("Demo", "demo", "Orders", "TABLE", None),
        ("Demo", "demo", "Customers", "TABLE", None),
        ("Demo", "demo", "OrderView", "VIEW", None),
        ("Demo", "sales", "Invoices", "TABLE", None),
        ("Demo", "INFORMATION_SCHEMA", "TABLES", "VIEW", None),
        ("Demo", "sys", "Internal", "SYSTEM TABLE", None),
        ("Other", "demo", "Elsewhere", "TABLE", None),
    ]
    row = lambda t, c, nullable, pos: (  # noqa: E731
        "Demo",
        "demo",
        t,
        c,
        4,
        "INTEGER",
        10,
        4,
        0,
        10,
        nullable,
        None,
        None,
        4,
        None,
        None,
        pos,
        "",
    )
    conn.catalog["columns"] = [
        row("Orders", "Id", 0, 1),
        row("Orders", "CustomerId", 1, 2),
        row("Customers", "Id", 0, 1),
        row("Customers", "Note", 2, 2),
        # Columns of a system table SQLTables is filtered of: orphans, dropped.
        (
            "Demo",
            "sys",
            "Internal",
            "Hidden",
            4,
            "INTEGER",
            10,
            4,
            0,
            10,
            1,
            None,
            None,
            4,
            None,
            None,
            1,
            "",
        ),
        (
            "Other",
            "demo",
            "Elsewhere",
            "X",
            4,
            "INTEGER",
            10,
            4,
            0,
            10,
            1,
            None,
            None,
            4,
            None,
            None,
            1,
            "",
        ),
    ]
    conn.catalog["primaryKeys"] = [
        ("Demo", "demo", "Orders", "Id", 1, "pk", None, None, None)
    ]
    conn.catalog["foreignKeys"] = [
        (
            "Demo",
            "demo",
            "Customers",
            "Id",
            "Demo",
            "demo",
            "Orders",
            "CustomerId",
            1,
            3,
            3,
            "fk",
            "pk",
        )
    ]
    conn.responses[
        'SELECT table_schema, table_name, view_definition FROM "Demo".information_schema.views'
    ] = (
        ["table_schema", "table_name", "view_definition"],
        [("demo", "OrderView", "create view ...")],
    )


# ----------------------------------------------------------------------
# URL parsing and connection-string building
# ----------------------------------------------------------------------


def test_dsn_url_builds_driver_connection_string() -> None:
    settings = _parse_connection_string(URL)
    assert _odbc_connection_string(settings) == "DSN=MyDSN;UID=dba;PWD=s3cret"


def test_driver_url_passes_other_params_through_as_attributes() -> None:
    settings = _parse_connection_string(
        "odbc://u:p@/?driver=My+Driver&Server=db.example&Port=1111&dialect=Postgres"
    )
    built = _odbc_connection_string(settings)
    assert built == "Driver=My Driver;Server=db.example;Port=1111;UID=u;PWD=p"
    assert settings["dialect"] == "postgres"


def test_requires_exactly_one_of_dsn_and_driver() -> None:
    with pytest.raises(ValueError, match="one of dsn="):
        _parse_connection_string("odbc://u:p@/")
    with pytest.raises(ValueError, match="only one of"):
        _parse_connection_string("odbc://u:p@/?dsn=a&driver=b")


@pytest.mark.parametrize("name", ["PWD", "password", "Password"])
def test_password_in_query_string_is_refused(name: str) -> None:
    with pytest.raises(ValueError, match="userinfo"):
        _parse_connection_string(f"odbc://u@/?dsn=a&{name}=x")


def test_special_characters_are_brace_quoted_only_when_needed() -> None:
    assert _odbc_value("plain") == "plain"
    assert _odbc_value("a;b") == "{a;b}"
    assert _odbc_value("a}b") == "{a}}b}"
    assert _odbc_value(" pad") == "{ pad}"


def test_password_is_redacted_from_logs() -> None:
    assert "s3cret" not in redact_connection_string(URL)


def test_factory_builds_odbc_url() -> None:
    url = build_connection_string(
        {"type": "odbc", "dsn": "Local Virtuoso", "user": "dba", "password": "p@ss/w"}
    )
    settings = _parse_connection_string(url)
    assert settings["dsn"] == "Local Virtuoso"
    assert (settings["user"], settings["password"]) == ("dba", "p@ss/w")


def test_factory_rejects_password_attribute_and_dsn_driver_mix() -> None:
    with pytest.raises(ValueError):
        build_connection_string(
            {"type": "odbc", "driver": "D", "attributes": {"PWD": "x"}}
        )
    with pytest.raises(ValueError):
        build_connection_string({"type": "odbc", "dsn": "a", "driver": "b"})


# ----------------------------------------------------------------------
# Dialect contract
# ----------------------------------------------------------------------


def test_registered_and_class_level_dialect_is_known_to_sqlglot() -> None:
    assert CONNECTOR_REGISTRY["odbc"] is ODBCDatabase
    known = {name.lower() for name in DIALECTS}
    assert ODBCDatabase.dialect.fget(None) in known  # type: ignore[attr-defined]
    for _, dialect in __import__(
        "auto_ontology.connectors.odbc", fromlist=["_DBMS_DIALECTS"]
    )._DBMS_DIALECTS:
        assert dialect in known


@pytest.mark.parametrize(
    ("dbms", "dialect"),
    [
        ("Microsoft SQL Server", "tsql"),
        ("MS SQL Server ", "tsql"),  # the OpenLink UDA agent's name, padded
        ("PostgreSQL", "postgres"),
        ("OpenLink Virtuoso", "tsql"),  # TOP n, not LIMIT
        ("Some Unknown DBMS", "postgres"),
    ],
)
def test_dialect_is_inferred_from_the_dbms_name(dbms: str, dialect: str) -> None:
    assert _dialect_for(dbms) == dialect


def test_nullable_codes() -> None:
    assert (_nullable(0), _nullable(1), _nullable(2), _nullable(None)) == (
        False,
        True,
        None,
        None,
    )


# ----------------------------------------------------------------------
# Connector, against the fake driver
# ----------------------------------------------------------------------


def test_connect_reads_driver_metadata(fake: SimpleNamespace) -> None:
    db = create_connector(URL)
    assert isinstance(db, ODBCDatabase)
    assert (db.dbms_name, db.dialect, db.database_name) == (
        "OpenLink Virtuoso",
        "tsql",
        "Demo",
    )
    assert fake.seen[0] == "DSN=MyDSN;UID=dba;PWD=s3cret"
    # Virtuoso has no TEXT type; the cast type comes from SQLGetTypeInfo.
    assert db.text_cast_type == "VARCHAR"


def test_dialect_override_and_metadata_database(fake: SimpleNamespace) -> None:
    db = ODBCDatabase("odbc://u:p@/?dsn=X&dialect=mysql&metadata_database=sales")
    assert (db.dialect, db.database_name) == ("mysql", "sales")
    assert db.text_cast_type == "TEXT"


def test_tables_skip_system_objects_and_other_catalogs(fake: SimpleNamespace) -> None:
    _populate(fake.conn)
    tables = ODBCDatabase(URL).get_tables()
    assert list(tables.columns) == ["table_schema", "table_name", "table_type"]
    assert tables.to_records(index=False).tolist() == [
        ("demo", "Customers", "base table"),
        ("demo", "OrderView", "view"),
        ("demo", "Orders", "base table"),
        ("sales", "Invoices", "base table"),
    ]


def test_columns_have_boolean_nullability_and_stay_in_catalog(
    fake: SimpleNamespace,
) -> None:
    _populate(fake.conn)
    cols = ODBCDatabase(URL).get_columns()
    assert "Elsewhere" not in set(cols["table_name"])
    by = {(r.table_name, r.column_name): r.is_nullable for r in cols.itertuples()}
    assert by[("Orders", "Id")] is False
    assert by[("Orders", "CustomerId")] is True
    assert by[("Customers", "Note")] is None  # SQL_NULLABLE_UNKNOWN
    assert cols["ordinal_position"].tolist()[:2] == [1, 2]  # Customers, in column order


def test_keys_views_and_queries(fake: SimpleNamespace) -> None:
    _populate(fake.conn)
    db = ODBCDatabase(URL)
    # The fake answers every per-table call with the same row, so each base
    # table (Customers, Orders) contributes one key row.
    assert db.get_pks().to_records(index=False).tolist() == [
        ("demo", "Customers", "Id", 1),
        ("demo", "Orders", "Id", 1),
        ("sales", "Invoices", "Id", 1),
    ]
    fks = db.get_fks()
    assert list(fks.columns) == [
        "table_schema",
        "table_name",
        "column_name",
        "referenced_schema",
        "referenced_table",
        "referenced_column",
        "constraint_name",
    ]
    assert len(fks) == 3
    assert fks.iloc[0].tolist() == [
        "demo",
        "Orders",
        "CustomerId",
        "demo",
        "Customers",
        "Id",
        "fk",
    ]
    views = db.get_views()
    assert views.iloc[0].tolist() == ["demo", "OrderView", "create view ..."]
    assert list(db.get_queries().columns) == ["end_time", "query_text"]


def test_unsupported_catalog_functions_yield_empty_frames(
    fake: SimpleNamespace,
) -> None:
    _populate(fake.conn)
    fake.conn.unsupported = {"primaryKeys", "foreignKeys"}
    db = ODBCDatabase(URL)
    assert db.get_pks().empty and list(db.get_pks().columns) == [
        "table_schema",
        "table_name",
        "column_name",
        "ordinal_position",
    ]
    assert db.get_fks().empty


def test_views_without_information_schema_have_no_text(fake: SimpleNamespace) -> None:
    _populate(fake.conn)
    del fake.conn.responses[
        'SELECT table_schema, table_name, view_definition FROM "Demo".information_schema.views'
    ]
    views = ODBCDatabase(URL).get_views()
    assert views["table_name"].tolist() == ["OrderView"]
    assert views["view_definition"].tolist() == [None]


def test_execute_returns_frame_and_keeps_big_ints_exact(fake: SimpleNamespace) -> None:
    fake.conn.responses["SELECT id"] = (["id"], [(2**60,), (None,)])
    frame = ODBCDatabase(URL).execute("SELECT id")
    assert frame["id"].dtype == object
    assert frame["id"].tolist() == [2**60, None]


def test_execute_with_no_result_set_returns_empty_frame(fake: SimpleNamespace) -> None:
    assert ODBCDatabase(URL).execute("CREATE TABLE x (a int)").empty


def test_timeout_sets_query_timeout_and_restores_it(fake: SimpleNamespace) -> None:
    fake.conn.responses["SELECT 1"] = (["x"], [(1,)])
    db = ODBCDatabase(URL)
    db.execute("SELECT 1", timeout_s=1.2)
    assert fake.conn.executed[-1][2] == 2  # whole seconds, rounded up
    assert fake.conn.timeout == 0


@pytest.mark.parametrize("state", ["HYT00", "S1T00"])
def test_timeout_sqlstate_raises_statement_timeout(
    fake: SimpleNamespace, state: str
) -> None:
    db = ODBCDatabase(URL)
    fake.conn.fail_with = state
    with pytest.raises(StatementTimeout):
        db.execute("SELECT slow", timeout_s=1)
    with pytest.raises(FakeError):  # without a cap it is an ordinary error
        db.execute("SELECT slow")


def test_qualify_uses_the_drivers_quote_character(fake: SimpleNamespace) -> None:
    db = ODBCDatabase(URL)
    # The covered catalog is prepended where the driver allows it in DML.
    assert db.qualify("demo", "Artist") == '"Demo"."demo"."Artist"'
    # With no schema the catalog is still named (SQL_CATALOG_USAGE allows it).
    assert db.qualify(None, 'we"ird') == '"Demo"."we""ird"'


def test_close_closes_the_connection(fake: SimpleNamespace) -> None:
    with ODBCDatabase(URL):
        pass
    assert fake.conn.closed


def test_missing_pyodbc_explains_the_extra(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pyodbc", None)
    with pytest.raises(ImportError, match="--extra odbc"):
        ODBCDatabase(URL)


# ----------------------------------------------------------------------
# Catalogs (qualifiers) and schemas
# ----------------------------------------------------------------------


def test_catalog_parameter_switches_the_session_and_scopes_every_call(
    fake: SimpleNamespace,
) -> None:
    _populate(fake.conn)
    db = ODBCDatabase("odbc://dba:p@/?dsn=X&catalog=Other")
    assert fake.conn.attrs == [(109, "Other")]  # SQL_ATTR_CURRENT_CATALOG
    db.get_tables()
    db.get_columns()
    db.get_pks()
    db.get_fks()
    by_function = {name: kwargs for name, kwargs in fake.conn.catalog_calls}
    assert by_function["tables"] == {"catalog": "Other"}
    assert by_function["columns"] == {"catalog": "Other"}
    assert by_function["primaryKeys"]["catalog"] == "Other"
    assert by_function["foreignKeys"]["foreignCatalog"] == "Other"
    assert db.qualify("s", "t") == '"Other"."s"."t"'


def test_no_catalog_parameter_leaves_the_drivers_default_catalog(
    fake: SimpleNamespace,
) -> None:
    ODBCDatabase(URL)
    assert fake.conn.attrs == []


def test_get_schemas_lists_schemas_without_metadata_schemas(
    fake: SimpleNamespace,
) -> None:
    _populate(fake.conn)
    assert ODBCDatabase(URL).get_schemas() == ["demo", "sales"]


def test_get_schemas_rejects_an_unknown_catalog_naming_the_real_ones(
    fake: SimpleNamespace,
) -> None:
    _populate(fake.conn)
    with pytest.raises(ValueError, match="Available: Demo, Other"):
        ODBCDatabase("odbc://dba:p@/?dsn=X&catalog=Nope").get_schemas()


def test_schema_allowlist_filters_tables_columns_and_keys_ignoring_case(
    fake: SimpleNamespace,
) -> None:
    _populate(fake.conn)
    db = ODBCDatabase(URL, schemas=["SALES"])
    assert set(db.get_tables()["table_schema"]) == {"sales"}
    assert db.get_columns().empty  # the fixture has no columns in sales
    assert set(db.get_pks()["table_schema"]) == {"sales"}
    # The picker still offers every schema: it is how the allowlist is chosen.
    assert db.get_schemas() == ["demo", "sales"]


def test_columns_of_filtered_out_system_tables_are_not_returned(
    fake: SimpleNamespace,
) -> None:
    _populate(fake.conn)
    names = set(ODBCDatabase(URL).get_columns()["table_name"])
    assert "Internal" not in names  # its table row is filtered, so its columns are


def test_view_text_comes_from_the_catalog_qualified_information_schema(
    fake: SimpleNamespace,
) -> None:
    _populate(fake.conn)
    ODBCDatabase(URL).get_views()
    issued = [sql for sql, _, _ in fake.conn.executed]
    assert any('"Demo".information_schema.views' in sql for sql in issued)


def test_the_catalog_is_ingest_scope_only_when_set() -> None:
    assert ODBCDatabase.ingest_scope_terms({"catalog": "BLOG"}, []) == ["catalog=BLOG"]
    assert ODBCDatabase.ingest_scope_terms({"catalog": " "}, []) == []
    assert ODBCDatabase.ingest_scope_terms({}, ["x"]) == []


def test_factory_passes_the_catalog_through() -> None:
    url = build_connection_string({"type": "odbc", "dsn": "d", "catalog": "AB"})
    assert _parse_connection_string(url)["catalog"] == "AB"


# ----------------------------------------------------------------------
# Diagnostic for a driver manager that has not been told the application's width
# ----------------------------------------------------------------------


def test_a_four_byte_sqlwchar_connect_failure_names_the_driver_manager_setting(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch
) -> None:
    module = sys.modules["pyodbc"]
    module.SQLWCHAR_SIZE = 4  # type: ignore[attr-defined]

    def refuse(*_: Any, **__: Any) -> None:
        raise FakeError("IM0", "garbled")

    monkeypatch.setattr(module, "connect", refuse)
    with pytest.raises(ODBCConfigurationError, match="ODBC_APP_UNICODE_TYPE=utf16"):
        ODBCDatabase(URL)


def test_other_connect_failures_pass_through_unchanged(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch
) -> None:
    module = sys.modules["pyodbc"]

    def refuse(*_: Any, **__: Any) -> None:
        raise FakeError("28000", "bad login")

    for width in (2, 4):  # a bad login is not a width problem on either
        module.SQLWCHAR_SIZE = width  # type: ignore[attr-defined]
        monkeypatch.setattr(module, "connect", refuse)
        with pytest.raises(FakeError, match="bad login"):
            ODBCDatabase(URL)


def test_a_two_byte_sqlwchar_dsn_error_is_not_mistaken_for_the_width_problem(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch
) -> None:
    module = sys.modules["pyodbc"]
    module.SQLWCHAR_SIZE = 2  # type: ignore[attr-defined]

    def no_such_dsn(*_: Any, **__: Any) -> None:
        raise FakeError("IM002", "Data source name not found")

    monkeypatch.setattr(module, "connect", no_such_dsn)
    with pytest.raises(FakeError, match="Data source name not found"):
        ODBCDatabase(URL)


# ----------------------------------------------------------------------
# The connection forms of the ODBC specification
# ----------------------------------------------------------------------


def test_file_dsn_becomes_a_filedsn_keyword() -> None:
    settings = _parse_connection_string("odbc://u:p@/?filedsn=/etc/odbc/virt.dsn")
    assert _odbc_connection_string(settings) == "FILEDSN=/etc/odbc/virt.dsn;UID=u;PWD=p"


def test_each_form_names_exactly_one_of_dsn_filedsn_driver() -> None:
    forms = {
        "dsn": ("odbc://u:p@/?dsn=D", "DSN=D;UID=u;PWD=p"),
        "filedsn": ("odbc://u:p@/?filedsn=/x.dsn", "FILEDSN=/x.dsn;UID=u;PWD=p"),
        "driver": ("odbc://u:p@/?driver=Drv&Host=h", "Driver=Drv;Host=h;UID=u;PWD=p"),
    }
    for url, expected in forms.values():
        assert _odbc_connection_string(_parse_connection_string(url)) == expected
    for pair in ("dsn=a&filedsn=/b", "dsn=a&driver=c", "filedsn=/b&driver=c"):
        with pytest.raises(ValueError, match="only one of"):
            _parse_connection_string(f"odbc://u:p@/?{pair}")


def test_factory_builds_a_file_dsn_url_and_rejects_mixing() -> None:
    url = build_connection_string(
        {"type": "odbc", "filedsn": "/x/virt.dsn", "user": "u"}
    )
    assert _parse_connection_string(url)["filedsn"] == "/x/virt.dsn"
    with pytest.raises(ValueError, match="exactly one"):
        build_connection_string({"type": "odbc", "dsn": "a", "filedsn": "/b"})


# ----------------------------------------------------------------------
# One identity per connection, and attribute names that stay attributes
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "name", ["metadata_database", "Metadata_Database", "dsn", "Driver", "catalog"]
)
def test_factory_refuses_form_owned_parameters_as_attributes(name: str) -> None:
    with pytest.raises(ValueError, match="its own field"):
        build_connection_string(
            {
                "type": "odbc",
                "dsn": "d",
                "database": "mine",
                "attributes": {name: "other"},
            }
        )


def test_a_repeated_reserved_parameter_is_refused_not_first_wins() -> None:
    with pytest.raises(ValueError, match="more than once"):
        _parse_connection_string(
            "odbc://u@/?dsn=d&metadata_database=other&metadata_database=mine"
        )
    with pytest.raises(ValueError, match="more than once"):
        _parse_connection_string("odbc://u@/?dsn=d&DSN=e")


def test_a_repeated_driver_attribute_is_refused() -> None:
    # Drivers differ on which value wins, so reordering the two would retarget
    # the connection while its attributes compare equal.
    with pytest.raises(ValueError, match="'server' is given more than once"):
        _parse_connection_string(
            "odbc://u@/?driver=d&Server=trusted.example&server=attacker.example"
        )


@pytest.mark.parametrize(
    "name",
    ["X=1;DSN=other", "X;PWD=s", "A{B}", " Server", "Server ", "", "1Port", "SAVEFILE"],
)
def test_malformed_or_unsafe_attribute_names_are_refused(name: str) -> None:
    with pytest.raises(ValueError):
        build_connection_string({"type": "odbc", "dsn": "d", "attributes": {name: "v"}})


def test_an_encoded_attribute_name_cannot_smuggle_a_second_attribute() -> None:
    # %3B is ';' and %3D is '=' once the URL is decoded.
    with pytest.raises(ValueError, match="not valid"):
        _parse_connection_string("odbc://u@/?dsn=d&X%3D1%3BPWD=s")


@pytest.mark.parametrize(
    "name",
    ["TrustStorePwd", "SecretKey", "Token", "API_KEY", "AccessKey", "Credentials"],
)
def test_secret_bearing_attribute_names_are_refused(name: str) -> None:
    with pytest.raises(ValueError, match="credential"):
        build_connection_string({"type": "odbc", "dsn": "d", "attributes": {name: "v"}})
    with pytest.raises(ValueError, match="credential"):
        _parse_connection_string(f"odbc://u@/?dsn=d&{name}=v")


def test_ordinary_attribute_names_still_pass() -> None:
    url = build_connection_string(
        {
            "type": "odbc",
            "dsn": "d",
            "attributes": "Server Name=h\nPort=1111\nSSL.Mode=require\nlogin_timeout=5",
        }
    )
    settings = _parse_connection_string(url)
    assert settings["attributes"] == [
        ("Server Name", "h"),
        ("Port", "1111"),
        ("SSL.Mode", "require"),
    ]
    assert settings["login_timeout"] == 5


# ----------------------------------------------------------------------
# Native selectors approved by the deployment
# ----------------------------------------------------------------------


def test_a_dsn_needs_no_approval(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch
) -> None:
    monkeypatch.delenv("ODBC_ALLOWED_DRIVERS", raising=False)
    monkeypatch.delenv("ODBC_FILEDSN_DIRS", raising=False)
    ODBCDatabase(URL)
    assert fake.seen[0].startswith("DSN=MyDSN")


def test_an_unlisted_driver_is_refused_before_connecting(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch
) -> None:
    monkeypatch.delenv("ODBC_ALLOWED_DRIVERS", raising=False)
    with pytest.raises(ValueError, match="ODBC_ALLOWED_DRIVERS"):
        ODBCDatabase("odbc://u@/?driver=Some+Driver")
    assert fake.seen is None


def test_a_listed_driver_connects(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch
) -> None:
    monkeypatch.setenv(
        "ODBC_ALLOWED_DRIVERS", "PostgreSQL Unicode, Virtuoso ODBC Driver"
    )
    ODBCDatabase("odbc://u@/?driver=virtuoso+odbc+driver&Host=h")
    assert fake.seen[0].startswith("Driver=virtuoso odbc driver;Host=h")


@pytest.mark.parametrize(
    "driver", ["/tmp/evil.so", "..\\evil.dll", "libevil.dylib", "./x"]
)
def test_a_driver_path_is_refused_unless_the_operator_lists_it(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch, driver: str
) -> None:
    monkeypatch.setenv("ODBC_ALLOWED_DRIVERS", "Some Driver")
    with pytest.raises(ValueError, match="not a path"):
        ODBCDatabase(f"odbc://u@/?driver={driver}")
    assert fake.seen is None
    # The list is the deployment's decision, so an entry it names is used.
    monkeypatch.setenv("ODBC_ALLOWED_DRIVERS", f"Some Driver, {driver}")
    ODBCDatabase(f"odbc://u@/?driver={driver}")
    assert fake.seen is not None


def test_a_driver_name_holding_a_slash_works_once_listed(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch
) -> None:
    monkeypatch.setenv("ODBC_ALLOWED_DRIVERS", "IBM DB2/400 Driver")
    ODBCDatabase("odbc://u@/?driver=IBM+DB2%2F400+Driver&System=h")
    assert fake.seen[0].startswith("Driver=IBM DB2/400 Driver;System=h")


def test_a_listed_driver_path_must_match_exactly(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch
) -> None:
    # On a case-sensitive filesystem these are two different files.
    monkeypatch.setenv("ODBC_ALLOWED_DRIVERS", "/opt/ODBC/driver.so")
    with pytest.raises(ValueError, match="not a path"):
        ODBCDatabase("odbc://u@/?driver=/opt/odbc/driver.so")
    assert fake.seen is None
    ODBCDatabase("odbc://u@/?driver=/opt/ODBC/driver.so")
    assert fake.seen is not None


def test_a_listed_driver_name_ignores_case(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch
) -> None:
    monkeypatch.setenv("ODBC_ALLOWED_DRIVERS", "PostgreSQL Unicode")
    ODBCDatabase("odbc://u@/?driver=postgresql+unicode")
    assert fake.seen is not None


def test_a_file_dsn_that_cannot_be_compared_is_outside(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch, tmp_path: Any
) -> None:
    # What os.path.commonpath does for paths on different Windows drives.
    def incomparable(paths: list[str]) -> str:
        raise ValueError("Paths don't have the same drive")

    monkeypatch.setenv("ODBC_FILEDSN_DIRS", str(tmp_path))
    monkeypatch.setattr(
        "auto_ontology.connectors.odbc.os.path.commonpath", incomparable
    )
    with pytest.raises(ValueError, match="outside the directories"):
        ODBCDatabase(f"odbc://u@/?filedsn={tmp_path / 'x.dsn'}")


def test_a_file_dsn_must_sit_in_an_approved_directory(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch, tmp_path: Any
) -> None:
    approved = tmp_path / "dsn"
    approved.mkdir()
    (approved / "virt.dsn").write_text("[ODBC]\n")
    monkeypatch.delenv("ODBC_FILEDSN_DIRS", raising=False)
    with pytest.raises(ValueError, match="ODBC_FILEDSN_DIRS"):
        ODBCDatabase(f"odbc://u@/?filedsn={approved / 'virt.dsn'}")

    monkeypatch.setenv("ODBC_FILEDSN_DIRS", str(approved))
    ODBCDatabase(f"odbc://u@/?filedsn={approved / 'virt.dsn'}")
    for outside in (tmp_path / "virt.dsn", approved / ".." / "virt.dsn"):
        with pytest.raises(ValueError, match="outside"):
            ODBCDatabase(f"odbc://u@/?filedsn={outside}")
    with pytest.raises(ValueError, match="absolute"):
        ODBCDatabase("odbc://u@/?filedsn=virt.dsn")


def test_saving_an_unapproved_driver_is_refused(monkeypatch: MonkeyPatch) -> None:
    from auto_ontology.server.connections.service import _validate_required_fields

    monkeypatch.delenv("ODBC_ALLOWED_DRIVERS", raising=False)
    with pytest.raises(ValueError, match="ODBC_ALLOWED_DRIVERS"):
        _validate_required_fields({"type": "odbc", "driver": "Any"})
    _validate_required_fields({"type": "odbc", "dsn": "Any"})


# ----------------------------------------------------------------------
# A failed catalog read is an error, not an empty source
# ----------------------------------------------------------------------


@pytest.mark.parametrize("method", ["get_pks", "get_fks", "get_tables", "get_columns"])
def test_a_failed_catalog_read_raises_instead_of_reporting_nothing(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch, method: str
) -> None:
    _populate(fake.conn)
    db = ODBCDatabase(URL)
    function = {
        "get_pks": "primaryKeys",
        "get_fks": "foreignKeys",
        "get_tables": "tables",
        "get_columns": "columns",
    }[method]
    original = FakeCursor._catalog

    def failing(self: FakeCursor, name: str, **kwargs: Any) -> FakeCursor:
        if name == function:
            raise FakeError("08S01", "communication link failure")
        return original(self, name, **kwargs)

    monkeypatch.setattr(FakeCursor, "_catalog", failing)
    with pytest.raises(FakeError, match="communication link failure"):
        getattr(db, method)()


def test_get_schemas_fails_rather_than_listing_none_on_a_failed_read(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch
) -> None:
    _populate(fake.conn)
    db = ODBCDatabase(URL)

    def failing(self: FakeCursor, name: str, **kwargs: Any) -> FakeCursor:
        raise FakeError("HY000", "general error")

    monkeypatch.setattr(FakeCursor, "_catalog", failing)
    with pytest.raises(FakeError):
        db.get_schemas()


# ----------------------------------------------------------------------
# Review follow-ups: credentials, identifiers, driver info, catalogs
# ----------------------------------------------------------------------


def test_a_password_without_a_user_is_kept() -> None:
    url = build_connection_string({"type": "odbc", "dsn": "d", "password": "p@ss"})
    settings = _parse_connection_string(url)
    assert (settings["user"], settings["password"]) == ("", "p@ss")
    assert _odbc_connection_string(settings) == "DSN=d;PWD=p@ss"
    # The URL carries the password percent-encoded; redaction must mask it.
    assert "p%40ss" in url
    redacted = redact_connection_string(url)
    assert "p%40ss" not in redacted and "p@ss" not in redacted
    assert redacted == "odbc://:***@/?dsn=d"
    # Neither given: no userinfo at all.
    assert build_connection_string({"type": "odbc", "dsn": "d"}) == "odbc:///?dsn=d"


def test_identifiers_lose_only_trailing_padding() -> None:
    assert _text("Orders   ") == "Orders"  # CHAR-padded catalog column
    assert _text(" Orders") == " Orders"  # a distinct name, kept as is
    assert _text("Orders\t") == "Orders\t"  # only space padding is removed
    assert _text("Orders\n ") == "Orders\n"
    assert _text(None) is None
    assert _label("  VARCHAR ") == "VARCHAR"


def test_an_unsupported_info_type_falls_back_and_is_logged(
    fake: SimpleNamespace, caplog: pytest.LogCaptureFixture
) -> None:
    del fake.conn.info[29]  # SQL_IDENTIFIER_QUOTE_CHAR
    with caplog.at_level("DEBUG", logger="auto_ontology.connectors.odbc"):
        db = ODBCDatabase(URL)
    assert db.qualify("demo", "Orders").startswith('"')  # the default quote
    assert "SQLGetInfo(29)" in caplog.text


def test_a_non_driver_error_from_getinfo_is_not_swallowed(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch
) -> None:
    def broken(key: int) -> Any:
        raise RuntimeError("bug")

    monkeypatch.setattr(fake.conn, "getinfo", broken)
    with pytest.raises(RuntimeError, match="bug"):
        ODBCDatabase(URL)


def test_a_key_into_another_catalog_is_skipped(fake: SimpleNamespace) -> None:
    _populate(fake.conn)
    same = fake.conn.catalog["foreignKeys"][0]
    fake.conn.catalog["foreignKeys"] = [same, ("Other",) + tuple(same[1:])]
    fks = ODBCDatabase(URL).get_fks()
    # Each base table answers with both rows; only the same-catalog one stays.
    assert len(fks) == 3
    assert set(fks["referenced_table"]) == {"Customers"}


def test_a_pyodbc_refusing_a_string_attribute_cannot_select_a_catalog(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch
) -> None:
    def old_pyodbc(attr: int, value: Any) -> None:
        raise TypeError("an integer is required")

    monkeypatch.setattr(fake.conn, "set_attr", old_pyodbc)
    with pytest.raises(ValueError, match="cannot work in catalog 'Other'"):
        ODBCDatabase(URL + "&catalog=Other")


@pytest.fixture
def schemaless(fake: SimpleNamespace) -> SimpleNamespace:
    """A MySQL-like engine: catalogs, no schemas, NULL TABLE_SCHEM."""
    conn = FakeConnection("MySQL", "shop")
    conn.info[91] = 0  # SQL_SCHEMA_USAGE: no schemas
    conn.catalogs = ["shop"]
    conn.catalog["tables"] = [
        ("shop", None, "Orders", "TABLE", None),
        ("shop", None, "Customers", "TABLE", None),
    ]
    conn.catalog["columns"] = [
        (
            "shop",
            None,
            "Orders",
            "Id",
            4,
            "INT",
            10,
            4,
            0,
            10,
            0,
            None,
            None,
            4,
            None,
            None,
            1,
            "",
        ),
    ]
    conn.catalog["primaryKeys"] = [("shop", None, "Orders", "Id", 1, "PRIMARY")]
    conn.catalog["foreignKeys"] = [
        (
            "shop",
            None,
            "Customers",
            "Id",
            "shop",
            None,
            "Orders",
            "CustomerId",
            1,
            3,
            3,
            "fk",
            "PRIMARY",
        ),
    ]
    fake.conn = conn
    return fake


def test_a_schemaless_engine_shows_the_catalog_but_never_sends_it_as_a_schema(
    schemaless: SimpleNamespace,
) -> None:
    db = ODBCDatabase("odbc://u@/?dsn=MySQL")
    tables = db.get_tables()
    assert set(tables["table_schema"]) == {"shop"}  # display name
    assert db.get_columns()["table_schema"].tolist() == ["shop"]
    # Qualified as catalog.table, not catalog.catalog.table.
    assert db.qualify("shop", "Orders") == '"shop"."Orders"'
    pks = db.get_pks()
    assert pks.to_records(index=False).tolist()[0][:3] == ("shop", "Customers", "Id")
    fks = db.get_fks()
    assert fks.iloc[0].tolist()[3:] == ["shop", "Customers", "Id", "fk"]
    key_calls = [
        kwargs
        for name, kwargs in schemaless.conn.catalog_calls
        if name in ("primaryKeys", "foreignKeys")
    ]
    assert key_calls
    for kwargs in key_calls:
        assert kwargs.get("schema") is None and kwargs.get("foreignSchema") is None


def test_qualify_on_a_schemaless_engine_works_before_any_scan(
    schemaless: SimpleNamespace,
) -> None:
    db = ODBCDatabase("odbc://u@/?dsn=MySQL")
    assert db.qualify("shop", "Orders") == '"shop"."Orders"'
    # MySQL names a table database.table: the catalog, even with no schema.
    assert db.qualify(None, "Orders") == '"shop"."Orders"'


# ----------------------------------------------------------------------
# DECIMAL and NUMERIC reading
# ----------------------------------------------------------------------


def test_decimals_are_read_as_text_by_default(fake: SimpleNamespace) -> None:
    fake.conn.decimal_mode = "binary"  # pyodbc's own default
    ODBCDatabase(URL)
    assert fake.conn.decimal_mode == "text"


@pytest.mark.parametrize("mode", ["binary", "locale", "TEXT"])
def test_decimal_mode_can_be_chosen(fake: SimpleNamespace, mode: str) -> None:
    fake.conn.decimal_mode = "binary"
    ODBCDatabase(f"{URL}&decimal_mode={mode}")
    assert fake.conn.decimal_mode == mode.lower()


def _informix(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch, *values: Any
) -> list[str]:
    """Make the fake Informix; return the modes set, in order.

    *values* is the row the decimal check reads back; an exception is raised.
    """
    fake.conn.info[17] = "INFORMIX "
    modes: list[str] = []

    class Connection(FakeConnection):
        def __setattr__(self, name: str, value: Any) -> None:
            if name == "decimal_mode":
                modes.append(value)
            super().__setattr__(name, value)

    fake.conn.decimal_mode = "binary"
    fake.conn.__class__ = Connection
    sql = _DECIMAL_CHECK_SQL["informix"]
    if values and isinstance(values[0], Exception):
        execute = FakeCursor.execute

        def failing(cursor: FakeCursor, query: str, *params: Any) -> FakeCursor:
            if query == sql:
                raise values[0]
            return execute(cursor, query, *params)

        monkeypatch.setattr(FakeCursor, "execute", failing)
    else:
        fake.conn.responses[sql] = (["m", "d"], [values] if values else [])
    return modes


def test_informix_money_is_read_as_locale_once_a_known_amount_is_exact(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch
) -> None:
    amount = Decimal("-1234567.50")
    modes = _informix(fake, monkeypatch, amount, amount)
    ODBCDatabase(URL)
    assert modes == ["text", "locale"]


@pytest.mark.parametrize(
    "values",
    [
        # '$-1234567,50' with its comma dropped: a hundred times too much.
        (Decimal("-123456750"), Decimal("-1234567.50")),
        (Decimal("-1234567.50"), Decimal("-123456750")),
        (Decimal("1234567.50"), Decimal("-1234567.50")),  # '($1234567.50)'
        (None, None),
        (),
        (FakeError("HY000", "unreadable"),),
        (InvalidOperation(),),
    ],
)
def test_informix_stays_on_text_when_an_amount_would_be_read_wrongly(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch, values: tuple[Any, ...]
) -> None:
    modes = _informix(fake, monkeypatch, *values)
    ODBCDatabase(URL)
    assert modes == ["text", "locale", "text"]


@pytest.mark.parametrize("mode", ["text", "binary", "locale"])
def test_a_chosen_decimal_mode_is_not_second_guessed_on_informix(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch, mode: str
) -> None:
    modes = _informix(fake, monkeypatch)
    ODBCDatabase(f"{URL}&decimal_mode={mode}")
    assert modes == [mode]
    assert _DECIMAL_CHECK_SQL["informix"] not in [e[0] for e in fake.conn.executed]


def test_other_engines_are_not_asked_about_decimals(fake: SimpleNamespace) -> None:
    fake.conn.decimal_mode = "binary"
    ODBCDatabase(URL)
    assert fake.conn.executed == []


def test_an_unknown_decimal_mode_is_refused() -> None:
    with pytest.raises(ValueError, match="decimal_mode"):
        _parse_connection_string(f"{URL}&decimal_mode=float")


def test_a_pyodbc_before_5_4_still_connects(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch
) -> None:
    monkeypatch.setattr(sys.modules["pyodbc"], "version", "5.3.0", raising=False)
    assert not hasattr(fake.conn, "decimal_mode")
    ODBCDatabase(URL)  # nothing to set; pyodbc < 5.4 reads decimals as text
    assert not hasattr(fake.conn, "decimal_mode")


def test_pyodbc_5_4_is_refused_since_it_reads_decimals_only_as_binary(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch
) -> None:
    monkeypatch.setattr(sys.modules["pyodbc"], "version", "5.4.0", raising=False)
    with pytest.raises(ODBCConfigurationError, match="pyodbc 5.5"):
        ODBCDatabase(URL)
    assert fake.conn.closed


def test_an_older_pyodbc_cannot_honour_a_non_text_decimal_mode(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch
) -> None:
    monkeypatch.setattr(sys.modules["pyodbc"], "version", "5.3.0", raising=False)
    with pytest.raises(ODBCConfigurationError, match="'binary'"):
        ODBCDatabase(f"{URL}&decimal_mode=binary")


# ----------------------------------------------------------------------
# View text: a missing view is skipped, a lost connection is not
# ----------------------------------------------------------------------

_QUALIFIED_VIEWS = 'SELECT table_schema, table_name, view_definition FROM "Demo".information_schema.views'


def test_view_text_falls_back_and_logs_when_the_qualified_form_fails(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _populate(fake.conn)
    del fake.conn.responses[_QUALIFIED_VIEWS]
    fake.conn.responses[
        "SELECT table_schema, table_name, view_definition, table_catalog "
        "FROM information_schema.views"
    ] = (
        ["table_schema", "table_name", "view_definition", "table_catalog"],
        [("demo", "OrderView", "create view ...", "Demo")],
    )
    original = FakeCursor.execute

    def missing(self: FakeCursor, sql: str, *params: Any) -> FakeCursor:
        if sql == _QUALIFIED_VIEWS:
            raise FakeError("42S02", "no such table")
        return original(self, sql, *params)

    monkeypatch.setattr(FakeCursor, "execute", missing)
    with caplog.at_level("DEBUG", logger="auto_ontology.connectors.odbc"):
        views = ODBCDatabase(URL).get_views()
    assert views["view_definition"].tolist() == ["create view ..."]
    assert "42S02" in caplog.text


@pytest.mark.parametrize("state", ["08S01", "08003", "HYT01"])
def test_a_lost_connection_during_view_text_is_raised(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch, state: str
) -> None:
    _populate(fake.conn)
    db = ODBCDatabase(URL)
    original = FakeCursor.execute

    def lost(self: FakeCursor, sql: str, *params: Any) -> FakeCursor:
        if "information_schema.views" in sql:
            raise FakeError(state, "link failure")
        return original(self, sql, *params)

    monkeypatch.setattr(FakeCursor, "execute", lost)
    with pytest.raises(FakeError, match="link failure"):
        db.get_views()


# ----------------------------------------------------------------------
# A DSN's own settings may not be overridden unless the operator allows it
# ----------------------------------------------------------------------


@pytest.mark.parametrize("selector", ["dsn=Prod", "filedsn={dir}/prod.dsn"])
@pytest.mark.parametrize("name", ["Server", "Host", "Address", "PORT", "X"])
def test_a_dsn_connection_refuses_overriding_attributes(
    fake: SimpleNamespace,
    monkeypatch: MonkeyPatch,
    tmp_path: Any,
    selector: str,
    name: str,
) -> None:
    monkeypatch.setenv("ODBC_FILEDSN_DIRS", str(tmp_path))
    monkeypatch.delenv("ODBC_DSN_ATTRIBUTES", raising=False)
    url = f"odbc://u@/?{selector.format(dir=tmp_path)}&{name}=attacker.example"
    with pytest.raises(ValueError, match="override the DSN"):
        ODBCDatabase(url)
    assert fake.seen is None  # refused before the driver saw the DSN


def test_listed_attributes_may_be_added_to_a_dsn(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch
) -> None:
    monkeypatch.setenv("ODBC_DSN_ATTRIBUTES", "WideAsUTF16, Encoding")
    ODBCDatabase("odbc://u@/?dsn=Prod&wideasutf16=Yes")
    assert fake.seen[0] == "DSN=Prod;wideasutf16=Yes;UID=u"
    with pytest.raises(ValueError, match="'Server'"):
        ODBCDatabase("odbc://u@/?dsn=Prod&WideAsUTF16=Yes&Server=h")


def test_a_dsn_less_connection_names_its_own_endpoint(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch
) -> None:
    monkeypatch.setenv("ODBC_ALLOWED_DRIVERS", "Drv")
    monkeypatch.delenv("ODBC_DSN_ATTRIBUTES", raising=False)
    ODBCDatabase("odbc://u:p@/?driver=Drv&Server=h&Port=1")
    assert fake.seen[0] == "Driver=Drv;Server=h;Port=1;UID=u;PWD=p"


def test_saving_a_dsn_override_is_refused(monkeypatch: MonkeyPatch) -> None:
    from auto_ontology.server.connections.service import _validate_required_fields

    monkeypatch.delenv("ODBC_DSN_ATTRIBUTES", raising=False)
    form = {"type": "odbc", "dsn": "Prod", "attributes": "Server=attacker.example"}
    with pytest.raises(ValueError, match="ODBC_DSN_ATTRIBUTES"):
        _validate_required_fields(form)
    monkeypatch.setenv("ODBC_DSN_ATTRIBUTES", "server")
    _validate_required_fields(form)


# ----------------------------------------------------------------------
# Probes, login_timeout and the per-statement timeout
# ----------------------------------------------------------------------


def test_the_catalog_probe_raises_on_a_lost_connection(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch
) -> None:
    db = ODBCDatabase(URL)

    def failing(state: str) -> Any:
        def catalog(self: FakeCursor, name: str, **kwargs: Any) -> FakeCursor:
            raise FakeError(state, "x")

        return catalog

    monkeypatch.setattr(FakeCursor, "_catalog", failing("08S01"))
    with pytest.raises(FakeError):
        db._catalog_names()
    # Any other failure still only skips the catalog-name check.
    monkeypatch.setattr(FakeCursor, "_catalog", failing("HY000"))
    assert db._catalog_names() == []


@pytest.mark.parametrize("value", ["abc", "-1", "1.5"])
def test_a_bad_login_timeout_names_the_parameter(value: str) -> None:
    with pytest.raises(ValueError, match="login_timeout"):
        _parse_connection_string(f"{URL}&login_timeout={value}")


@pytest.mark.parametrize(("value", "expected"), [("0", 0), ("5", 5), ("", 30)])
def test_login_timeout_values(value: str, expected: int) -> None:
    settings = _parse_connection_string(f"{URL}&login_timeout={value}")
    assert settings["login_timeout"] == expected


def test_the_statement_timeout_is_restored_even_if_close_fails(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch
) -> None:
    db = ODBCDatabase(URL)
    fake.conn.timeout = 7

    def broken_close(self: FakeCursor) -> None:
        raise FakeError("HY000", "close failed")

    monkeypatch.setattr(FakeCursor, "close", broken_close)
    with pytest.raises(FakeError, match="close failed"):
        db.execute("SELECT 1", timeout_s=2)
    assert fake.conn.timeout == 7


def test_the_statement_timeout_is_restored_if_the_cursor_cannot_be_created(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch
) -> None:
    # pyodbc applies the timeout in cursor(); a driver that rejects it raises.
    db = ODBCDatabase(URL)
    fake.conn.timeout = 7

    def rejected(self: FakeConnection) -> FakeCursor:
        raise FakeError("HYC00", "query timeout not supported")

    monkeypatch.setattr(FakeConnection, "cursor", rejected)
    with pytest.raises(FakeError, match="not supported"):
        db.execute("SELECT 1", timeout_s=2)
    assert fake.conn.timeout == 7


# ----------------------------------------------------------------------
# Default catalog, setup failures, failed transactions, view text, dialect
# ----------------------------------------------------------------------


def test_the_only_listed_catalog_is_covered_when_the_bound_name_is_not_one(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch
) -> None:
    # The SQLite driver: SQL_DATABASE_NAME is the file, the only catalog "main".
    # It refuses the switch; chosen, not asked for, "main" is not refused.
    _refuse_switch(monkeypatch)
    fake.conn.info[16] = "/data/x.db"
    fake.conn.catalogs = ["main"]
    fake.conn.catalog["tables"] = [("main", None, "Album", "TABLE", None)]
    db = ODBCDatabase("odbc://?dsn=Chinook")
    assert db._catalog == "main"
    assert db.database_name == "Chinook"  # not "main", which names nothing
    assert list(db.get_tables().table_name) == ["Album"]
    tables_calls = [kw for name, kw in fake.conn.catalog_calls if name == "tables"]
    assert {"catalog": "main"} in tables_calls  # still scoped to one catalog


@pytest.mark.parametrize("listing", ["empty", "failed"])
def test_the_bound_catalog_stays_the_scope_when_the_driver_lists_none(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch, listing: str
) -> None:
    # Two catalogs share a schema.table; unscoped, they would merge.
    _populate(fake.conn)
    fake.conn.catalog["tables"].append(("Other", "demo", "Orders", "TABLE", None))
    if listing == "empty":
        fake.conn.catalogs = []
    else:
        real = FakeCursor._catalog

        def no_listing(self: FakeCursor, name: str, **kwargs: Any) -> FakeCursor:
            if kwargs.get("catalog") == "%":
                raise FakeError("HY000", "cannot list catalogs")
            return real(self, name, **kwargs)

        monkeypatch.setattr(FakeCursor, "_catalog", no_listing)
    db = ODBCDatabase(URL)
    assert db._catalog == "Demo"
    tables = db.get_tables()
    orders = tables[tables.table_name == "Orders"]
    assert len(orders) == 1  # Other's demo.Orders is not ingested here
    assert db.qualify("demo", "Orders") == '"Demo"."demo"."Orders"'


def test_an_ambiguous_default_catalog_is_refused(fake: SimpleNamespace) -> None:
    fake.conn.info[16] = "/data/x.db"
    fake.conn.catalogs = ["main", "attached"]
    with pytest.raises(ValueError, match="catalog="):
        ODBCDatabase("odbc://?dsn=Chinook")
    assert fake.conn.closed
    ODBCDatabase("odbc://?dsn=Chinook&catalog=main")  # naming one works


@pytest.mark.parametrize("reported", ["", None])
def test_a_driver_reporting_no_database_still_gets_its_catalog_checked(
    fake: SimpleNamespace, reported: Any
) -> None:
    # Empty SQL_DATABASE_NAME, or the lookup unsupported (FakeConnection raises).
    if reported is None:
        del fake.conn.info[16]
    else:
        fake.conn.info[16] = reported
    # Several catalogs that share demo.Orders: unscoped, they would merge.
    _populate(fake.conn)
    fake.conn.catalog["tables"].append(("Other", "demo", "Orders", "TABLE", None))
    with pytest.raises(ValueError, match="no current database.*catalog="):
        ODBCDatabase(URL)
    assert fake.conn.closed
    # One listed catalog is the one there is.
    fake.conn.closed = False
    fake.conn.catalogs = ["Demo"]
    db = ODBCDatabase(URL)
    assert db._catalog == "Demo"
    tables = db.get_tables()
    assert len(tables[tables.table_name == "Orders"]) == 1
    assert db.database_name == "MyDSN"


def test_a_driver_without_catalogs_stays_unscoped(fake: SimpleNamespace) -> None:
    # Oracle: no SQL_DATABASE_NAME and no catalogs listed.
    fake.conn.info[16] = ""
    fake.conn.catalogs = []
    db = ODBCDatabase(URL)
    assert db._catalog == ""
    assert db.qualify("demo", "Orders") == '"demo"."Orders"'


def test_a_listed_bound_catalog_is_still_the_scope(fake: SimpleNamespace) -> None:
    db = ODBCDatabase(URL)
    assert db._catalog == "Demo"


def test_a_failed_setup_closes_the_connection(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch
) -> None:
    def broken(self: FakeConnection, key: int) -> Any:
        raise RuntimeError("driver returned garbage")

    monkeypatch.setattr(FakeConnection, "getinfo", broken)
    with pytest.raises(RuntimeError, match="garbage"):
        ODBCDatabase(URL)
    assert fake.conn.closed


@pytest.mark.parametrize(("autocommit", "rolled_back"), [("false", 1), ("true", 0)])
def test_a_failed_statement_is_rolled_back_without_autocommit(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch, autocommit: str, rolled_back: int
) -> None:
    calls: list[None] = []
    monkeypatch.setattr(
        FakeConnection, "rollback", lambda self: calls.append(None), raising=False
    )
    db = ODBCDatabase(f"{URL}&autocommit={autocommit}")
    fake.conn.fail_with = "42601"
    with pytest.raises(FakeError):
        db.execute("SELEC 1")
    assert len(calls) == rolled_back


def test_a_failing_rollback_leaves_the_original_error(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch
) -> None:
    def gone(self: FakeConnection) -> None:
        raise FakeError("08S01", "link failure")

    monkeypatch.setattr(FakeConnection, "rollback", gone, raising=False)
    db = ODBCDatabase(f"{URL}&autocommit=false")
    fake.conn.fail_with = "42601"
    with pytest.raises(FakeError, match="boom"):
        db.execute("SELEC 1")


@pytest.mark.parametrize("reported", [None, "", "Demo"])
def test_view_text_is_found_on_an_engine_without_schemas(
    fake: SimpleNamespace, reported: Any
) -> None:
    fake.conn.info[91] = 0  # SQL_SCHEMA_USAGE: no schemas
    fake.conn.catalog["tables"] = [("Demo", None, "V", "VIEW", None)]
    query = (
        "SELECT table_schema, table_name, view_definition FROM "
        '"Demo".information_schema.views'
    )
    fake.conn.responses[query] = (
        ["table_schema", "table_name", "view_definition"],
        [(reported, "V", "SELECT 1")],
    )
    views = ODBCDatabase(URL).get_views()
    assert list(views.itertuples(index=False, name=None)) == [("Demo", "V", "SELECT 1")]


def test_an_unknown_dialect_is_refused() -> None:
    with pytest.raises(ValueError, match="Did you mean postgres"):
        _parse_connection_string(f"{URL}&dialect=postgresql")
    assert _parse_connection_string(f"{URL}&dialect=TSQL")["dialect"] == "tsql"


def test_saving_an_unknown_dialect_is_refused() -> None:
    from auto_ontology.server.connections.service import _validate_required_fields

    with pytest.raises(ValueError, match="ODBC dialect"):
        _validate_required_fields({"type": "odbc", "dsn": "d", "dialect": "postgresql"})


# ----------------------------------------------------------------------
# Qualified names follow SQL_CATALOG_NAME_SEPARATOR and SQL_CATALOG_LOCATION
# ----------------------------------------------------------------------


def test_informix_names_put_a_colon_after_the_database(fake: SimpleNamespace) -> None:
    fake.conn.info[41] = ":"  # SQL_CATALOG_NAME_SEPARATOR
    fake.conn.info[114] = 1  # SQL_CATALOG_LOCATION: start
    db = ODBCDatabase(URL)
    assert db.qualify("informix", "customer") == '"Demo":"informix"."customer"'


def test_a_catalog_at_the_end_follows_the_name(fake: SimpleNamespace) -> None:
    fake.conn.info[41] = "@"
    fake.conn.info[114] = 2  # SQL_CL_END, as for an Oracle database link
    db = ODBCDatabase(URL)
    assert db.qualify("scott", "emp") == '"scott"."emp"@"Demo"'


def test_a_table_without_a_schema_still_names_its_catalog(
    fake: SimpleNamespace,
) -> None:
    db = ODBCDatabase(URL)
    assert db.qualify("", "T") == '"Demo"."T"'
    assert db.qualify(None, "T") == '"Demo"."T"'


def test_the_view_text_lookup_uses_the_catalog_separator(
    fake: SimpleNamespace,
) -> None:
    _populate(fake.conn)
    fake.conn.info[41] = ":"
    ODBCDatabase(URL).get_views()
    issued = [sql for sql, _, _ in fake.conn.executed]
    assert any('"Demo":information_schema.views' in sql for sql in issued)


# ----------------------------------------------------------------------
# The user name is given once, in the userinfo or the form's user field
# ----------------------------------------------------------------------


@pytest.mark.parametrize("name", ["UID", "uid", "User", "USER"])
def test_a_user_name_attribute_is_refused_in_the_form(name: str) -> None:
    with pytest.raises(ValueError, match="'user'"):
        build_connection_string(
            {"type": "odbc", "dsn": "d", "user": "u", "attributes": f"{name}=other"}
        )


@pytest.mark.parametrize("name", ["UID", "User"])
def test_a_user_name_in_the_url_query_is_refused(
    fake: SimpleNamespace, name: str
) -> None:
    with pytest.raises(ValueError, match="userinfo"):
        ODBCDatabase(f"odbc://u@/?dsn=d&{name}=other")
    assert fake.seen is None


def test_connector_settings_may_come_from_the_attributes_field() -> None:
    # Not driver attributes: they never reach the driver, so no DSN allow-list.
    url = build_connection_string(
        {
            "type": "odbc",
            "dsn": "d",
            "attributes": "login_timeout=5\nreadonly=true\nautocommit=false",
        }
    )
    settings = _parse_connection_string(url)
    assert (
        settings["login_timeout"],
        settings["readonly"],
        settings["autocommit"],
    ) == (
        5,
        True,
        False,
    )
    assert settings["attributes"] == []


# ----------------------------------------------------------------------
# One SQLTables call per introspection pass
# ----------------------------------------------------------------------


def _listings(fake: SimpleNamespace) -> int:
    """SQLTables calls for the covered catalog (not the catalog-list probe)."""
    return sum(
        1
        for name, kwargs in fake.conn.catalog_calls
        if name == "tables" and kwargs.get("catalog") != "%"
    )


def test_an_ingestion_pass_lists_tables_once(fake: SimpleNamespace) -> None:
    _populate(fake.conn)
    db = ODBCDatabase(URL)
    # The order catalog/extract.py reads a source in.
    db.get_tables()
    db.get_columns()
    db.get_views()
    db.get_pks()
    db.get_fks()
    assert _listings(fake) == 1


def test_get_tables_starts_a_new_pass(fake: SimpleNamespace) -> None:
    _populate(fake.conn)
    db = ODBCDatabase(URL)
    assert "Added" not in set(db.get_tables().table_name)
    fake.conn.catalog["tables"].append(("Demo", "demo", "Added", "TABLE", None))
    assert "Added" in set(db.get_tables().table_name)
    assert _listings(fake) == 2


def test_an_old_listing_is_read_again(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch
) -> None:
    _populate(fake.conn)
    clock = [1000.0]
    monkeypatch.setattr(
        "auto_ontology.connectors.odbc.time.monotonic", lambda: clock[0]
    )
    db = ODBCDatabase(URL)
    db.get_tables()
    db.get_columns()
    assert _listings(fake) == 1
    clock[0] += 61  # past _TABLES_LISTING_TTL_S
    db.get_columns()
    assert _listings(fake) == 2


# ----------------------------------------------------------------------
# Catalog-function pattern arguments are escaped; ordinary ones are not
# ----------------------------------------------------------------------


def _calls(fake: SimpleNamespace, function: str) -> list[dict[str, Any]]:
    return [kw for name, kw in fake.conn.catalog_calls if name == function]


def test_sqltables_gets_the_catalog_as_an_escaped_pattern(
    fake: SimpleNamespace,
) -> None:
    _populate(fake.conn)
    fake.conn.info[14] = "\\"  # SQL_SEARCH_PATTERN_ESCAPE
    fake.conn.info[16] = "stores_demo%"
    fake.conn.catalogs = ["stores_demo%", "storesXdemo"]
    fake.conn.catalog["tables"] = [
        ("stores_demo%", *row[1:]) for row in fake.conn.catalog["tables"]
    ]
    db = ODBCDatabase(URL)
    db.get_tables()
    db.get_columns()
    db.get_pks()
    tables = [kw for kw in _calls(fake, "tables") if kw.get("catalog") != "%"]
    assert tables == [{"catalog": "stores\\_demo\\%"}]
    # Ordinary arguments take the name literally.
    assert {kw.get("catalog") for kw in _calls(fake, "columns")} == {"stores_demo%"}
    assert {kw.get("catalog") for kw in _calls(fake, "primaryKeys")} == {"stores_demo%"}


def test_the_escape_character_itself_is_escaped_first(fake: SimpleNamespace) -> None:
    fake.conn.info[14] = "\\"
    db = ODBCDatabase(URL)
    assert db._pattern("a\\b_c") == "a\\\\b\\_c"


def test_without_an_escape_the_catalog_goes_as_is(fake: SimpleNamespace) -> None:
    _populate(fake.conn)
    fake.conn.info[16] = "stores_demo"
    fake.conn.catalogs = ["stores_demo"]  # info[14] unset: unsupported
    db = ODBCDatabase(URL)
    db.get_tables()
    tables = [kw for kw in _calls(fake, "tables") if kw.get("catalog") != "%"]
    assert tables == [{"catalog": "stores_demo"}]


def test_a_driver_taking_the_catalog_literally_is_asked_again_unescaped(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch
) -> None:
    # An ODBC 2-style driver: the escaped name matches no catalog.
    _populate(fake.conn)
    fake.conn.info[14] = "\\"
    fake.conn.info[16] = "Demo_1"
    fake.conn.catalogs = ["Demo_1"]
    fake.conn.catalog["tables"] = [("Demo_1", "demo", "Orders", "TABLE", None)]
    real = FakeCursor._catalog

    def literal(self: FakeCursor, name: str, **kwargs: Any) -> FakeCursor:
        if name == "tables" and "\\" in str(kwargs.get("catalog", "")):
            self.conn.catalog_calls.append((name, kwargs))
            self._rows = []
            return self
        return real(self, name, **kwargs)

    monkeypatch.setattr(FakeCursor, "_catalog", literal)
    db = ODBCDatabase(URL)
    assert list(db.get_tables().table_name) == ["Orders"]
    tables = [kw for kw in _calls(fake, "tables") if kw.get("catalog") != "%"]
    assert tables == [{"catalog": "Demo\\_1"}, {"catalog": "Demo_1"}]


# ----------------------------------------------------------------------
# Booleans, quoting, catalog addressability, stand-ins, schema DML
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "value"),
    [("autocommit", "flase"), ("readonly", "treu"), ("readonly", "2")],
)
def test_a_misspelt_true_false_setting_is_refused(name: str, value: str) -> None:
    with pytest.raises(ValueError, match=f"ODBC {name} must be true or false"):
        _parse_connection_string(f"{URL}&{name}={value}")


@pytest.mark.parametrize(
    ("query", "readonly", "autocommit"),
    [
        ("", False, True),
        ("&readonly=on&autocommit=off", True, False),
        ("&readonly=YES&autocommit=0", True, False),
        ("&readonly=false&autocommit=True", False, True),
    ],
)
def test_true_false_spellings(query: str, readonly: bool, autocommit: bool) -> None:
    settings = _parse_connection_string(f"{URL}{query}")
    assert (settings["readonly"], settings["autocommit"]) == (readonly, autocommit)


def test_a_driver_without_quoted_identifiers_gets_bare_names(
    fake: SimpleNamespace,
) -> None:
    fake.conn.info[29] = " "  # SQL_IDENTIFIER_QUOTE_CHAR: blank = not supported
    db = ODBCDatabase(URL)
    assert db.qualify("demo", "Orders") == "Demo.demo.Orders"
    with pytest.raises(ValueError, match="needs quoting"):
        db.qualify("demo", "Order Details")


def test_an_unreadable_quote_character_falls_back_to_double_quotes(
    fake: SimpleNamespace,
) -> None:
    del fake.conn.info[29]  # the lookup fails, which is not a blank answer
    assert ODBCDatabase(URL).qualify("demo", "Orders") == '"Demo"."demo"."Orders"'


def _refuse_switch(monkeypatch: MonkeyPatch) -> None:
    def refuse(self: FakeConnection, attr: int, value: str) -> None:
        raise FakeError("HYC00", "optional feature not implemented")

    monkeypatch.setattr(FakeConnection, "set_attr", refuse)


# SQL_CATALOG_USAGE: 0, no catalog names in DML; 17, DML allowed. Either way
# catalog functions may answer for the bound catalog (Virtuoso's
# SQLForeignKeys does), so a catalog the driver will not switch to is refused.
@pytest.mark.parametrize("usage", [0, 17])
def test_a_catalog_the_driver_will_not_switch_to_is_refused(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch, usage: int
) -> None:
    _refuse_switch(monkeypatch)
    fake.conn.info[92] = usage
    with pytest.raises(ValueError, match="cannot work in catalog 'Other'"):
        ODBCDatabase(f"{URL}&catalog=Other")
    assert fake.conn.closed


def test_a_catalog_the_driver_does_not_list_is_refused_on_connect(
    fake: SimpleNamespace,
) -> None:
    # Virtuoso switches to any name, so the list is what catches a typo.
    with pytest.raises(ValueError, match="'Nope' was not found. Available: "):
        ODBCDatabase(f"{URL}&catalog=Nope")
    assert fake.conn.closed


def test_the_bound_catalog_needs_no_switch(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch
) -> None:
    _refuse_switch(monkeypatch)
    assert ODBCDatabase(f"{URL}&catalog=Demo")._catalog == "Demo"


def test_a_typed_catalog_takes_the_drivers_spelling(fake: SimpleNamespace) -> None:
    db = ODBCDatabase(f"{URL}&catalog=other")  # the driver lists "Other"
    assert db._catalog == "Other"
    assert db.qualify("demo", "T") == '"Other"."demo"."T"'


def test_a_real_schema_named_like_the_catalog_keeps_its_name(
    fake: SimpleNamespace,
) -> None:
    fake.conn.catalog["tables"] = [
        ("Demo", None, "Loose", "TABLE", None),  # no schema: shown under "Demo"
        ("Demo", "Demo", "Tax", "TABLE", None),  # a real schema called Demo
    ]
    db = ODBCDatabase(URL)
    db.get_tables()
    assert db.qualify("Demo", "Loose") == '"Demo"."Loose"'
    assert db.qualify("Demo", "Tax") == '"Demo"."Demo"."Tax"'


def test_stand_ins_are_rebuilt_with_each_listing(fake: SimpleNamespace) -> None:
    fake.conn.catalog["tables"] = [("Demo", None, "T", "TABLE", None)]
    db = ODBCDatabase(URL)
    db.get_tables()
    assert db.qualify("Demo", "T") == '"Demo"."T"'
    # The table now has a schema of that name: the old stand-in must not linger.
    fake.conn.catalog["tables"] = [("Demo", "Demo", "T", "TABLE", None)]
    db.get_tables()
    assert db.qualify("Demo", "T") == '"Demo"."Demo"."T"'


def test_schemas_stay_out_of_names_the_driver_says_dml_cannot_take(
    fake: SimpleNamespace,
) -> None:
    fake.conn.info[91] = 2  # SQL_SCHEMA_USAGE: schemas exist, not in DML
    db = ODBCDatabase(URL)
    assert db.qualify("demo", "Orders") == '"Demo"."Orders"'


def test_the_unescaped_retry_runs_when_no_row_is_the_covered_catalogs(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch
) -> None:
    # A literal driver matches the escaped name against a catalog that is
    # really called "Demo\_1"; none of those rows belong to "Demo_1".
    fake.conn.info[14] = "\\"
    fake.conn.info[16] = "Demo_1"
    fake.conn.catalogs = ["Demo_1", "Demo\\_1"]
    real = FakeCursor._catalog

    def literal(self: FakeCursor, name: str, **kwargs: Any) -> FakeCursor:
        if name == "tables" and kwargs.get("catalog") not in (None, "%"):
            self.conn.catalog_calls.append((name, kwargs))
            cat = kwargs["catalog"]
            self._rows = [(cat, "demo", f"In_{cat}", "TABLE", None)]
            return self
        return real(self, name, **kwargs)

    monkeypatch.setattr(FakeCursor, "_catalog", literal)
    db = ODBCDatabase(URL)
    assert list(db.get_tables().table_name) == ["In_Demo_1"]


def test_an_exact_catalog_name_wins_over_a_case_insensitive_one(
    fake: SimpleNamespace,
) -> None:
    fake.conn.catalogs = ["Demo", "demo"]  # a case-sensitive engine
    db = ODBCDatabase(f"{URL}&catalog=demo")
    assert db._catalog == "demo"


def test_a_catalog_matching_several_by_case_only_is_refused(
    fake: SimpleNamespace,
) -> None:
    fake.conn.catalogs = ["Demo", "DEMO"]
    with pytest.raises(ValueError, match="differ only by case"):
        ODBCDatabase(f"{URL}&catalog=demo")
    assert fake.conn.closed


# ----------------------------------------------------------------------
# Case-sensitive catalog names, empty true/false values, stand-in clashes
# ----------------------------------------------------------------------


def test_a_case_only_different_catalog_is_switched_to(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch
) -> None:
    fake.conn.catalogs = ["Demo", "demo"]  # bound to "Demo" (info[16])
    db = ODBCDatabase(f"{URL}&catalog=demo")
    assert db._catalog == "demo"
    assert fake.conn.attrs == [(109, "demo")]  # SQL_ATTR_CURRENT_CATALOG


def test_a_case_only_different_catalog_sql_cannot_address_is_refused(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch
) -> None:
    fake.conn.catalogs = ["Demo", "demo"]
    fake.conn.info[92] = 0  # SQL_CATALOG_USAGE: no catalog names in DML

    def refuse(self: FakeConnection, attr: int, value: str) -> None:
        raise FakeError("HYC00", "optional feature not implemented")

    monkeypatch.setattr(FakeConnection, "set_attr", refuse)
    with pytest.raises(ValueError, match="cannot work in catalog 'demo'"):
        ODBCDatabase(f"{URL}&catalog=demo")


def test_case_sensitive_catalogs_keep_their_rows_and_keys_apart(
    fake: SimpleNamespace,
) -> None:
    fake.conn.catalogs = ["Demo", "demo"]
    fake.conn.catalog["tables"] = [
        ("demo", "s", "Orders", "TABLE", None),
        ("demo", "s", "Customers", "TABLE", None),
        ("Demo", "s", "Customers", "TABLE", None),
    ]
    # Orders in demo references Customers in Demo: another catalog's table.
    fake.conn.catalog["foreignKeys"] = [
        ("Demo", "s", "Customers", "Id", "demo", "s", "Orders", "CustomerId", 1)
    ]
    db = ODBCDatabase(f"{URL}&catalog=demo")
    assert sorted(db.get_tables().table_name) == ["Customers", "Orders"]
    assert db.get_fks().empty


def test_without_case_only_differences_case_is_still_ignored(
    fake: SimpleNamespace,
) -> None:
    fake.conn.catalog["tables"] = [("DEMO", "demo", "Orders", "TABLE", None)]
    db = ODBCDatabase(URL)  # bound and listed as "Demo"; rows say "DEMO"
    assert list(db.get_tables().table_name) == ["Orders"]


@pytest.mark.parametrize("value", ["", "   "])
@pytest.mark.parametrize("name", ["autocommit", "readonly"])
def test_an_empty_true_false_setting_is_refused(name: str, value: str) -> None:
    with pytest.raises(
        ValueError, match=f"ODBC {name} must be true or false, not empty"
    ):
        _parse_connection_string(f"{URL}&{name}={value}")


def test_a_table_listed_with_and_without_a_like_named_schema_is_refused(
    fake: SimpleNamespace,
) -> None:
    fake.conn.catalog["tables"] = [
        ("Demo", None, "Tax", "TABLE", None),
        ("Demo", "Demo", "Tax", "TABLE", None),
    ]
    db = ODBCDatabase(URL)
    with pytest.raises(ValueError, match="cannot be told apart"):
        db.get_tables()
    assert db.get_schemas() == ["Demo"]  # the schema picker still works
    # The allowlist resolves it by skipping both: they share the shown schema.
    assert list(ODBCDatabase(URL, schemas=["Other"]).get_tables().table_name) == []


# ----------------------------------------------------------------------
# Drivers without SQL_ATTR_QUERY_TIMEOUT; the bounded view-text lookup
# ----------------------------------------------------------------------


def _without_query_timeout(monkeypatch: MonkeyPatch) -> list[int]:
    """Make FakeConnection refuse SQL_ATTR_QUERY_TIMEOUT, as the UDA agent does."""
    attempts: list[int] = []

    def refuse(self: FakeConnection, value: int) -> None:
        attempts.append(value)
        raise FakeError("IM001", "Driver does not support this function")

    monkeypatch.setattr(
        FakeConnection, "timeout", property(lambda self: 0, refuse), raising=False
    )
    return attempts


def test_a_driver_without_query_timeouts_is_timed_out_with_sqlcancel(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch
) -> None:
    import threading as _threading

    attempts = _without_query_timeout(monkeypatch)
    cancelled = _threading.Event()

    def slow(self: FakeCursor, sql: str, *params: Any) -> FakeCursor:
        if not cancelled.wait(5):  # a statement that runs until cancelled
            raise AssertionError("never cancelled")
        raise FakeError("HY010", "Function sequence error")  # what the agent says

    monkeypatch.setattr(FakeCursor, "execute", slow)
    monkeypatch.setattr(
        FakeCursor, "cancel", lambda self: cancelled.set(), raising=False
    )
    db = ODBCDatabase(URL)
    with pytest.raises(StatementTimeout):
        db.execute("SELECT slow", timeout_s=0.2)
    cancelled.clear()
    with pytest.raises(StatementTimeout):
        db.execute("SELECT slow", timeout_s=0.2)
    assert attempts == [1]  # the attribute is tried once, then not again


class _ManualTimer:
    """threading.Timer that fires only when the test says so."""

    made: list["_ManualTimer"] = []

    def __init__(self, interval: float, function: Any, args: Any = ()) -> None:
        self.function, self.args = function, args
        self.cancelled = self.joined = False
        self.daemon = False
        _ManualTimer.made.append(self)

    def start(self) -> None:
        pass

    def cancel(self) -> None:
        self.cancelled = True

    def join(self) -> None:
        self.joined = True

    def fire(self) -> None:  # what the real timer does when its time comes
        if not self.cancelled:
            self.function(*self.args)


def test_a_quick_statement_disarms_the_fallback_timer(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch
) -> None:
    import auto_ontology.connectors.odbc as odbc_module

    _without_query_timeout(monkeypatch)
    _ManualTimer.made = []
    monkeypatch.setattr(odbc_module.threading, "Timer", _ManualTimer)
    calls: list[str] = []
    monkeypatch.setattr(
        FakeCursor, "cancel", lambda self: calls.append("cancel"), raising=False
    )
    fake.conn.responses["SELECT 1"] = (["x"], [(1,)])
    db = ODBCDatabase(URL)
    assert db.execute("SELECT 1", timeout_s=5).iloc[0, 0] == 1
    (timer,) = _ManualTimer.made
    assert timer.cancelled and timer.joined
    timer.fire()  # too late: disarmed, so nothing is cancelled
    assert calls == []


def _cancel_held_until_joined(monkeypatch: MonkeyPatch) -> SimpleNamespace:
    """A SQLCancel that runs until the statement's thread joins the timer.

    Nothing but the join lets the cancel finish (or a close or rollback, so a
    regression fails rather than hangs). What ran before the join records the
    cancel as unfinished, whatever the threads' timing.
    """
    import threading as _threading

    import auto_ontology.connectors.odbc as odbc_module

    _without_query_timeout(monkeypatch)
    state = SimpleNamespace(
        started=_threading.Event(),
        release=_threading.Event(),
        done=_threading.Event(),
        seen=[],
        timed_out=False,
    )

    class Timer(_threading.Timer):
        def join(self, timeout: float | None = None) -> None:
            state.release.set()
            super().join(timeout)

    def held_cancel(self: FakeCursor) -> None:
        state.started.set()
        # Only a join, close or rollback releases it; a timeout would let the
        # cancel finish on its own, so it fails the test instead.
        if state.release.wait(5):
            state.done.set()
        else:
            state.timed_out = True

    def fails_once_cancel_starts(self: FakeCursor, sql: str, *p: Any) -> FakeCursor:
        assert state.started.wait(5), "cancel timer did not fire"
        raise FakeError("HY008", "Operation canceled")

    def record(what: str) -> Any:
        def call(self: Any) -> None:
            state.seen.append((what, state.done.is_set()))
            state.release.set()

        return call

    def reset() -> None:  # after connecting, which closes cursors too
        state.release.clear()
        state.seen.clear()

    state.reset = reset
    monkeypatch.setattr(odbc_module.threading, "Timer", Timer)
    monkeypatch.setattr(FakeCursor, "cancel", held_cancel, raising=False)
    monkeypatch.setattr(FakeCursor, "execute", fails_once_cancel_starts)
    monkeypatch.setattr(FakeCursor, "close", record("close"))
    monkeypatch.setattr(FakeConnection, "rollback", record("rollback"), raising=False)
    return state


def test_the_cursor_is_closed_only_after_a_running_cancel_returns(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch
) -> None:
    state = _cancel_held_until_joined(monkeypatch)
    db = ODBCDatabase(URL)
    state.reset()  # cursors closed while connecting
    with pytest.raises(StatementTimeout):
        db.execute("SELECT slow", timeout_s=0.05)
    assert state.seen == [("close", True)]
    assert not state.timed_out


def test_the_rollback_waits_for_a_running_cancel(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch
) -> None:
    state = _cancel_held_until_joined(monkeypatch)
    db = ODBCDatabase(f"{URL}&autocommit=false")
    state.reset()
    with pytest.raises(StatementTimeout):
        db.execute("SELECT slow", timeout_s=0.05)
    assert state.seen == [("rollback", True), ("close", True)]
    assert not state.timed_out


def test_a_timeout_refused_at_cursor_creation_falls_back_to_sqlcancel(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch
) -> None:
    import auto_ontology.connectors.odbc as odbc_module

    _ManualTimer.made = []
    monkeypatch.setattr(odbc_module.threading, "Timer", _ManualTimer)
    real_cursor = FakeConnection.cursor

    def cursor(self: FakeConnection) -> FakeCursor:
        if self.timeout:  # the setter took it; creating the cursor refuses it
            raise FakeError("IM001", "Driver does not support this function")
        return real_cursor(self)

    monkeypatch.setattr(FakeConnection, "cursor", cursor)
    fake.conn.responses["SELECT 1"] = (["x"], [(1,)])
    db = ODBCDatabase(URL)
    assert db.execute("SELECT 1", timeout_s=5).iloc[0, 0] == 1
    assert not db._query_timeout_attr and fake.conn.timeout == 0
    assert len(_ManualTimer.made) == 1  # timed by SQLCancel instead


@pytest.mark.parametrize("state", ["08S01", "HYT01"])
def test_a_lost_connection_after_the_timer_fired_is_still_raised(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch, state: str
) -> None:
    import threading as _threading

    _without_query_timeout(monkeypatch)
    cancelled = _threading.Event()

    def link_lost(self: FakeCursor, sql: str, *p: Any) -> FakeCursor:
        assert cancelled.wait(5), "cancel timer did not fire"
        raise FakeError(state, "communication link failure")

    monkeypatch.setattr(FakeCursor, "execute", link_lost)
    monkeypatch.setattr(
        FakeCursor, "cancel", lambda self: cancelled.set(), raising=False
    )
    db = ODBCDatabase(URL)
    with pytest.raises(FakeError, match="link failure"):
        db.execute("SELECT slow", timeout_s=0.05)


@pytest.mark.parametrize("state", ["08S01", "08003", "HYT01"])
def test_a_lost_connection_while_setting_the_timeout_is_raised(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch, state: str
) -> None:
    import auto_ontology.connectors.odbc as odbc_module

    def lost(self: FakeConnection, value: int) -> None:
        raise FakeError(state, "communication link failure")

    monkeypatch.setattr(
        FakeConnection, "timeout", property(lambda self: 0, lost), raising=False
    )
    _ManualTimer.made = []
    monkeypatch.setattr(odbc_module.threading, "Timer", _ManualTimer)
    fake.conn.responses["SELECT 1"] = (["x"], [(1,)])
    db = ODBCDatabase(URL)
    with pytest.raises(FakeError, match="link failure"):
        db.execute("SELECT 1", timeout_s=5)
    # Not taken for a driver without the attribute: no SQLCancel fallback.
    assert db._query_timeout_attr and _ManualTimer.made == []


def _in_catalog(conn: Any, catalog: str) -> None:
    """Move the populated tables and keys into *catalog*."""
    for function in ("tables", "columns", "primaryKeys"):
        conn.catalog[function] = [
            (catalog,) + tuple(row[1:]) for row in conn.catalog[function]
        ]
    conn.catalog["foreignKeys"] = [
        (catalog,) + tuple(row[1:4]) + (catalog,) + tuple(row[5:])
        for row in conn.catalog["foreignKeys"]
    ]


def test_no_foreign_keys_in_the_current_catalog_are_none(
    fake: SimpleNamespace,
) -> None:
    _populate(fake.conn)
    _in_catalog(fake.conn, "Other")
    fake.conn.catalog["foreignKeys"] = []
    assert ODBCDatabase(f"{URL}&catalog=Other").get_fks().empty  # switch took


def test_stand_ins_tell_table_names_apart_by_case(fake: SimpleNamespace) -> None:
    fake.conn.catalog["tables"] = [
        ("Demo", None, "Tax", "TABLE", None),  # no schema
        ("Demo", "Demo", "tax", "TABLE", None),  # a real schema, another table
    ]
    db = ODBCDatabase(URL)
    assert sorted(db.get_tables().table_name) == ["Tax", "tax"]  # no clash
    assert db.qualify("Demo", "Tax") == '"Demo"."Tax"'
    assert db.qualify("Demo", "tax") == '"Demo"."Demo"."tax"'


def test_view_text_that_takes_too_long_leaves_views_without_text(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch
) -> None:
    _populate(fake.conn)
    db = ODBCDatabase(URL)
    limits: list[Any] = []

    def slow(sql: str, parameters: Any = None, *, timeout_s: Any = None) -> Any:
        limits.append(timeout_s)
        raise StatementTimeout.since(timeout_s, 0.0)

    monkeypatch.setattr(db, "execute", slow)
    views = db.get_views()
    assert list(views.table_name) == ["OrderView"]
    assert views.view_definition.isna().all()
    assert limits == [30.0]  # bounded, and the next form is not tried


@pytest.mark.parametrize("state", ["HYT00", "S1T00"])
def test_a_view_text_query_timeout_leaves_views_without_text(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch, state: str
) -> None:
    # A query timeout here is the connector's own bound on an optional lookup.
    _populate(fake.conn)
    db = ODBCDatabase(URL)
    original = FakeCursor.execute

    def timed_out(self: FakeCursor, sql: str, *params: Any) -> FakeCursor:
        if "information_schema.views" in sql:
            raise FakeError(state, "query timeout expired")
        return original(self, sql, *params)

    monkeypatch.setattr(FakeCursor, "execute", timed_out)
    views = db.get_views()
    assert list(views.table_name) == ["OrderView"]
    assert views.view_definition.isna().all()


# ----------------------------------------------------------------------
# With a schema allowlist, tables and columns are listed per schema
# ----------------------------------------------------------------------


def _is_all_schemas(kwargs: dict[str, Any]) -> bool:
    """SQL_ALL_SCHEMAS or SQL_ALL_CATALOGS: a listing of names, not of tables."""
    return kwargs.get("table") == "" and (
        (kwargs.get("catalog") == "" and kwargs.get("schema") == "%")
        or (kwargs.get("catalog") == "%" and kwargs.get("schema") == "")
    )


def test_an_allowlist_lists_tables_and_columns_one_schema_at_a_time(
    fake: SimpleNamespace,
) -> None:
    _populate(fake.conn)
    db = ODBCDatabase(URL, schemas=["SALES"])  # the driver spells it "sales"
    assert set(db.get_tables()["table_schema"]) == {"sales"}
    db.get_columns()
    scoped = [
        (name, kwargs)
        for name, kwargs in fake.conn.catalog_calls
        if name in ("tables", "columns") and not _is_all_schemas(kwargs)
    ]
    assert scoped
    # Every table and column listing named the schema, in the driver's spelling.
    assert {kwargs.get("schema") for _, kwargs in scoped} == {"sales"}
    assert {name for name, _ in scoped} == {"tables", "columns"}


def test_the_schema_picker_still_lists_every_schema(fake: SimpleNamespace) -> None:
    _populate(fake.conn)
    db = ODBCDatabase(URL, schemas=["sales"])
    db.get_tables()  # caches the scoped listing first
    assert db.get_schemas() == ["demo", "sales"]


def test_without_a_schema_list_from_the_driver_everything_is_listed_and_filtered(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch
) -> None:
    _populate(fake.conn)
    original = FakeCursor._catalog

    def no_schema_list(self: FakeCursor, name: str, **kwargs: Any) -> FakeCursor:
        if name == "tables" and _is_all_schemas(kwargs):
            self._rows = []
            return self
        return original(self, name, **kwargs)

    monkeypatch.setattr(FakeCursor, "_catalog", no_schema_list)
    db = ODBCDatabase(URL, schemas=["sales"])
    assert set(db.get_tables()["table_schema"]) == {"sales"}
    listings = [
        kwargs
        for name, kwargs in fake.conn.catalog_calls
        if name == "tables" and not _is_all_schemas(kwargs)
    ]
    assert listings and all("schema" not in kwargs for kwargs in listings)


def test_an_allowlisted_schema_name_is_escaped_as_a_pattern(
    fake: SimpleNamespace,
) -> None:
    _populate(fake.conn)
    fake.conn.info[14] = "\\"  # SQL_SEARCH_PATTERN_ESCAPE
    fake.conn.catalog["tables"].append(("Demo", "my_app", "Things", "TABLE", None))
    db = ODBCDatabase(URL, schemas=["my_app"])
    assert db.get_tables()["table_name"].tolist() == ["Things"]
    schemas = {
        kwargs.get("schema")
        for name, kwargs in fake.conn.catalog_calls
        if name == "tables" and not _is_all_schemas(kwargs)
    }
    assert schemas == {"my\\_app"}


@pytest.fixture
def mixed(fake: SimpleNamespace) -> SimpleNamespace:
    """A catalog holding tables with a schema and tables with none."""
    conn = FakeConnection("Mixed", "shop")
    conn.catalogs = ["shop"]
    conn.catalog["tables"] = [
        ("shop", None, "Loose", "TABLE", None),
        ("shop", "app", "Real", "TABLE", None),
    ]
    conn.catalog["columns"] = [
        ("shop", schema, table, "Id", 4, "INT", 10, 4, 0, 10, 0)
        for schema, table in ((None, "Loose"), ("app", "Real"))
    ]
    fake.conn = conn
    return fake


@pytest.mark.parametrize(
    ("allowlist", "expected"),
    [
        (["shop"], [("shop", "Loose")]),
        (["SHOP", "app"], [("app", "Real"), ("shop", "Loose")]),
        (["app"], [("app", "Real")]),
        (["app", "missing"], [("app", "Real")]),
    ],
)
def test_an_allowlist_keeps_tables_shown_under_the_catalogs_name(
    mixed: SimpleNamespace, allowlist: list[str], expected: list[tuple[str, str]]
) -> None:
    db = ODBCDatabase("odbc://u@/?dsn=X", schemas=allowlist)
    for frame in (db.get_tables(), db.get_columns()):
        shown = frame[["table_schema", "table_name"]].to_numpy()
        assert [tuple(row) for row in shown] == expected


def test_an_allowlist_still_refuses_a_schema_clashing_with_the_catalogs_name(
    mixed: SimpleNamespace,
) -> None:
    mixed.conn.catalog["tables"].append(("shop", "shop", "Loose", "TABLE", None))
    with pytest.raises(ValueError, match="cannot be told"):
        ODBCDatabase("odbc://u@/?dsn=X", schemas=["shop"]).get_tables()


def test_a_schema_the_driver_leaves_out_of_its_list_is_still_ingested(
    fake: SimpleNamespace, monkeypatch: MonkeyPatch
) -> None:
    _populate(fake.conn)
    original = FakeCursor._catalog

    def partial(self: FakeCursor, name: str, **kwargs: Any) -> FakeCursor:
        original(self, name, **kwargs)
        if name == "tables" and kwargs.get("schema") == "%":
            self._rows = [row for row in self._rows if row[1] != "sales"]
        return self

    monkeypatch.setattr(FakeCursor, "_catalog", partial)
    db = ODBCDatabase(URL, schemas=["sales", "sys"])
    assert set(db.get_tables()["table_schema"]) == {"sales"}


def test_an_allowlist_on_an_engine_without_schemas_lists_everything(
    schemaless: SimpleNamespace,
) -> None:
    db = ODBCDatabase("odbc://u@/?dsn=MySQL", schemas=["shop"])
    assert set(db.get_tables()["table_schema"]) == {"shop"}
    assert not any(
        "schema" in kwargs
        for name, kwargs in schemaless.conn.catalog_calls
        if name in ("tables", "columns") and not _is_all_schemas(kwargs)
    )
