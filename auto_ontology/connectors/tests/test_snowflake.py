# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import base64
from decimal import Decimal
from typing import Any

import pandas as pd
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from pytest import MonkeyPatch

from auto_ontology.catalog.extract import data_for_populate_tabular
from auto_ontology.connectors.snowflake import (
    SnowflakeDatabase,
    _parse_connection_string,
    _quoted_identifier,
)


def _connection_string(query: str = "") -> str:
    suffix = f"&{query}" if query else ""
    return f"snowflake://user:password@account?warehouse=warehouse&database=db{suffix}"


@pytest.fixture(scope="module")
def rsa_key() -> rsa.RSAPrivateKey:
    """One key for the whole module; generation is the slow part of these tests."""
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


def _pem(key: rsa.RSAPrivateKey, passphrase: bytes | None = None) -> str:
    encryption = (
        serialization.BestAvailableEncryption(passphrase)
        if passphrase
        else serialization.NoEncryption()
    )
    return key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=encryption,
    ).decode()


def _keypair_connection_string(pem: str, query: str = "") -> str:
    encoded = base64.urlsafe_b64encode(pem.encode()).decode()
    suffix = f"&{query}" if query else ""
    return (
        f"snowflake://user@account?warehouse=warehouse&database=db"
        f"&private_key={encoded}{suffix}"
    )


def _tables() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "table_schema": ["GPU_FLEET", "GPU_FLEET", "CRM"],
            "table_name": ["GPUS", "JOBS", "CUSTOMERS"],
        }
    )


def test_url_schema_filters_introspection() -> None:
    database = SnowflakeDatabase(_connection_string("schema=gpu_fleet"))

    filtered = database._filter_by_schema(_tables())

    assert filtered["table_name"].tolist() == ["GPUS", "JOBS"]


def test_explicit_schema_selection_overrides_url_schema() -> None:
    database = SnowflakeDatabase(
        _connection_string("schema=gpu_fleet"),
        schemas=["crm"],
    )

    filtered = database._filter_by_schema(_tables())

    assert filtered["table_name"].tolist() == ["CUSTOMERS"]


def test_missing_schema_keeps_all_visible_schemas() -> None:
    database = SnowflakeDatabase(_connection_string())

    filtered = database._filter_by_schema(_tables())

    assert filtered.equals(_tables())


def test_password_auth_passes_password_and_no_key() -> None:
    kwargs, warehouse, database = _parse_connection_string(_connection_string())

    assert kwargs["password"] == "password"
    assert "private_key" not in kwargs
    assert (warehouse, database) == ("warehouse", "db")


def test_private_key_replaces_password(rsa_key: rsa.RSAPrivateKey) -> None:
    kwargs, _, _ = _parse_connection_string(_keypair_connection_string(_pem(rsa_key)))

    # The driver takes DER bytes, and no password may be sent alongside a key.
    assert isinstance(kwargs["private_key"], bytes)
    assert "password" not in kwargs
    assert kwargs["user"] == "user"


def test_private_key_der_matches_the_supplied_key(rsa_key: rsa.RSAPrivateKey) -> None:
    kwargs, _, _ = _parse_connection_string(_keypair_connection_string(_pem(rsa_key)))

    expected = rsa_key.private_bytes(
        encoding=serialization.Encoding.DER,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    assert kwargs["private_key"] == expected


def test_bare_pem_is_accepted_without_base64(rsa_key: rsa.RSAPrivateKey) -> None:
    """Hand-written connection strings should not have to pre-encode the key."""
    from urllib.parse import quote

    conn = (
        f"snowflake://user@account?warehouse=warehouse&database=db"
        f"&private_key={quote(_pem(rsa_key), safe='')}"
    )

    kwargs, _, _ = _parse_connection_string(conn)

    assert isinstance(kwargs["private_key"], bytes)


def test_pem_with_literal_backslash_n_is_repaired(rsa_key: rsa.RSAPrivateKey) -> None:
    """A PEM round-tripped through JSON often loses its real newlines."""
    mangled = _pem(rsa_key).replace("\n", "\\n")

    kwargs, _, _ = _parse_connection_string(_keypair_connection_string(mangled))

    assert isinstance(kwargs["private_key"], bytes)


def test_encrypted_key_accepts_passphrase(rsa_key: rsa.RSAPrivateKey) -> None:
    conn = _keypair_connection_string(
        _pem(rsa_key, passphrase=b"s3cret"), query="private_key_passphrase=s3cret"
    )

    kwargs, _, _ = _parse_connection_string(conn)

    assert isinstance(kwargs["private_key"], bytes)


def test_encrypted_key_without_passphrase_says_so(rsa_key: rsa.RSAPrivateKey) -> None:
    conn = _keypair_connection_string(_pem(rsa_key, passphrase=b"s3cret"))

    with pytest.raises(ValueError, match="private_key_passphrase"):
        _parse_connection_string(conn)


def test_missing_both_credentials_is_rejected() -> None:
    with pytest.raises(ValueError, match="password or a private_key"):
        _parse_connection_string("snowflake://user@account?warehouse=wh&database=db")


def test_unparseable_private_key_is_rejected() -> None:
    conn = _keypair_connection_string("not a key at all")

    with pytest.raises(ValueError, match="could not be parsed"):
        _parse_connection_string(conn)


def test_query_history_excludes_blank_query_text(monkeypatch: MonkeyPatch) -> None:
    database = SnowflakeDatabase(_connection_string())
    captured_sql = ""

    def execute(sql: str) -> pd.DataFrame:
        nonlocal captured_sql
        captured_sql = sql
        return pd.DataFrame(columns=["end_time", "query_text"])

    monkeypatch.setattr(database, "execute", execute)

    database.get_queries()

    assert "NULLIF(TRIM(QUERY_TEXT), '') IS NOT NULL" in captured_sql


def test_columns_spell_out_the_scale_of_a_number(monkeypatch: MonkeyPatch) -> None:
    """DATA_TYPE alone says NUMBER for a key and an amount alike."""
    database = SnowflakeDatabase(_connection_string())
    captured_sql = ""

    def execute(sql: str) -> pd.DataFrame:
        nonlocal captured_sql
        captured_sql = sql
        return pd.DataFrame()

    monkeypatch.setattr(database, "execute", execute)

    database.get_columns()

    assert (
        "'NUMBER(' || NUMERIC_PRECISION || ',' || NUMERIC_SCALE || ')'" in captured_sql
    )


class _FakeCursor:
    def __init__(self, description: list[tuple[Any, ...]], rows: list[tuple[Any, ...]]):
        self._description = description
        self._rows = rows
        self.description: list[tuple[Any, ...]] | None = None

    def __enter__(self) -> "_FakeCursor":
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def execute(self, sql: str, parameters: list | None = None) -> None:
        if not sql.startswith("USE WAREHOUSE"):
            self.description = self._description

    def fetchall(self) -> list[tuple[Any, ...]]:
        return self._rows


class _FakeConnection:
    def __init__(self, cursor: _FakeCursor):
        self._cursor = cursor

    def __enter__(self) -> "_FakeConnection":
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def cursor(self) -> _FakeCursor:
        return self._cursor


def _execute(
    monkeypatch: MonkeyPatch,
    description: list[tuple[Any, ...]],
    rows: list[tuple[Any, ...]],
) -> pd.DataFrame:
    cursor = _FakeCursor(description, rows)
    monkeypatch.setattr(
        "auto_ontology.connectors.snowflake.snowflake.connector.connect",
        lambda **_: _FakeConnection(cursor),
    )
    return SnowflakeDatabase(_connection_string()).execute('SELECT "ID" FROM "T"')


# Snowflake's cursor.description: (name, type_code, display_size, internal_size,
# precision, scale, is_nullable). Type code 0 is FIXED, i.e. NUMBER(p, s).
_NUMBER_38_0 = ("ID", 0, None, None, 38, 0, True)


@pytest.mark.parametrize("value", [2**53 + 1, 2**63 - 1, -(2**53) - 1, 7])
def test_an_integer_column_with_a_null_keeps_exact_values(
    monkeypatch: MonkeyPatch, value: int
) -> None:
    """pandas would read the column as float64, rounding ids above 2**53."""
    frame = _execute(monkeypatch, [_NUMBER_38_0], [(value,), (None,)])

    assert frame["ID"].dtype == "object"
    assert frame["ID"].tolist() == [value, None]
    assert type(frame["ID"].iloc[0]) is int


@pytest.mark.parametrize(
    ("rows", "dtype", "values"),
    [
        ([(1,), (2,)], "int64", [1, 2]),
        ([(None,), (None,)], "object", [None, None]),
        ([], "object", []),
    ],
    ids=["no-null", "all-null", "no-rows"],
)
def test_an_integer_column_without_a_mixed_null_keeps_its_dtype(
    monkeypatch: MonkeyPatch,
    rows: list[tuple[Any, ...]],
    dtype: str,
    values: list[Any],
) -> None:
    frame = _execute(monkeypatch, [_NUMBER_38_0], rows)

    assert frame["ID"].dtype == dtype
    assert frame["ID"].tolist() == values


def test_a_float_column_with_a_null_stays_float(monkeypatch: MonkeyPatch) -> None:
    frame = _execute(
        monkeypatch, [("ID", 1, None, None, None, None, True)], [(0.5,), (None,)]
    )

    assert frame["ID"].dtype == "float64"


def test_only_the_integer_columns_are_rebuilt(monkeypatch: MonkeyPatch) -> None:
    big = 2**53 + 1
    description = [
        ("RATIO", 1, None, None, None, None, True),
        ("ID", 0, None, None, 38, 0, True),
        ("AMOUNT", 0, None, None, 10, 2, True),
    ]
    rows = [(0.5, big, Decimal("1.25")), (None, None, None)]

    frame = _execute(monkeypatch, description, rows)

    assert frame["RATIO"].dtype == "float64"
    assert frame["ID"].tolist() == [big, None]
    assert frame["AMOUNT"].tolist() == [Decimal("1.25"), None]


def test_catalog_extracts_table_view_and_column_comments(
    monkeypatch: MonkeyPatch,
) -> None:
    database = SnowflakeDatabase(_connection_string("schema=sales"))

    def execute(sql: str) -> pd.DataFrame:
        if "FROM INFORMATION_SCHEMA.TABLES" in sql:
            assert "NULLIF(COMMENT, '') AS \"description\"" in sql
            return pd.DataFrame(
                [
                    ("SALES", "ORDERS", "BASE TABLE", "Orders from the web store"),
                    ("SALES", "RECENT_ORDERS", "VIEW", "Orders from the last 7 days"),
                    ("SALES", "RETURNS", "BASE TABLE", None),
                    ("PRIVATE", "ORDERS", "BASE TABLE", "Out of scope"),
                ],
                columns=["table_schema", "table_name", "table_type", "description"],
            )
        if "FROM INFORMATION_SCHEMA.COLUMNS" in sql:
            assert "NULLIF(COMMENT, '') AS \"description\"" in sql
            return pd.DataFrame(
                [
                    ("SALES", "ORDERS", "ID", "NUMBER(38,0)", False, 1, "Order ID"),
                    (
                        "SALES",
                        "RECENT_ORDERS",
                        "ID",
                        "NUMBER(38,0)",
                        False,
                        1,
                        "Recent order ID",
                    ),
                    ("SALES", "RETURNS", "ID", "NUMBER(38,0)", False, 1, None),
                    (
                        "PRIVATE",
                        "ORDERS",
                        "ID",
                        "NUMBER(38,0)",
                        False,
                        1,
                        "Out of scope",
                    ),
                ],
                columns=[
                    "table_schema",
                    "table_name",
                    "column_name",
                    "data_type",
                    "is_nullable",
                    "ordinal_position",
                    "description",
                ],
            )
        if sql.startswith("SHOW VIEWS"):
            return pd.DataFrame(
                [
                    (
                        "SALES",
                        "RECENT_ORDERS",
                        "CREATE VIEW RECENT_ORDERS AS SELECT ID FROM ORDERS",
                    )
                ],
                columns=["schema_name", "name", "text"],
            )
        if "QUERY_HISTORY" in sql:
            return pd.DataFrame(columns=["end_time", "query_text"])
        if sql.startswith(("SHOW PRIMARY KEYS", "SHOW IMPORTED KEYS")):
            return pd.DataFrame()
        pytest.fail(f"Unexpected introspection SQL: {sql}")

    monkeypatch.setattr(database, "execute", execute)

    catalog = data_for_populate_tabular(database)

    tables = catalog["tables"].set_index("table_name")
    assert list(tables.index) == ["ORDERS", "RECENT_ORDERS", "RETURNS"]
    assert tables.loc["ORDERS", "description"] == "Orders from the web store"
    assert tables.loc["RECENT_ORDERS", "description"] == "Orders from the last 7 days"
    assert pd.isna(tables.loc["RETURNS", "description"])
    columns = catalog["columns"].set_index(["table_name", "column_name"])
    assert list(columns.index) == [
        ("ORDERS", "ID"),
        ("RECENT_ORDERS", "ID"),
        ("RETURNS", "ID"),
    ]
    assert columns.loc[("ORDERS", "ID"), "description"] == "Order ID"
    assert columns.loc[("RECENT_ORDERS", "ID"), "description"] == "Recent order ID"
    assert pd.isna(columns.loc[("RETURNS", "ID"), "description"])


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        # Typed as in a worksheet: Snowflake resolves these by upper-casing.
        ("compute_wh", '"COMPUTE_WH"'),
        ("MY_DB$1", '"MY_DB$1"'),
        # Mixed case is kept as written, which is what existing connections use.
        ("Analytics", '"Analytics"'),
        # Wrapped in double quotes: used exactly.
        ('"compute_wh"', '"compute_wh"'),
        ('"we""ird"', '"we""ird"'),
        # Only creatable quoted, so matched as written.
        ("my db", '"my db"'),
        ('we"ird', '"we""ird"'),
    ],
)
def test_a_plain_name_is_quoted_as_snowflake_resolves_it(
    name: str, expected: str
) -> None:
    assert _quoted_identifier(name) == expected


def test_show_statements_name_the_database_snowflake_resolves(
    monkeypatch: MonkeyPatch,
) -> None:
    database = SnowflakeDatabase(_connection_string())
    statements: list[str] = []

    def execute(sql: str) -> pd.DataFrame:
        statements.append(sql)
        return pd.DataFrame()

    monkeypatch.setattr(database, "execute", execute)

    database.get_views()

    # The connection string's database is "db"; quoted as typed, that names a
    # database that does not exist while the login parameter found DB.
    assert statements == ['SHOW VIEWS IN DATABASE "DB"']
