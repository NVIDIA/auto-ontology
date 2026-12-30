# SPDX-FileCopyrightText: Copyright (c) 2026, Apple Federal Credit Union.
# SPDX-License-Identifier: Apache-2.0

"""Fabric connector, against a fake pyodbc.

The ``fabric`` extra is optional and CI does not install it, so every unit
test swaps in a fake ``pyodbc`` module. The live test at the bottom runs only
when ``AUTO_ONTOLOGY_FABRIC_TEST_URL`` names a real endpoint.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import re
import struct
import sys
from types import SimpleNamespace
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

import pandas as pd
import pytest
from pytest import LogCaptureFixture, MonkeyPatch
from sqlglot.dialects import DIALECTS

from auto_ontology.connectors.base import StatementTimeout
from auto_ontology.connectors.connection_string_factory import build_connection_string
from auto_ontology.connectors.db_errors import is_infrastructure_error
from auto_ontology.connectors.fabric import (
    SQL_COPT_SS_ACCESS_TOKEN,
    TOKEN_SCOPE,
    FabricDatabase,
    ReadOnlyViolation,
    _odbc_connection_string,
    _parse_connection_string,
    _resolve_dialect,
    _token_struct,
    prepare_read_only,
)
from auto_ontology.connectors.registry import CONNECTOR_REGISTRY, create_connector

HOST = "workspace.datawarehouse.fabric.microsoft.com"
URL = (
    f"fabric://client-id:s3cret@{HOST}/sales_wh"
    "?tenant_id=tenant-id&auth=service_principal"
)


# ----------------------------------------------------------------------
# Fake driver
# ----------------------------------------------------------------------


class FakeError(Exception):
    """Stands in for ``pyodbc.Error``: SQLSTATE first, then the message."""


Result = tuple[list[str], list[tuple[Any, ...]]]
Responder = Callable[[str], Result]


class FakeCursor:
    def __init__(self, connection: "FakeConnection", timeout: int) -> None:
        self.connection = connection
        self.timeout = timeout
        self.description: list[tuple[str]] | None = None
        self._rows: list[tuple[Any, ...]] = []
        self.closed = False

    def execute(self, sql: str, parameters: Any = None) -> None:
        self.connection.driver.executed.append((sql, parameters, self.timeout))
        columns, rows = self.connection.driver.respond(sql)
        self.description = [(name,) for name in columns] if columns else None
        self._rows = rows

    def fetchall(self) -> list[tuple[Any, ...]]:
        return self._rows

    def close(self) -> None:
        self.closed = True


class FakeConnection:
    def __init__(self, driver: "FakeDriver") -> None:
        self.driver = driver
        self.timeout = 0
        self.closed = False

    def cursor(self) -> FakeCursor:
        return FakeCursor(self, self.timeout)

    def close(self) -> None:
        self.closed = True


class FakeDriver:
    """Records every connect and statement; answers via *respond*."""

    def __init__(self) -> None:
        self.connects: list[tuple[str, dict[str, Any]]] = []
        self.connections: list[FakeConnection] = []
        self.executed: list[tuple[str, Any, int]] = []
        self.respond: Responder = lambda _sql: (["value"], [(1,)])
        # pyodbc's own default is pooling on.
        self.module = SimpleNamespace(
            Error=FakeError, connect=self.connect, pooling=True
        )
        self.pooling_at_connect: list[bool] = []

    def connect(self, connection_string: str, **kwargs: Any) -> FakeConnection:
        self.connects.append((connection_string, kwargs))
        self.pooling_at_connect.append(self.module.pooling)
        connection = FakeConnection(self)
        self.connections.append(connection)
        return connection


@pytest.fixture
def driver(monkeypatch: MonkeyPatch) -> FakeDriver:
    fake = FakeDriver()
    monkeypatch.setitem(sys.modules, "pyodbc", fake.module)
    return fake


def _answer(mapping: dict[str, Result | Exception]) -> Responder:
    """Answer by the first mapping key found in the statement."""

    def respond(sql: str) -> Result:
        for needle, result in mapping.items():
            if needle in sql:
                if isinstance(result, Exception):
                    raise result
                return result
        raise AssertionError(f"unexpected statement: {sql}")

    return respond


# ----------------------------------------------------------------------
# Connection string
# ----------------------------------------------------------------------


def test_parse_connection_string() -> None:
    settings = _parse_connection_string(
        f"fabric://client%40id:se%2Fcr%3Bet@{HOST}/sales%20wh?tenant_id=tenant-id"
    )

    assert settings == {
        "host": HOST,
        "port": 1433,
        "database": "sales wh",
        "client_id": "client@id",
        "secret": "se/cr;et",
        "tenant_id": "tenant-id",
        "auth": "token",
        "include_query_history": False,
        "driver": "ODBC Driver 18 for SQL Server",
        "login_timeout": None,
    }


def test_parse_connection_string_overrides() -> None:
    settings = _parse_connection_string(
        f"fabric://c:s@{HOST}:1444/db?tenant_id=t&auth=TOKEN"
        "&driver=ODBC%20Driver%2017%20for%20SQL%20Server&login_timeout=5"
    )

    assert settings["port"] == 1444
    assert settings["auth"] == "token"
    assert settings["driver"] == "ODBC Driver 17 for SQL Server"
    assert settings["login_timeout"] == 5


@pytest.mark.parametrize(
    ("url", "message"),
    [
        (f"mssql://c:s@{HOST}/db", "Not a Fabric"),
        ("fabric://c:s@/db", "missing the SQL endpoint host"),
        (f"fabric://c@{HOST}/db", "requires a service principal"),
        (f"fabric://{HOST}/db", "requires a service principal"),
        (f"fabric://c:s@{HOST}/", "warehouse or lakehouse name"),
        (f"fabric://c:s@{HOST}/db?auth=password", "Unsupported Fabric auth"),
        (f"fabric://c:s@{HOST}/db?auth=token", "requires tenant_id"),
        (f"fabric://c:s@{HOST}/db", "requires tenant_id"),
    ],
)
def test_parse_connection_string_rejects(url: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _parse_connection_string(url)


def test_odbc_string_for_service_principal() -> None:
    odbc = _odbc_connection_string(
        _parse_connection_string(
            f"fabric://client:se%7Dcr%3Bet@{HOST}/db?auth=service_principal"
        )
    )

    assert odbc == (
        "Driver={ODBC Driver 18 for SQL Server};"
        f"Server=tcp:{HOST},1433;"
        "Database={db};"
        "Encrypt=yes;"
        "TrustServerCertificate=no;"
        "Authentication=ActiveDirectoryServicePrincipal;"
        "UID={client};"
        # ``}`` doubled and the value braced, so ``;`` cannot end it early.
        "PWD={se}}cr;et};"
    )


def test_odbc_string_for_token_carries_no_credentials() -> None:
    odbc = _odbc_connection_string(
        _parse_connection_string(
            f"fabric://client:secret@{HOST}/db?auth=token&tenant_id=t"
        )
    )

    assert "Encrypt=yes" in odbc
    assert "TrustServerCertificate=no" in odbc
    assert "Authentication" not in odbc
    assert "UID" not in odbc
    assert "secret" not in odbc


# ----------------------------------------------------------------------
# auth=default: azure-identity's DefaultAzureCredential, no secret in the URL
# ----------------------------------------------------------------------


class FakeDefaultCredential:
    """Stands in for azure.identity.DefaultAzureCredential; records each call."""

    instances: list["FakeDefaultCredential"] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.requests: list[tuple[tuple[str, ...], dict[str, Any]]] = []
        FakeDefaultCredential.instances.append(self)

    # The token the next get_token call returns; a test may swap it.
    token = "user-token"

    def get_token(self, *scopes: str, **kwargs: Any) -> SimpleNamespace:
        self.requests.append((scopes, kwargs))
        return SimpleNamespace(token=FakeDefaultCredential.token)

    def close(self) -> None:
        pass


def _refuse_secret_credential(**_kwargs: Any) -> None:
    raise AssertionError("auth=default must not build a ClientSecretCredential")


@pytest.fixture
def default_credential(monkeypatch: MonkeyPatch) -> type[FakeDefaultCredential]:
    FakeDefaultCredential.instances = []
    monkeypatch.setattr(FakeDefaultCredential, "token", "user-token")
    module = SimpleNamespace(
        DefaultAzureCredential=FakeDefaultCredential,
        ClientSecretCredential=_refuse_secret_credential,
    )
    # The fabric extra may be absent: stand in for the ``azure`` package too.
    parent = SimpleNamespace(identity=module)
    monkeypatch.setitem(sys.modules, "azure", parent)
    monkeypatch.setitem(sys.modules, "azure.identity", module)
    return FakeDefaultCredential


@pytest.mark.parametrize(
    "url",
    [
        f"fabric://@{HOST}/sales_wh?auth=default",
        f"fabric://{HOST}/sales_wh?auth=DEFAULT",
    ],
)
def test_parse_default_auth_needs_no_service_principal(url: str) -> None:
    settings = _parse_connection_string(url)

    assert settings["auth"] == "default"
    assert settings["client_id"] == ""
    assert settings["secret"] == ""
    assert settings["tenant_id"] is None


@pytest.mark.parametrize(
    "url",
    [
        f"fabric://client:secret@{HOST}/db?auth=default",
        f"fabric://client@{HOST}/db?auth=default",
        f"fabric://:secret@{HOST}/db?auth=default",
    ],
)
def test_parse_default_auth_refuses_credentials_in_the_url(url: str) -> None:
    # A client id or secret next to auth=default is ambiguous: the identity
    # would come from the environment, not from what the URL names.
    with pytest.raises(ValueError, match="auth=default takes no client id or secret"):
        _parse_connection_string(url)


def test_odbc_string_for_default_carries_no_credentials() -> None:
    odbc = _odbc_connection_string(
        _parse_connection_string(f"fabric://{HOST}/db?auth=default")
    )

    assert "Authentication" not in odbc
    assert "UID" not in odbc
    assert "PWD" not in odbc


def test_default_auth_connects_with_the_ambient_identity_token(
    driver: FakeDriver, default_credential: type[FakeDefaultCredential]
) -> None:
    database = FabricDatabase(f"fabric://{HOST}/sales_wh?auth=default")

    database.execute("SELECT 1 AS value")

    (credential,) = default_credential.instances
    # A server must never open a browser to sign in.
    assert credential.kwargs == {"exclude_interactive_browser_credential": True}
    assert credential.requests == [(("https://database.windows.net/.default",), {})]
    (_odbc, kwargs) = driver.connects[0]
    assert kwargs["attrs_before"] == {1256: _token_struct("user-token")}


def test_token_modes_give_each_identity_its_own_odbc_string() -> None:
    # unixODBC keys its pool on the connection string alone, not on the access
    # token, and odbcinst.ini can turn pooling on whatever pyodbc asks. A
    # pooled session must therefore never match a connection meant for another
    # identity.
    def odbc(url: str) -> str:
        return _odbc_connection_string(_parse_connection_string(url))

    token_a = odbc(f"fabric://client-a:secret-1@{HOST}/db?tenant_id=tenant-1")
    identities = [
        token_a,
        odbc(f"fabric://client-b:secret-1@{HOST}/db?tenant_id=tenant-1"),
        odbc(f"fabric://client-a:secret-1@{HOST}/db?tenant_id=tenant-2"),
        odbc(f"fabric://{HOST}/db?auth=default"),
    ]

    assert len(set(identities)) == len(identities)
    for string in identities:
        # A hashed application name: neither the client nor the tenant shows.
        assert re.search(r"APP=\{auto-ontology/(token|default)/[0-9a-f]{16}\};", string)
        assert not re.search(r"client-|tenant-|secret-", string)
    # The same identity keeps one string, so pooling still reuses its sessions,
    # and a new secret for the same principal does not change it.
    assert odbc(f"fabric://client-a:secret-2@{HOST}/db?tenant_id=tenant-1") == token_a


OID_1 = "11111111-1111-1111-1111-111111111111"
OID_2 = "22222222-2222-2222-2222-222222222222"
TID_1 = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
TID_2 = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"


def _entra_token(**claims: str) -> str:
    """An unsigned JWT with *claims*: the connector reads claims, never verifies."""

    def part(data: dict[str, str]) -> str:
        raw = json.dumps(data).encode()
        return base64.urlsafe_b64encode(raw).decode().rstrip("=")

    return f"{part({'alg': 'none'})}.{part(claims)}.signature"


def _open_default_connection(token: str, driver: FakeDriver) -> str:
    FakeDefaultCredential.token = token
    FabricDatabase(f"fabric://{HOST}/sales_wh?auth=default").execute(
        "SELECT 1 AS value"
    )
    return driver.connects[-1][0]


def test_default_auth_keys_the_pool_on_the_principal_the_token_names(
    driver: FakeDriver, default_credential: type[FakeDefaultCredential]
) -> None:
    # DefaultAzureCredential can resolve to another account later in the same
    # process (a source appears or goes away), so the pool key must follow the
    # principal actually signed in, not only the configuration.
    first = _open_default_connection(_entra_token(oid=OID_1, tid=TID_1), driver)
    # A renewed token for the same account: other claims differ, key does not.
    renewed = _open_default_connection(
        _entra_token(oid=OID_1.upper(), tid=TID_1, exp="1767225600"), driver
    )
    other = _open_default_connection(_entra_token(oid=OID_2, tid=TID_1), driver)
    other_tenant = _open_default_connection(_entra_token(oid=OID_1, tid=TID_2), driver)

    assert first == renewed
    assert len({first, other, other_tenant}) == 3
    assert not re.search(r"1111|2222|aaaa|bbbb", first + other + other_tenant)


@pytest.mark.parametrize(
    "token",
    [
        "not-a-jwt",
        # Two segments, not a JWT.
        _entra_token(oid=OID_1, tid=TID_1).rsplit(".", 1)[0],
        # A character outside base64url in the payload.
        _entra_token(oid=OID_1, tid=TID_1).replace(".", ".*", 1),
        _entra_token(tid=TID_1),
        _entra_token(oid="not-a-guid", tid=TID_1),
        _entra_token(oid=OID_1, tid=TID_1).split(".")[0] + ".W10.signature",
    ],
)
def test_default_auth_never_shares_a_session_it_cannot_attribute(
    driver: FakeDriver, default_credential: type[FakeDefaultCredential], token: str
) -> None:
    # A token without readable GUID oid and tid claims gets a key of its own,
    # so its session is never handed to another connection, even the same token.
    first = _open_default_connection(token, driver)
    second = _open_default_connection(token, driver)

    assert first != second


@pytest.mark.parametrize(
    "url",
    [
        f"fabric://{HOST}/sales_wh?auth=default",
        f"fabric://c:s@{HOST}/sales_wh?tenant_id=t",
        f"fabric://c:s@{HOST}/sales_wh?auth=service_principal",
    ],
)
def test_pyodbc_is_not_asked_to_pool_before_the_first_connection(
    driver: FakeDriver, monkeypatch: MonkeyPatch, url: str
) -> None:
    # A second layer under the per-identity connection string: pyodbc's own
    # default would ask the driver manager to pool (unixODBC 2.3.12+ honours it).
    # It cannot turn off pooling that odbcinst.ini enables.
    module = SimpleNamespace(
        DefaultAzureCredential=FakeDefaultCredential,
        ClientSecretCredential=FakeDefaultCredential,
    )
    monkeypatch.setitem(sys.modules, "azure", SimpleNamespace(identity=module))
    monkeypatch.setitem(sys.modules, "azure.identity", module)

    FabricDatabase(url).execute("SELECT 1 AS value")

    assert driver.pooling_at_connect == [False]


def test_default_auth_refuses_a_tenant_in_the_url() -> None:
    # A managed identity cannot honour a tenant, so a tenant in the URL could
    # be silently ignored; the environment names it instead.
    with pytest.raises(ValueError, match="auth=default takes no tenant_id"):
        _parse_connection_string(f"fabric://{HOST}/db?auth=default&tenant_id=t-1")


def test_unsupported_auth_is_not_echoed() -> None:
    with pytest.raises(ValueError, match="Unsupported Fabric auth") as raised:
        _parse_connection_string(f"fabric://c:s@{HOST}/db?auth=pasted-secret")

    assert "pasted-secret" not in str(raised.value)


def test_build_connection_string() -> None:
    url = build_connection_string(
        {
            "type": "fabric",
            "host": f"tcp:{HOST},1433",
            "user": "client@id",
            "password": "se/cret",
            "database": "sales wh",
            "tenant_id": "tenant-id",
        }
    )

    assert url == (
        f"fabric://client%40id:se%2Fcret@{HOST}:1433/sales%20wh?auth=token&tenant_id=tenant-id"
    )
    settings = _parse_connection_string(url)
    assert (settings["client_id"], settings["secret"]) == ("client@id", "se/cret")
    assert settings["auth"] == "token"


@pytest.mark.parametrize(
    ("host", "port", "expected_port"),
    [
        (f"tcp:{HOST},1444", None, "1444"),
        (f"tcp:{HOST},1444", "1500", "1500"),
        (f"tcp:{HOST}", None, "1433"),
    ],
)
def test_build_connection_string_keeps_a_pasted_comma_port(
    host: str, port: str | None, expected_port: str
) -> None:
    """``tcp:host,port`` keeps its port, and an explicit port field still wins."""
    connection = {
        "type": "fabric",
        "host": host,
        "user": "c",
        "password": "s",
        "database": "db",
        "token_auth": False,
    }
    if port:
        connection["port"] = port

    assert build_connection_string(connection) == (
        f"fabric://c:s@{HOST}:{expected_port}/db?auth=service_principal"
    )


def test_build_connection_string_strips_a_pasted_url() -> None:
    url = build_connection_string(
        {
            "type": "fabric",
            "host": f"https://{HOST}/",
            "user": "c",
            "password": "s",
            "database": "db",
            "token_auth": False,
        }
    )

    assert url == f"fabric://c:s@{HOST}:1433/db?auth=service_principal"


def test_build_connection_string_strips_a_pasted_url_with_port() -> None:
    """A pasted endpoint with an embedded port must not double up with ours.

    ``https://<host>:1433/`` -- the literal shape in the portal's SQL
    connection string -- previously left the port glued to the host, so
    appending the default produced an unparseable ``host:1433:1433``.
    """
    url = build_connection_string(
        {
            "type": "fabric",
            "host": f"https://{HOST}:1433/",
            "user": "c",
            "password": "s",
            "database": "db",
            "token_auth": False,
        }
    )

    assert url == f"fabric://c:s@{HOST}:1433/db?auth=service_principal"
    settings = _parse_connection_string(url)
    assert settings["host"] == HOST
    assert settings["port"] == 1433


def test_build_connection_string_strips_a_pasted_url_with_port_and_path() -> None:
    """A non-default embedded port is kept, and a trailing path is dropped."""
    url = build_connection_string(
        {
            "type": "fabric",
            "host": f"https://{HOST}:1444/some/path",
            "user": "c",
            "password": "s",
            "database": "db",
            "token_auth": False,
        }
    )

    assert url == f"fabric://c:s@{HOST}:1444/db?auth=service_principal"


@pytest.mark.parametrize("flag", [True, "true", "1"])
def test_build_connection_string_token_auth(flag: object) -> None:
    url = build_connection_string(
        {
            "type": "fabric",
            "host": HOST,
            "user": "c",
            "password": "s",
            "database": "db",
            "tenant_id": "t",
            "token_auth": flag,
        }
    )

    assert parse_qs(urlparse(url).query) == {"auth": ["token"], "tenant_id": ["t"]}


@pytest.mark.parametrize(
    "endpoint",
    [
        {"port": "1433/db?include_query_history=true&tenant_id=t#"},
        {"port": "1433?include_query_history=true"},
        {"port": "1433#ignored"},
        {"port": "1433;Encrypt=no"},
        {"port": "1433%2fdb"},
        {"port": "not-a-port"},
        {"port": "١٤٣٣"},
        {"port": 0},
        {"port": -1},
        {"port": 65536},
        {"port": True},
        {"host": f"{HOST}?include_query_history=true"},
        {"host": f"{HOST}#ignored"},
        {"host": f"{HOST}@other.example"},
        {"host": f"{HOST};Encrypt=no"},
        {"host": f"https://{HOST}/db?include_query_history=true"},
        {"host": f"tcp:{HOST},invalid"},
        {"host": f"tcp:{HOST},65536", "port": 1433},
        {"host": f"{HOST}:invalid"},
        {"host": "bad host.example"},
        {"host": "bad\nhost.example"},
        {"host": "-bad.example"},
        {"host": "bad..example"},
        {"host": "https:///missing-host"},
    ],
)
def test_fabric_endpoint_rejects_invalid_hosts_ports_and_option_injection(
    endpoint: dict[str, object],
) -> None:
    with pytest.raises(ValueError, match="Fabric (host|port)"):
        build_connection_string(
            {
                "type": "fabric",
                "host": HOST,
                "user": "c",
                "password": "s",
                "database": "db",
                "tenant_id": "t",
                "include_query_history": False,
                **endpoint,
            }
        )


@pytest.mark.parametrize("port", [1, 65535, "01433", " 1433 ", None, ""])
@pytest.mark.parametrize("history", [False, True])
def test_fabric_endpoint_preserves_explicit_options(
    port: object, history: bool
) -> None:
    settings = _parse_connection_string(
        build_connection_string(
            {
                "type": "fabric",
                "host": HOST,
                "port": port,
                "user": "c",
                "password": "s",
                "database": "db?include_query_history=true",
                "tenant_id": "t",
                "include_query_history": history,
            }
        )
    )
    assert settings["host"] == HOST
    assert settings["port"] == int(port or 1433)
    assert settings["database"] == "db?include_query_history=true"
    assert settings["include_query_history"] is history


@pytest.mark.parametrize("flags", [{}, {"token_auth": True}])
def test_build_connection_string_token_auth_needs_a_tenant(
    flags: dict[str, Any],
) -> None:
    with pytest.raises(ValueError, match="tenant_id"):
        build_connection_string(
            {
                "type": "fabric",
                "host": HOST,
                "user": "c",
                "password": "s",
                "database": "db",
                **flags,
            }
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"auth": "default"},
        {"tenant_id": "t&auth=default"},
        {"database": "db?auth=default"},
    ],
)
def test_structured_connection_cannot_choose_the_ambient_identity(
    overrides: dict[str, Any],
) -> None:
    # auth=default lends the runtime's own Azure identity. Only the operator's
    # CONNECTION_STRINGS may choose it, never a connection added through the API.
    connection = {
        "type": "fabric",
        "host": HOST,
        "user": "c",
        "password": "s",
        "database": "db",
        "tenant_id": "t",
        **overrides,
    }
    url = build_connection_string(connection)

    settings = _parse_connection_string(url)
    assert settings["auth"] == "token"
    assert parse_qs(urlparse(url).query)["auth"] == ["token"]
    # Smuggled text stays inside its own field.
    assert settings["tenant_id"] == connection["tenant_id"]
    assert settings["database"] == connection["database"]


@pytest.mark.parametrize("missing", ["user", "password"])
def test_structured_connection_still_requires_a_service_principal(missing: str) -> None:
    connection = {
        "type": "fabric",
        "host": HOST,
        "user": "c",
        "password": "s",
        "database": "db",
        "tenant_id": "t",
    }
    del connection[missing]

    with pytest.raises(ValueError, match=missing):
        build_connection_string(connection)


# ----------------------------------------------------------------------
# Registry and dialect
# ----------------------------------------------------------------------


def test_registry_entry() -> None:
    assert CONNECTOR_REGISTRY["fabric"] is FabricDatabase


def test_create_connector_is_lazy_and_takes_schemas(driver: FakeDriver) -> None:
    database = create_connector(URL, schemas=["Sales"])

    assert isinstance(database, FabricDatabase)
    assert database.database_name == "sales_wh"
    # Building every configured connector at startup must not dial Fabric.
    assert driver.connects == []


def test_dialect_is_fabric_when_sqlglot_has_it() -> None:
    assert _resolve_dialect(DIALECTS) == "fabric"
    assert FabricDatabase.dialect.fget(None) == "fabric"  # type: ignore[attr-defined]


def test_dialect_falls_back_to_tsql() -> None:
    assert _resolve_dialect(["TSQL", "Postgres"]) == "tsql"


def test_qualify_quotes_for_tsql(driver: FakeDriver) -> None:
    assert FabricDatabase(URL).qualify("dbo", "order") == "[dbo].[order]"


# ----------------------------------------------------------------------
# Execution
# ----------------------------------------------------------------------


def test_execute_returns_a_dataframe(driver: FakeDriver) -> None:
    database = FabricDatabase(URL)

    frame = database.execute("SELECT ? AS value", [1])

    assert frame.to_dict(orient="records") == [{"value": 1}]
    assert driver.executed == [("SELECT ? AS value", [1], 0)]
    odbc, kwargs = driver.connects[0]
    assert "Authentication=ActiveDirectoryServicePrincipal" in odbc
    assert kwargs == {"autocommit": True, "timeout": 30}


def test_execute_reuses_one_connection(driver: FakeDriver) -> None:
    database = FabricDatabase(URL)

    database.execute("SELECT 1 AS value")
    database.execute("SELECT 2 AS value")
    database.close()

    assert len(driver.connects) == 1
    assert driver.connections[0].closed


def test_timeout_applies_to_one_statement_only(driver: FakeDriver) -> None:
    database = FabricDatabase(URL)

    database.execute("SELECT 1 AS value", timeout_s=2.5)
    database.execute("SELECT 1 AS value")

    assert [timeout for _, _, timeout in driver.executed] == [3, 0]
    assert driver.connections[0].timeout == 0


def test_driver_timeout_maps_to_statement_timeout(driver: FakeDriver) -> None:
    driver.respond = _answer(
        {
            "SELECT": FakeError(
                "HYT00", "[Microsoft][ODBC Driver 18] Query timeout expired"
            )
        }
    )
    database = FabricDatabase(URL)

    with pytest.raises(StatementTimeout) as caught:
        database.execute("SELECT 1 AS value", timeout_s=5)

    assert caught.value.timeout_s == 5
    assert isinstance(caught.value.__cause__, FakeError)


def test_driver_timeout_without_a_cap_is_not_relabelled(driver: FakeDriver) -> None:
    driver.respond = _answer({"SELECT": FakeError("HYT00", "Query timeout expired")})

    with pytest.raises(FakeError):
        FabricDatabase(URL).execute("SELECT 1 AS value")


def test_login_timeout_is_not_a_statement_timeout(
    driver: FakeDriver, monkeypatch: MonkeyPatch
) -> None:
    # The real driver reports a login that timed out with the same HYT00.
    def connect(_connection_string: str, **_kwargs: Any) -> FakeConnection:
        raise FakeError("HYT00", "[Microsoft] Login timeout expired")

    monkeypatch.setattr(driver.module, "connect", connect)

    with pytest.raises(FakeError, match="Login timeout"):
        FabricDatabase(URL).execute("SELECT 1 AS value", timeout_s=5)


def test_other_driver_errors_propagate(driver: FakeDriver) -> None:
    driver.respond = _answer({"SELECT": FakeError("42S02", "Invalid object name 'x'")})

    with pytest.raises(FakeError, match="Invalid object name"):
        FabricDatabase(URL).execute("SELECT * FROM x", timeout_s=5)


def test_dropped_connection_is_reopened_once(driver: FakeDriver) -> None:
    failures = [FakeError("08S01", "Communication link failure")]

    def respond(_sql: str) -> Result:
        if failures:
            raise failures.pop()
        return ["value"], [(1,)]

    driver.respond = respond
    database = FabricDatabase(URL)

    assert database.execute("SELECT 1 AS value").iloc[0]["value"] == 1
    assert len(driver.connects) == 2
    assert driver.connections[0].closed


def test_microsoft_driver_connectivity_errors_are_infrastructure() -> None:
    assert is_infrastructure_error(
        "('08S01', '[Microsoft][ODBC Driver 18 for SQL Server]Communication link "
        "failure (0) (SQLExecDirectW)')"
    )
    assert is_infrastructure_error("('HYT00', '[Microsoft] Login timeout expired')")
    assert not is_infrastructure_error("('HYT00', '[Microsoft] Query timeout expired')")


def test_missing_driver_names_the_extra(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pyodbc", None)

    with pytest.raises(ImportError, match="uv sync --extra fabric"):
        FabricDatabase(URL).execute("SELECT 1")


# ----------------------------------------------------------------------
# Read-only guard
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "sql",
    [
        "INSERT INTO dbo.t VALUES (1)",
        "UPDATE dbo.t SET a = 1",
        "DELETE FROM dbo.t",
        "MERGE INTO dbo.t USING dbo.s ON t.a = s.a WHEN MATCHED THEN DELETE;",
        "DROP TABLE dbo.t",
        "CREATE TABLE dbo.t (a INT)",
        "ALTER TABLE dbo.t ADD b INT",
        "TRUNCATE TABLE dbo.t",
        "SELECT a INTO dbo.copy FROM dbo.t",
        "WITH x AS (SELECT 1 AS a) INSERT INTO dbo.t SELECT a FROM x",
        "EXEC sp_who",
        "SELECT 1; DROP TABLE dbo.t",
        "SET NOCOUNT ON",
        "DECLARE @x INT",
        "SELECT * FROM OPENROWSET(BULK 'x') AS r",
        "",
        "   ",
    ],
)
def test_non_read_statements_are_refused_before_sending(
    driver: FakeDriver, sql: str
) -> None:
    with pytest.raises(ReadOnlyViolation):
        FabricDatabase(URL).execute(sql)

    assert driver.connects == []
    assert driver.executed == []


def test_read_only_violation_is_not_infrastructure() -> None:
    with pytest.raises(ReadOnlyViolation) as caught:
        prepare_read_only("DROP TABLE dbo.t")

    assert not is_infrastructure_error(caught.value, "DROP TABLE dbo.t")


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT TOP 5 [a] FROM [dbo].[t]",
        "WITH x AS (SELECT 1 AS a) SELECT a FROM x",
        "SELECT 1 AS a UNION ALL SELECT 2",
        "SELECT a FROM t ORDER BY a OFFSET 0 ROWS FETCH NEXT 5 ROWS ONLY",
        "SELECT 'insert into t' AS note",
        "SELECT 1;",
    ],
)
def test_read_queries_are_sent_unchanged(sql: str) -> None:
    assert prepare_read_only(sql) == sql


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT a FROM t LIMIT 1",
        "SELECT a AS limit FROM t LIMIT 1",
        "SELECT a FROM t limit 1",
        "SELECT a FROM t LIMIT 0 OFFSET 2",
        "SELECT a FROM t WHERE b = ? LIMIT ?",
        "SELECT * FROM (SELECT a FROM t LIMIT 3) AS x",
        "WITH c AS (SELECT a FROM t LIMIT 3) SELECT * FROM c",
        "SELECT TOP (?) a FROM (SELECT a FROM t LIMIT 5) AS x",
        "SELECT a FROM t UNION ALL SELECT a FROM u LIMIT 5",
        "SELECT 1 AS a UNION ALL (SELECT 2) ORDER BY a LIMIT 1 OFFSET 1",
    ],
)
def test_limit_is_refused_before_connecting(driver: FakeDriver, sql: str) -> None:
    with pytest.raises(
        ReadOnlyViolation, match="does not support LIMIT; use SELECT TOP"
    ) as caught:
        FabricDatabase(URL).execute(sql)
    assert not is_infrastructure_error(caught.value, sql)
    assert driver.connects == []
    assert driver.executed == []


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT TOP 1 'LIMIT 5' AS note",
        "SELECT TOP 1 [LIMIT] FROM [dbo].[t]",
        'SELECT TOP 1 "LIMIT" FROM "dbo"."t"',
        "SELECT 1 AS limit",
        "SELECT TOP 1 a AS limit FROM t",
        "SELECT TOP 1 limit FROM t",
        "SELECT TOP 1 a FROM limit",
        "SELECT TOP 1 a FROM t -- LIMIT 5",
        "SELECT TOP 1 a FROM t /* LIMIT 5 */",
        "SELECT TOP 1 a FROM t UNION ALL SELECT TOP 2 a FROM u",
        "SELECT a FROM t ORDER BY a OFFSET 2 ROWS FETCH NEXT 5 ROWS ONLY",
    ],
)
def test_native_limits_and_quoted_limit_text_are_sent_unchanged(
    driver: FakeDriver, sql: str
) -> None:
    FabricDatabase(URL).execute(sql)
    assert driver.executed == [(sql, None, 0)]


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT TOP (?) a FROM dbo.t WHERE b = ?",
        "SELECT * FROM (SELECT TOP (?) a FROM t WHERE b = ?) AS x",
    ],
)
def test_native_parameterized_top_is_sent_unchanged(
    driver: FakeDriver, sql: str
) -> None:
    """``TOP (?)`` needs no rewrite, so its placeholders are already in order."""
    FabricDatabase(URL).execute(sql, parameters=[5, "x"])

    assert driver.executed == [(sql, [5, "x"], 0)]


# ----------------------------------------------------------------------
# Metadata
# ----------------------------------------------------------------------


def test_get_tables_shape_and_system_schemas(driver: FakeDriver) -> None:
    driver.respond = _answer(
        {
            "INFORMATION_SCHEMA.TABLES": (
                ["table_schema", "table_name", "table_type"],
                [("dbo", "orders", "base table"), ("sales", "v_orders", "view")],
            )
        }
    )

    frame = FabricDatabase(URL).get_tables()

    assert list(frame.columns) == ["table_schema", "table_name", "table_type"]
    assert frame.to_dict(orient="records")[1] == {
        "table_schema": "sales",
        "table_name": "v_orders",
        "table_type": "view",
    }
    sql = driver.executed[0][0]
    for schema in ("'sys'", "'INFORMATION_SCHEMA'", "'queryinsights'"):
        assert schema in sql


SCHEMA_LIST = "SELECT name FROM sys.schemas"


def _tables_in(*schemas: str) -> Responder:
    """Answer the schema list and one table per schema, named after its schema."""
    return _answer(
        {
            SCHEMA_LIST: (["name"], [(schema,) for schema in schemas]),
            "INFORMATION_SCHEMA.TABLES": (
                ["table_schema", "table_name", "table_type"],
                [(schema, f"t_{schema}", "base table") for schema in schemas],
            ),
        }
    )


def test_schema_allowlist_falls_back_to_case_insensitive(driver: FakeDriver) -> None:
    driver.respond = _tables_in("dbo", "Sales")

    frame = FabricDatabase(URL, schemas=["sales"]).get_tables()

    assert frame["table_schema"].tolist() == ["Sales"]
    assert frame["table_name"].tolist() == ["t_Sales"]


def test_schema_allowlist_exact_name_excludes_case_variants(
    driver: FakeDriver,
) -> None:
    """``Sales`` and ``sales`` are distinct schemas under a case-sensitive collation."""
    driver.respond = _tables_in("dbo", "Sales", "sales")

    assert FabricDatabase(URL, schemas=["Sales"]).get_tables()[
        "table_schema"
    ].tolist() == ["Sales"]
    assert FabricDatabase(URL, schemas=["sales"]).get_tables()[
        "table_schema"
    ].tolist() == ["sales"]


def test_schema_allowlist_resolves_against_every_schema_not_one_read(
    driver: FakeDriver,
) -> None:
    """A read holding only ``sales`` rows must not satisfy an allowlist of ``Sales``."""
    driver.respond = _answer(
        {
            SCHEMA_LIST: (["name"], [("Sales",), ("sales",)]),
            "sys.views": (
                ["table_schema", "table_name", "view_definition"],
                [("sales", "v", "CREATE VIEW sales.v AS SELECT 1 AS a")],
            ),
        }
    )

    assert FabricDatabase(URL, schemas=["Sales"]).get_views().empty


def test_get_columns_reports_boolean_nullability(driver: FakeDriver) -> None:
    driver.respond = _answer(
        {
            "INFORMATION_SCHEMA.COLUMNS": (
                [
                    "table_schema",
                    "table_name",
                    "column_name",
                    "data_type",
                    "is_nullable",
                    "ordinal_position",
                ],
                [
                    ("dbo", "orders", "id", "int", False, 1),
                    ("dbo", "orders", "note", "varchar", True, 2),
                ],
            )
        }
    )

    frame = FabricDatabase(URL).get_columns()

    assert list(frame.columns) == [
        "table_schema",
        "table_name",
        "column_name",
        "data_type",
        "is_nullable",
        "ordinal_position",
    ]
    assert frame["is_nullable"].tolist() == [False, True]
    assert all(isinstance(v, bool) for v in frame["is_nullable"])


def test_get_views_shape(driver: FakeDriver) -> None:
    driver.respond = _answer(
        {
            "sys.views": (
                ["table_schema", "table_name", "view_definition"],
                [("dbo", "v", "CREATE VIEW dbo.v AS SELECT 1 AS a")],
            )
        }
    )

    frame = FabricDatabase(URL).get_views()

    assert list(frame.columns) == ["table_schema", "table_name", "view_definition"]
    assert len(frame) == 1


def test_get_pks_and_fks_shapes(driver: FakeDriver) -> None:
    driver.respond = _answer(
        {
            "sys.key_constraints": (
                ["table_schema", "table_name", "column_name", "ordinal_position"],
                [("dbo", "orders", "id", 1)],
            ),
            "sys.foreign_keys": (
                [
                    "table_schema",
                    "table_name",
                    "column_name",
                    "referenced_schema",
                    "referenced_table",
                    "referenced_column",
                    "constraint_name",
                ],
                [("dbo", "lines", "order_id", "dbo", "orders", "id", "fk_lines")],
            ),
        }
    )
    database = FabricDatabase(URL)

    pks = database.get_pks()
    fks = database.get_fks()

    assert pks.to_dict(orient="records") == [
        {
            "table_schema": "dbo",
            "table_name": "orders",
            "column_name": "id",
            "ordinal_position": 1,
        }
    ]
    assert fks.iloc[0]["referenced_table"] == "orders"
    assert fks.iloc[0]["constraint_name"] == "fk_lines"
    assert list(fks.columns) == [
        "table_schema",
        "table_name",
        "column_name",
        "referenced_schema",
        "referenced_table",
        "referenced_column",
        "constraint_name",
    ]


@pytest.mark.parametrize(
    "outcome",
    [([], []), FakeError("42S02", "Invalid object name 'sys.key_constraints'")],
    ids=["no-constraints", "unsupported"],
)
def test_pks_and_fks_are_empty_frames_where_unsupported(
    driver: FakeDriver, outcome: Result | Exception
) -> None:
    driver.respond = _answer(
        {"sys.key_constraints": outcome, "sys.foreign_keys": outcome}
    )
    database = FabricDatabase(URL)

    pks = database.get_pks()
    fks = database.get_fks()

    assert pks.empty and list(pks.columns) == [
        "table_schema",
        "table_name",
        "column_name",
        "ordinal_position",
    ]
    assert fks.empty and len(fks.columns) == 7


@pytest.mark.parametrize(
    "error",
    [
        FakeError("08S01", "[Microsoft][ODBC Driver 18]Communication link failure"),
        FakeError("HYT00", "[Microsoft] Login timeout expired"),
    ],
    ids=["transport-failure", "login-timeout"],
)
def test_pks_and_fks_raise_on_transport_failures(
    driver: FakeDriver, error: FakeError
) -> None:
    """A transport failure or login timeout is not "unsupported"; it must raise.

    Swallowing it into an empty frame would make ingestion report a catalog
    with no keys instead of surfacing that the endpoint could not be reached.
    """
    driver.respond = _answer({"sys.key_constraints": error, "sys.foreign_keys": error})
    database = FabricDatabase(URL)

    with pytest.raises(FakeError):
        database.get_pks()
    with pytest.raises(FakeError):
        database.get_fks()


def test_pks_raises_when_the_reconnect_retry_still_fails(driver: FakeDriver) -> None:
    """A dropped connection that still fails after :meth:`execute`'s one retry.

    ``_optional_read`` must not add a second layer of swallowing on top of
    ``execute``'s own reconnect-and-retry; once that has already given up, the
    error is exactly as real as any other read's.
    """

    def respond(sql: str) -> Result:
        if "sys.key_constraints" in sql:
            raise FakeError("08S01", "Communication link failure")
        raise AssertionError(f"unexpected statement: {sql}")

    driver.respond = respond
    database = FabricDatabase(URL)

    with pytest.raises(FakeError, match="Communication link failure"):
        database.get_pks()
    # Reconnected once (per execute()'s own retry) and gave up, not swallowed.
    assert len(driver.connects) == 2


@pytest.mark.parametrize(
    "option", ["", "&include_query_history=false", "&include_query_history=0"]
)
def test_get_queries_does_not_connect_without_opt_in(
    driver: FakeDriver, option: str
) -> None:
    frame = FabricDatabase(URL + option).get_queries()

    assert frame.empty and list(frame.columns) == ["end_time", "query_text"]
    assert driver.connects == []
    assert driver.executed == []


@pytest.mark.parametrize("flag", [True, "true", "1", "yes", False, "false", "0", None])
def test_query_history_setting_round_trips_from_structured_connection(
    flag: object,
) -> None:
    url = build_connection_string(
        {
            "type": "fabric",
            "host": HOST,
            "user": "c",
            "password": "s",
            "database": "db",
            "tenant_id": "t",
            "include_query_history": flag,
        }
    )
    assert _parse_connection_string(url)["include_query_history"] is (
        flag in (True, "true", "1", "yes")
    )


def test_get_queries_reads_query_insights(driver: FakeDriver) -> None:
    driver.respond = _answer(
        {
            "queryinsights.exec_requests_history": (
                ["end_time", "query_text"],
                [(pd.Timestamp("2026-01-01T00:00:00"), "SELECT 1")],
            )
        }
    )

    frame = FabricDatabase(URL + "&include_query_history=true").get_queries(hours=6)

    assert list(frame.columns) == ["end_time", "query_text"]
    assert frame.iloc[0]["query_text"] == "SELECT 1"
    assert "DATEADD(hour, -6," in driver.executed[0][0]


def test_get_queries_is_empty_without_query_insights(
    driver: FakeDriver, caplog: LogCaptureFixture
) -> None:
    driver.respond = _answer(
        {"queryinsights": FakeError("42S02", "Invalid object name 'queryinsights'")}
    )

    with caplog.at_level(logging.INFO, logger="auto_ontology.connectors.fabric"):
        frame = FabricDatabase(URL + "&include_query_history=true").get_queries()

    assert frame.empty and list(frame.columns) == ["end_time", "query_text"]
    assert "queryinsights.exec_requests_history" in caplog.text


QUERY_INSIGHTS_DENIED = FakeError(
    "42000",
    "[42000] [Microsoft][ODBC Driver 18 for SQL Server][SQL Server]The SELECT "
    "permission was denied on the object 'exec_requests_history', database "
    "'sales_wh', schema 'queryinsights'. (229) (SQLExecDirectW)",
)


@pytest.mark.parametrize(
    "error",
    [
        QUERY_INSIGHTS_DENIED,
        FakeError(
            "42000",
            "[SQL Server]The SELECT permission was denied on the column "
            "'command' of the object 'exec_requests_history'. (230)",
        ),
        FakeError("42501", "permission denied"),
    ],
    ids=["msg-229", "msg-230", "sqlstate-42501"],
)
def test_get_queries_skips_an_unreadable_query_insights(
    driver: FakeDriver, caplog: LogCaptureFixture, error: FakeError
) -> None:
    """A Viewer cannot read Query Insights; that must not fail the whole ingest."""
    driver.respond = _answer({"queryinsights": error})
    database = FabricDatabase(URL + "&include_query_history=true")

    with caplog.at_level(logging.DEBUG, logger="auto_ontology.connectors.fabric"):
        first = database.get_queries()
        second = database.get_queries()

    assert first.empty and list(first.columns) == ["end_time", "query_text"]
    assert second.empty
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "no permission to read" in warnings[0].getMessage()


@pytest.mark.parametrize(
    "error",
    [
        FakeError("28000", "[SQL Server]Login failed for user '<token-identified>'"),
        FakeError("08S01", "[Microsoft][ODBC Driver 18]Communication link failure"),
        FakeError("HYT00", "[Microsoft] Login timeout expired"),
        FakeError("42000", "[SQL Server]Incorrect syntax near 'FROM'. (102)"),
    ],
    ids=["login-failed", "transport-failure", "login-timeout", "other-42000"],
)
def test_get_queries_still_raises_auth_and_transport_failures(
    driver: FakeDriver, error: FakeError
) -> None:
    driver.respond = _answer({"queryinsights": error})

    with pytest.raises(FakeError):
        FabricDatabase(URL + "&include_query_history=true").get_queries()


def test_permission_denied_on_keys_is_not_swallowed(driver: FakeDriver) -> None:
    """An empty PK/FK frame erases stored keys, so a denial there must raise."""
    driver.respond = _answer(
        {
            "sys.key_constraints": QUERY_INSIGHTS_DENIED,
            "sys.foreign_keys": QUERY_INSIGHTS_DENIED,
        }
    )
    database = FabricDatabase(URL)

    with pytest.raises(FakeError):
        database.get_pks()
    with pytest.raises(FakeError):
        database.get_fks()


def test_metadata_errors_other_than_constraints_propagate(driver: FakeDriver) -> None:
    driver.respond = _answer({"INFORMATION_SCHEMA": FakeError("28000", "Login failed")})

    with pytest.raises(FakeError):
        FabricDatabase(URL).get_tables()


def test_get_schemas(driver: FakeDriver) -> None:
    driver.respond = _answer({"sys.schemas": (["name"], [("dbo",), ("sales",)])})

    assert FabricDatabase(URL).get_schemas() == ["dbo", "sales"]


# ----------------------------------------------------------------------
# Token authentication
# ----------------------------------------------------------------------


def test_token_struct_layout() -> None:
    packed = _token_struct("abc")

    assert struct.unpack("<I", packed[:4])[0] == 6
    assert packed[4:].decode("utf-16-le") == "abc"


@pytest.mark.parametrize("auth", ["", "&auth=token"])
def test_token_auth_passes_the_token_before_connecting(
    driver: FakeDriver, monkeypatch: MonkeyPatch, auth: str
) -> None:
    credentials: list[dict[str, str]] = []
    scopes: list[str] = []

    class Credential:
        def __init__(self, **kwargs: str) -> None:
            credentials.append(kwargs)

        def get_token(self, scope: str) -> SimpleNamespace:
            scopes.append(scope)
            return SimpleNamespace(token="tok")

    identity = SimpleNamespace(ClientSecretCredential=Credential)
    monkeypatch.setitem(sys.modules, "azure", SimpleNamespace(identity=identity))
    monkeypatch.setitem(sys.modules, "azure.identity", identity)

    FabricDatabase(f"fabric://client:secret@{HOST}/db?tenant_id=tenant{auth}").execute(
        "SELECT 1 AS value"
    )

    odbc, kwargs = driver.connects[0]
    assert "UID" not in odbc and "secret" not in odbc
    assert kwargs["attrs_before"] == {SQL_COPT_SS_ACCESS_TOKEN: _token_struct("tok")}
    assert credentials == [
        {"tenant_id": "tenant", "client_id": "client", "client_secret": "secret"}
    ]
    assert scopes == [TOKEN_SCOPE]


# ----------------------------------------------------------------------
# Live endpoint
# ----------------------------------------------------------------------


def test_live_fabric_connector_end_to_end() -> None:
    url = os.environ.get("AUTO_ONTOLOGY_FABRIC_TEST_URL")
    if not url:
        pytest.skip("Set AUTO_ONTOLOGY_FABRIC_TEST_URL to run the live Fabric test")
    if not url.lower().startswith("fabric://"):
        pytest.fail("AUTO_ONTOLOGY_FABRIC_TEST_URL must use the fabric:// scheme")
    # Asked for explicitly, so a missing driver is a failure, not a skip.
    try:
        import pyodbc  # noqa: F401
    except ImportError as exc:
        pytest.fail(
            f"AUTO_ONTOLOGY_FABRIC_TEST_URL is set but pyodbc cannot load ({exc}); "
            "run `uv sync --extra fabric` and install ODBC Driver 18 for SQL Server"
        )

    database = create_connector(url)
    try:
        assert isinstance(database, FabricDatabase)
        database.ping()
        assert database.execute("SELECT 1 AS value").iloc[0]["value"] == 1
        assert database.execute("SELECT ? AS value", ["x"]).iloc[0]["value"] == "x"

        tables = database.get_tables()
        assert set(tables.columns) == {"table_schema", "table_name", "table_type"}
        columns = database.get_columns()
        # The catalog validator's contract: every listed relation, by schema
        # and name, has columns.
        listed = set(zip(tables["table_schema"], tables["table_name"]))
        described = set(zip(columns["table_schema"], columns["table_name"]))
        assert listed <= described
        assert all(isinstance(v, bool) for v in columns["is_nullable"].dropna())

        for frame in (
            database.get_views(),
            database.get_pks(),
            database.get_fks(),
            database.get_queries(hours=1),
        ):
            assert isinstance(frame, pd.DataFrame)

        if not tables.empty:
            row = tables.iloc[0]
            qualified = database.qualify(row["table_schema"], row["table_name"])
            assert len(database.execute(f"SELECT TOP 1 * FROM {qualified}")) <= 1

        with pytest.raises(ReadOnlyViolation):
            database.execute("CREATE TABLE dbo.auto_ontology_probe (a INT)")
    finally:
        database.close()


def test_double_disconnect_discards_both_connections_without_a_third_attempt(
    driver: FakeDriver,
) -> None:
    driver.respond = _answer({"SELECT": FakeError("08S01", "link lost")})
    database = FabricDatabase(URL)
    with pytest.raises(FakeError, match="link lost"):
        database.execute("SELECT 1")
    assert len(driver.connections) == 2
    assert all(connection.closed for connection in driver.connections)
    assert database._connection is None
    driver.respond = lambda _: (["value"], [(1,)])
    database.execute("SELECT 1")
    assert len(driver.connections) == 3
    assert not driver.connections[-1].closed


@pytest.mark.parametrize("login_fails", [False, True])
def test_close_releases_token_credential_even_after_login_failure(
    driver: FakeDriver, monkeypatch: MonkeyPatch, login_fails: bool
) -> None:
    closed: list[bool] = []

    class Credential:
        def __init__(self, **_kwargs: str) -> None:
            pass

        def get_token(self, _scope: str) -> SimpleNamespace:
            return SimpleNamespace(token="tok")

        def close(self) -> None:
            closed.append(True)

    identity = SimpleNamespace(ClientSecretCredential=Credential)
    monkeypatch.setitem(sys.modules, "azure", SimpleNamespace(identity=identity))
    monkeypatch.setitem(sys.modules, "azure.identity", identity)
    if login_fails:

        def fail(*_args: Any, **_kwargs: Any) -> None:
            raise FakeError("28000", "login failed")

        monkeypatch.setattr(driver.module, "connect", fail)
    database = FabricDatabase(f"fabric://client:secret@{HOST}/db?tenant_id=tenant")
    try:
        if login_fails:
            with pytest.raises(FakeError, match="login failed"):
                database.ping()
        else:
            database.ping()
    finally:
        database.close()
    database.close()
    assert closed == [True]
    assert database._credential is None


@pytest.mark.parametrize("disconnect_after,reconnect_after", [(2, 1), (5, 0), (2, 4)])
def test_retry_uses_remaining_timeout_budget(
    driver: FakeDriver,
    monkeypatch: MonkeyPatch,
    disconnect_after: int,
    reconnect_after: int,
) -> None:
    now = [0.0]
    monkeypatch.setattr(
        "auto_ontology.connectors.fabric.time.monotonic", lambda: now[0]
    )
    connect = driver.connect

    def delayed_connect(connection_string: str, **kwargs: Any) -> FakeConnection:
        if driver.connections:
            now[0] += reconnect_after
        return connect(connection_string, **kwargs)

    def respond(_sql: str) -> Result:
        if len(driver.executed) == 1:
            now[0] += disconnect_after
            raise FakeError("08S01", "Connection lost")
        return (["value"], [(1,)])

    driver.module.connect = delayed_connect
    driver.respond = respond
    database = FabricDatabase(URL)
    if disconnect_after + reconnect_after >= 5:
        with pytest.raises(StatementTimeout) as caught:
            database.execute("SELECT 1 AS value", timeout_s=5)
        assert caught.value.timeout_s == 5
        assert caught.value.elapsed_s == disconnect_after + reconnect_after
        assert len(driver.executed) == 1
        assert len(driver.connections) == (1 if disconnect_after >= 5 else 2)
    else:
        assert database.execute("SELECT 1 AS value", timeout_s=5).iloc[0, 0] == 1
        assert [cap for _, _, cap in driver.executed] == [5, 2]


@pytest.mark.parametrize("reset", ["close", "disconnect"])
def test_schema_allowlist_is_cached_until_connection_reset(
    driver: FakeDriver,
    reset: str,
) -> None:
    driver.respond = _tables_in("Sales", "sales")
    database = FabricDatabase(URL, schemas=["Sales"])
    for _ in range(2):
        assert database.get_tables()["table_schema"].tolist() == ["Sales"]
    assert sum(SCHEMA_LIST in sql for sql, _, _ in driver.executed) == 1

    if reset == "close":
        database.close()
    else:
        answer = _tables_in("sales")
        dropped = False

        def respond(sql: str) -> Result:
            nonlocal dropped
            if not dropped:
                dropped = True
                raise FakeError("08S01", "Connection lost")
            return answer(sql)

        driver.respond = respond
    if reset == "close":
        driver.respond = _tables_in("sales")
    assert database.get_tables()["table_schema"].tolist() == ["sales"]
    assert sum(SCHEMA_LIST in sql for sql, _, _ in driver.executed) == 2


@pytest.mark.parametrize("flag", ["tru", "", "enabled", 0, 1, 0.0, 1.0, 2, [], {}])
def test_invalid_token_auth_is_rejected(flag: object) -> None:
    with pytest.raises(ValueError, match="token_auth must be a boolean"):
        build_connection_string(
            {
                "type": "fabric",
                "host": HOST,
                "user": "c",
                "password": "s",
                "database": "db",
                "token_auth": flag,
            }
        )


@pytest.mark.parametrize("flag", [False, "false", "0", "no"])
def test_explicit_false_selects_driver_sign_in(flag: object) -> None:
    url = build_connection_string(
        {
            "type": "fabric",
            "host": HOST,
            "user": "c",
            "password": "s",
            "database": "db",
            "token_auth": flag,
        }
    )
    assert parse_qs(urlparse(url).query)["auth"] == ["service_principal"]


def test_timeout_includes_waiting_for_another_query(driver: FakeDriver) -> None:
    import threading
    import time

    database = FabricDatabase(URL)
    held = threading.Event()
    release = threading.Event()

    def hold_connection() -> None:
        with database._lock:
            held.set()
            release.wait(2)

    worker = threading.Thread(target=hold_connection)
    worker.start()
    try:
        assert held.wait(1)
        started = time.monotonic()
        with pytest.raises(StatementTimeout):
            database.execute("SELECT 1", timeout_s=0.02)
        assert time.monotonic() - started < 1
        assert driver.connects == []
        assert driver.executed == []
    finally:
        release.set()
        worker.join()


def test_invalid_live_url_scheme_does_not_expose_credentials(
    monkeypatch: MonkeyPatch,
    caplog: LogCaptureFixture,
) -> None:
    secret = "scheme-typo-secret"
    url = f"fabrc://client:{secret}@{HOST}/db"
    monkeypatch.setenv("AUTO_ONTOLOGY_FABRIC_TEST_URL", url)
    with pytest.raises(
        pytest.fail.Exception, match="must use the fabric:// scheme"
    ) as caught:
        test_live_fabric_connector_end_to_end()
    assert secret not in str(caught.value)
    assert secret not in caplog.text
    with pytest.raises(ValueError, match="Unsupported database type") as registry_error:
        create_connector(url)
    assert secret not in str(registry_error.value)
    assert secret not in caplog.text


@pytest.mark.parametrize("cap", [1, 50])
def test_empty_result_probe_uses_the_fabric_row_cap(
    driver: FakeDriver, cap: int
) -> None:
    from sqlglot import exp

    from auto_ontology.retrieval.text_to_sql.db_probe.executor import ProbeExecutor
    from auto_ontology.retrieval.text_to_sql.react.empty_result import _query

    database = FabricDatabase(URL)
    sql = _query(
        [exp.Literal.number(1)],
        exp.to_table("dbo.orders"),
        exp.column("id").eq(1),
        cap,
        database.dialect,
    )
    result = ProbeExecutor(database, max_rows=10).run(sql)
    assert result["ok"], result["error"]
    sent = driver.executed[-1][0]
    assert "LIMIT" not in sent
    assert f"TOP {min(cap, 10)} " in sent
    if cap == 1:
        assert sent == sql


def test_a_semicolon_free_batch_with_a_write_is_refused() -> None:
    with pytest.raises(ReadOnlyViolation):
        prepare_read_only("SELECT 1\nDELETE FROM dbo.orders")


def test_merge_union_hint_is_not_a_write() -> None:
    sql = "SELECT a FROM dbo.t UNION SELECT a FROM dbo.u OPTION (MERGE UNION)"
    assert prepare_read_only(sql) == sql


def test_copy_column_and_merge_join_hint_are_not_writes() -> None:
    for sql in (
        "SELECT copy FROM dbo.t",
        "SELECT a FROM dbo.t JOIN dbo.u ON t.a = u.a OPTION (MERGE JOIN)",
    ):
        assert prepare_read_only(sql) == sql


def test_vacuum_column_is_not_a_write() -> None:
    sql = "SELECT vacuum FROM dbo.t"
    assert prepare_read_only(sql) == sql
