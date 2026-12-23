# SPDX-FileCopyrightText: Copyright (c) 2026, Rahul Singh.
# SPDX-License-Identifier: Apache-2.0

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import copyfile
from threading import Event
from unittest.mock import Mock
from urllib.parse import urlencode

import certifi
import duckdb
import pytest
from fastapi import HTTPException
from prestodb import dbapi
from requests import Response, Session
from requests.adapters import HTTPAdapter
from requests.exceptions import InvalidSchema

from auto_ontology.catalog.constants import TableTypes
from auto_ontology.catalog.normalize import normalize_columns, normalize_tables
from auto_ontology.connectors.base import StatementTimeout
from auto_ontology.connectors.connection_string_factory import build_connection_string
from auto_ontology.connectors.presto import PrestoDatabase
from auto_ontology.connectors.registry import create_connector
from auto_ontology.server.connections import service
from auto_ontology.server.connections import router as connections_router

_URL = "presto://analyst@cluster.example/memory?schema=analytics"


@pytest.fixture
def connect(monkeypatch: pytest.MonkeyPatch) -> Mock:
    connect = Mock()
    monkeypatch.setattr(dbapi, "connect", connect)
    cursor = connect.return_value.cursor.return_value
    cursor.description = None
    cursor.fetchall.return_value = []
    return connect


def test_registered_connector_uses_official_client(connect: Mock) -> None:
    url = build_connection_string(
        {
            "type": "presto",
            "host": "cluster.example",
            "user": "analyst",
            "database": "memory",
            "schema": "analytics",
        }
    )
    assert url == "presto://analyst@cluster.example:8080/memory?schema=analytics"
    connector = create_connector(url)
    assert isinstance(connector, PrestoDatabase)
    assert connector.database_name == "memory"
    assert connector.dialect == "presto"
    assert connector.qualify("analytics", 'new "orders"') == (
        '"memory"."analytics"."new ""orders"""'
    )
    connector.ping()
    connect.assert_called_once_with(
        host="cluster.example",
        port=8080,
        user="analyst",
        catalog="memory",
        schema="analytics",
        http_scheme="http",
        source="auto-ontology",
        auth=None,
        session_properties=None,
    )
    assert connect.return_value._http_session.verify is True


def test_tls_credentials_and_ca_bundle_round_trip(
    connect: Mock, tmp_path: Path
) -> None:
    ca_bundle = tmp_path / "Custom CA.pem"
    copyfile(certifi.where(), ca_bundle)
    url = build_connection_string(
        {
            "type": "presto",
            "host": "cluster.example",
            "port": "9443",
            "user": "a+b",
            "password": "p:55@%",
            "database": "memory",
            "http_scheme": "https",
            "ssl_ca_file": str(ca_bundle),
        }
    )
    PrestoDatabase(url).ping()
    kwargs = connect.call_args.kwargs
    auth = kwargs["auth"]
    assert kwargs["port"] == 9443
    assert kwargs["http_scheme"] == "https"
    assert (auth._username, auth._password) == ("a+b", "p:55@%")
    assert connect.return_value._http_session.verify == str(ca_bundle)


@pytest.fixture
def transport(monkeypatch: pytest.MonkeyPatch) -> Mock:
    # Use the real DB-API driver's request construction, intercepting only I/O.
    response = Response()
    response.status_code = 200
    response._content = b'{"id":"query","stats":{},"infoUri":""}'  # noqa: SLF001
    transport = Mock(return_value=response)
    monkeypatch.setattr(HTTPAdapter, "send", transport)
    return transport


@pytest.mark.parametrize("variable", ["REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"])
def test_explicit_ca_bundle_wins_at_dispatch(
    monkeypatch: pytest.MonkeyPatch, variable: str, tmp_path: Path, transport: Mock
) -> None:
    monkeypatch.delenv("REQUESTS_CA_BUNDLE", raising=False)
    monkeypatch.setenv(variable, str(tmp_path / "environment.pem"))
    ca_bundle = tmp_path / "custom.pem"
    copyfile(certifi.where(), ca_bundle)
    url = _URL + "&http_scheme=https&" + urlencode({"ca_bundle": str(ca_bundle)})
    connector = PrestoDatabase(url)
    try:
        connector.execute("SELECT 1")
    finally:
        connector.close()
    assert transport.call_args.kwargs["verify"] == str(ca_bundle)


def test_default_https_preserves_environment_ca(
    monkeypatch: pytest.MonkeyPatch, transport: Mock
) -> None:
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", "environment.pem")
    connector = PrestoDatabase(_URL + "&http_scheme=https")
    try:
        connector.execute("SELECT 1")
    finally:
        connector.close()
    assert transport.call_args.kwargs["verify"] == "environment.pem"


@pytest.mark.parametrize("scheme", ["", "&http_scheme=http"])
def test_ca_bundle_requires_https(scheme: str) -> None:
    with pytest.raises(ValueError, match="requires HTTPS"):
        PrestoDatabase(_URL + scheme + "&ca_bundle=ca.pem")


def test_ca_bundle_cannot_disable_verification(connect: Mock) -> None:
    with pytest.raises(ValueError, match="requires certificate verification"):
        PrestoDatabase(_URL + "&http_scheme=https&ca_bundle=ca.pem&verify_ssl=false")
    connect.assert_not_called()


@pytest.mark.parametrize("problem", ["missing", "invalid", "unreadable"])
def test_invalid_ca_bundle_fails_before_connecting(
    connect: Mock,
    tmp_path: Path,
    problem: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    ca_bundle = tmp_path / "invalid.pem"
    if problem == "invalid":
        ca_bundle.write_text("Not a certificate")
    elif problem == "unreadable":
        context = Mock()
        context.load_verify_locations.side_effect = PermissionError(
            13, "Permission denied", str(ca_bundle)
        )
        monkeypatch.setattr(
            "auto_ontology.connectors.presto.ssl.SSLContext", Mock(return_value=context)
        )
    monkeypatch.setattr(connections_router, "require_admin", Mock())
    monkeypatch.setattr(service, "_database_already_connected", lambda _name: False)
    body = connections_router.ConnectionTestBody(
        connection={
            "type": "presto",
            "host": "https://cluster.example",
            "user": "analyst",
            "database": "memory",
            "ssl_ca_file": str(ca_bundle),
        }
    )
    with pytest.raises(HTTPException) as error:
        connections_router.test_connection(body, Mock())
    assert error.value.status_code == 422
    assert error.value.detail == "PrestoDB CA bundle is unreadable or invalid"
    assert any(
        record.name == "auto_ontology.connectors.presto" and record.exc_info
        for record in caplog.records
    )
    connect.assert_not_called()


def test_ca_bundle_removed_after_validation_has_generic_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ca_bundle = tmp_path / "custom.pem"
    copyfile(certifi.where(), ca_bundle)
    connector = PrestoDatabase(
        _URL + "&http_scheme=https&" + urlencode({"ca_bundle": str(ca_bundle)})
    )
    cert_verify = HTTPAdapter.cert_verify

    def remove_ca_then_verify(adapter, conn, url, verify, cert):
        ca_bundle.unlink()
        cert_verify(adapter, conn, url, verify, cert)

    monkeypatch.setattr(HTTPAdapter, "cert_verify", remove_ca_then_verify)
    try:
        with pytest.raises(
            ValueError, match="^PrestoDB CA bundle is unreadable or invalid$"
        ):
            connector.ping()
    finally:
        connector.close()


@pytest.mark.parametrize(
    ("host", "port", "http_scheme", "expected_port", "expected_scheme"),
    [
        ("https://cluster.example/", "", "", 443, "https"),
        ("HTTPS://cluster.example", "", "", 443, "https"),
        ("http://cluster.example", "", "", 80, "http"),
        ("HtTp://cluster.example/", "", "", 80, "http"),
        ("cluster.example", "", "", 8080, "http"),
        ("https://cluster.example", "9443", "", 9443, "https"),
        ("https://cluster.example:9443", "", "", 9443, "https"),
        ("HTTPS://cluster.example:9443", "", "", 9443, "https"),
        ("HtTp://cluster.example:8443", "", "", 8443, "http"),
        ("https://cluster.example:9443", "8443", "", 8443, "https"),
        ("http://cluster.example:9443", "", "https", 9443, "https"),
        ("https://cluster.example:9443", "", "http", 9443, "http"),
        ("http://cluster.example", "8443", "", 8443, "http"),
        ("cluster.example", "9443", "", 9443, "http"),
        ("cluster.example", "8443", "", 8443, "https"),
        ("cluster.example:9443", "", "", 9443, "http"),
        ("cluster.example:9443", "8443", "", 8443, "https"),
    ],
)
def test_pasted_endpoint_scheme_and_port(
    connect: Mock,
    host: str,
    port: str,
    http_scheme: str,
    expected_port: int,
    expected_scheme: str,
) -> None:
    url = build_connection_string(
        {
            "type": "presto",
            "host": host,
            "port": port,
            "http_scheme": http_scheme,
            "user": "analyst",
            "database": "memory",
        }
    )
    PrestoDatabase(url).ping()
    kwargs = connect.call_args.kwargs
    assert kwargs["host"] == "cluster.example"
    assert kwargs["port"] == expected_port
    assert kwargs["http_scheme"] == expected_scheme


@pytest.mark.parametrize(
    ("host", "statement_url"),
    [
        ("https://cluster.example", "https://cluster.example:443/v1/statement"),
        ("http://cluster.example", "http://cluster.example:80/v1/statement"),
        ("https://[::1]", "https://[::1]:443/v1/statement"),
        ("https://cluster.example:9443", "https://cluster.example:9443/v1/statement"),
        ("https://127.0.0.1:9443", "https://127.0.0.1:9443/v1/statement"),
        ("https://[::1]:9443", "https://[::1]:9443/v1/statement"),
        ("[2001:db8::1]:8080", "http://[2001:db8::1]:8080/v1/statement"),
    ],
)
def test_driver_builds_statement_url(
    transport: Mock, host: str, statement_url: str
) -> None:
    url = build_connection_string(
        {"type": "presto", "host": host, "user": "analyst", "database": "memory"}
    )
    connector = PrestoDatabase(url)
    try:
        connector.execute("SELECT 1")
    finally:
        connector.close()
    transport.assert_called_once()
    request = transport.call_args.args[0]
    assert request.method == "POST"
    assert request.url == statement_url


@pytest.mark.parametrize(
    "host",
    [
        "https://user@cluster.example",
        "https://cluster.example/path",
        "https://cluster.example?verify_ssl=false",
        "cluster.example:9443/memory?verify_ssl=false&probe=",
        "cluster.example?verify_ssl=false",
        "cluster.example/path",
        "cluster.example#fragment",
        "user@cluster.example",
        "cluster.example\\path",
        "cluster.example%3fverify_ssl=false",
        "cluster.\nexample",
        "https://cluster.example?",
        "[::1]junk",
    ],
)
def test_pasted_endpoint_rejects_credentials_and_options(host: str) -> None:
    with pytest.raises(ValueError, match="endpoint without credentials or URL options"):
        build_connection_string(
            {"type": "presto", "host": host, "user": "analyst", "database": "memory"}
        )


@pytest.mark.parametrize(
    "port", ["9443/memory?verify_ssl=false&probe=", "9443?", "-1", "0", 0, "65536"]
)
def test_structured_port_rejects_invalid_values(port: str | int) -> None:
    with pytest.raises(ValueError, match="PrestoDB port"):
        build_connection_string(
            {
                "type": "presto",
                "host": "cluster.example",
                "port": port,
                "user": "analyst",
                "database": "memory",
            }
        )


def test_pasted_http_endpoint_cannot_use_password() -> None:
    url = build_connection_string(
        {
            "type": "presto",
            "host": "http://cluster.example:8080",
            "user": "analyst",
            "password": "secret",
            "database": "memory",
        }
    )
    with pytest.raises(ValueError, match="requires HTTPS"):
        PrestoDatabase(url)


def test_tls_is_inferred_for_passwords(connect: Mock) -> None:
    PrestoDatabase("presto://analyst:pw@cluster.example/memory").ping()
    assert connect.call_args.kwargs["http_scheme"] == "https"


def test_cleartext_basic_auth_is_rejected(connect: Mock) -> None:
    with pytest.raises(ValueError, match="requires HTTPS"):
        PrestoDatabase("presto://analyst:pw@cluster.example/memory?http_scheme=http")
    connect.assert_not_called()


@pytest.mark.parametrize("method", ["GET", "DELETE", "POST"])
def test_https_session_blocks_http_at_dispatch(
    connect: Mock, monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    transport = Mock(side_effect=AssertionError("Request reached the transport"))
    monkeypatch.setattr(HTTPAdapter, "send", transport)

    with Session() as session:
        connect.return_value._http_session = session
        PrestoDatabase(_URL + "&http_scheme=https").ping()
        with pytest.raises(InvalidSchema, match="refuse cleartext HTTP"):
            session.request(method, "http://cluster.example")
        transport.assert_not_called()


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("true", True),
        ("YES", True),
        ("1", True),
        ("on", True),
        ("false", False),
        ("NO", False),
        ("0", False),
        ("off", False),
    ],
)
def test_verify_ssl_parses_explicit_booleans(
    connect: Mock, value: str, expected: bool
) -> None:
    PrestoDatabase(_URL + f"&http_scheme=https&verify_ssl={value}").ping()
    assert connect.return_value._http_session.verify is expected


@pytest.mark.parametrize("value", ["ture", "", "%20", "disabled", "%2574rue"])
def test_invalid_verify_ssl_is_rejected(value: str) -> None:
    with pytest.raises(ValueError, match="verify_ssl must be true or false"):
        create_connector(f"presto://analyst@cluster.example/memory?verify_ssl={value}")


def test_schema_resolution_is_scoped_to_ingestion(connect: Mock) -> None:
    connector = PrestoDatabase(_URL, schemas=["ORDER'S"])
    cursor = connect.return_value.cursor.return_value
    schemas = Mock()
    schemas.description = [("schema_name", "varchar")]
    schemas.fetchall.return_value = [("order's",), ("excluded",)]
    connect.return_value.cursor.side_effect = [schemas, cursor, cursor, cursor, cursor]
    with ThreadPoolExecutor(max_workers=3) as executor:
        with connector.reuse_connection():
            with connector.reuse_connection():
                futures = [
                    executor.submit(get_metadata)
                    for get_metadata in (
                        connector.get_tables,
                        connector.get_columns,
                        connector.get_views,
                    )
                ]
                for future in futures:
                    future.result(timeout=5)
            connector.get_tables()
    schemas.execute.assert_called_once()
    assert all(
        "WHERE table_schema IN ('order''s')" in call.args[0]
        for call in cursor.execute.call_args_list
    )

    schemas.fetchall.return_value = []
    connect.return_value.cursor.side_effect = [schemas, cursor, schemas, cursor]
    with pytest.raises(RuntimeError, match="interrupted"):
        with connector.reuse_connection():
            connector.get_tables()
            assert "WHERE FALSE" in cursor.execute.call_args.args[0]
            raise RuntimeError("interrupted")
    schemas.fetchall.return_value = [("ORDER'S",)]
    connector.get_tables()
    assert "WHERE table_schema IN ('ORDER''S')" in cursor.execute.call_args.args[0]
    assert schemas.execute.call_count == 3


def test_schema_resolution_survives_overlapping_ingestion_scopes(
    connect: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    connector = PrestoDatabase(_URL, schemas=["analytics"])
    schemas = Mock(return_value=["analytics"])
    monkeypatch.setattr(connector, "get_schemas", schemas)
    entered = Event()
    continue_worker = Event()

    def extract() -> None:
        with connector.reuse_connection():
            entered.set()
            assert continue_worker.wait(timeout=5)
            connector.get_columns()

    with ThreadPoolExecutor(max_workers=1) as executor:
        try:
            with connector.reuse_connection():
                future = executor.submit(extract)
                assert entered.wait(timeout=5)
                connector.get_tables()
        finally:
            continue_worker.set()
        future.result(timeout=5)
    schemas.assert_called_once_with(timeout_s=None)

    schemas.return_value = ["ANALYTICS"]
    with connector.reuse_connection():
        connector.get_tables()
    assert schemas.call_count == 2
    cursor = connect.return_value.cursor.return_value
    assert "WHERE table_schema IN ('ANALYTICS')" in cursor.execute.call_args.args[0]


def test_ingestion_metadata_filters_and_empty_shapes(connect: Mock) -> None:
    connector = create_connector(_URL, schemas=["ORDER'S"])
    cursor = connect.return_value.cursor.return_value
    schema_rows = Mock()
    schema_rows.description = [("schema_name", "varchar")]
    schema_rows.fetchall.return_value = [("order's",), ("excluded",)]
    connect.return_value.cursor.side_effect = [schema_rows, cursor] * 3
    assert connector.get_tables().columns.tolist() == [
        "table_schema",
        "table_name",
        "table_type",
    ]
    assert connector.get_columns().columns.tolist() == [
        "table_schema",
        "table_name",
        "column_name",
        "data_type",
        "is_nullable",
        "ordinal_position",
    ]
    assert connector.get_views().columns.tolist() == [
        "table_schema",
        "table_name",
        "view_definition",
    ]
    assert connector.get_pks().columns.tolist() == [
        "table_schema",
        "table_name",
        "column_name",
        "ordinal_position",
    ]
    assert connector.get_fks().columns.tolist() == [
        "table_schema",
        "table_name",
        "column_name",
        "referenced_schema",
        "referenced_table",
        "referenced_column",
    ]
    assert connector.get_queries().columns.tolist() == ["end_time", "query_text"]
    assert connect.call_args.kwargs["schema"] == "ORDER'S"
    for call in cursor.execute.call_args_list:
        sql, _ = call.args
        assert '"memory"."information_schema".' in sql
        assert "WHERE table_schema IN ('order''s')" in sql


@pytest.mark.parametrize("scheme", ["presto", "trino"])
def test_populated_metadata_classifies_views_and_normalizes_nullability(
    connect: Mock, scheme: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    if scheme == "trino":
        monkeypatch.setattr("trino.dbapi.connect", connect)
    database = create_connector(f"{scheme}://analyst@cluster.example/memory")
    cursor = connect.return_value.cursor.return_value
    with duckdb.connect() as fixture:
        fixture.execute("""
            CREATE TABLE table_metadata (
                table_schema VARCHAR, table_name VARCHAR, table_type VARCHAR
            );
            INSERT INTO table_metadata VALUES
                ('analytics', 'summary', 'MATERIALIZED VIEW'),
                ('analytics', 'orders', 'BASE TABLE'),
                ('analytics', 'projection', 'VIEW');
            CREATE TABLE column_metadata (
                table_schema VARCHAR, table_name VARCHAR, column_name VARCHAR,
                data_type VARCHAR, is_nullable VARCHAR, ordinal_position INTEGER
            );
            INSERT INTO column_metadata VALUES
                ('analytics', 'orders', 'id', 'bigint', 'NO', 1),
                ('analytics', 'orders', 'note', 'varchar', 'YES', 2);
        """)

        def execute(sql: str, _parameters: object = None) -> None:
            sql = sql.replace(
                '"memory"."information_schema"."tables"', "table_metadata"
            )
            sql = sql.replace(
                '"memory"."information_schema"."columns"', "column_metadata"
            )
            result = fixture.execute(sql)
            cursor.description = result.description
            cursor.fetchall.return_value = result.fetchall()

        cursor.execute.side_effect = execute
        assert normalize_tables(database.get_tables()).set_index("table_name")[
            "table_type"
        ].to_dict() == {
            "orders": TableTypes.BASE_TABLE,
            "projection": TableTypes.VIEW,
            "summary": TableTypes.MATERIALIZED_VIEW,
        }
        columns = database.get_columns()
        assert columns["is_nullable"].dtype.kind == "b"
        assert columns["is_nullable"].tolist() == [False, True]
        assert normalize_columns(columns)["is_nullable"].tolist() == [False, True]


@pytest.mark.parametrize(
    ("type_code", "value"),
    [
        ("TINYINT", 7),
        ("smallint", 256),
        ("integer", 100000),
        ("bigint", 9007199254740993),
    ],
)
def test_result_keeps_nullable_integers_exact_and_passes_parameters(
    connect: Mock, type_code: str, value: int
) -> None:
    cursor = connect.return_value.cursor.return_value
    cursor.description = [
        ("n", type_code),
        ("n", "bigint"),
        ("amount", "decimal(4,2)"),
        ("fraction", "double"),
    ]
    cursor.fetchall.return_value = [(value, 1, "7.50", 1.5), (None, 2, None, None)]
    connector = PrestoDatabase(_URL)
    frame = connector.execute("SELECT ?", [1])
    cursor.execute.assert_called_once_with("SELECT ?", [1])
    assert frame.iloc[:, 0].dtype.kind == "O"
    assert frame.iloc[:, 0].tolist() == [value, None]
    assert frame.iloc[:, 1].tolist() == [1, 2]
    assert frame.iloc[:, 2].tolist() == ["7.50", None]
    assert frame.iloc[:, 3].dtype.kind == "f"


@pytest.mark.parametrize("permitted", [True, False])
def test_connection_validation_checks_statement_cap_permission(
    connect: Mock, monkeypatch: pytest.MonkeyPatch, permitted: bool
) -> None:
    monkeypatch.setattr(service, "_database_already_connected", lambda _name: False)
    cursor = connect.return_value.cursor.return_value
    cursor.description = [("schema_name", "varchar")]
    cursor.fetchall.return_value = [("analytics",)]
    if not permitted:
        error = RuntimeError("Cannot set system session property query_max_run_time")
        error.error_name = "PERMISSION_DENIED"
        cursor.execute.side_effect = error
    config = {
        "type": "presto",
        "host": "cluster.example",
        "user": "analyst",
        "database": "memory",
    }
    if permitted:
        assert service.test_connection(config) == ["analytics"]
    else:
        with pytest.raises(PermissionError, match="administrator to grant it"):
            service.test_connection(config)
    connect.assert_called_once()
    assert connect.call_args.kwargs["session_properties"] == {
        "query_max_run_time": "15s"
    }
    connect.return_value._http_session.close.assert_called_once()


@pytest.mark.parametrize(("requested", "effective"), [(2, 2), (2.9, 3), (0.1, 1)])
def test_statement_cap_is_scoped_and_failure_closes_the_session(
    connect: Mock, requested: float, effective: int
) -> None:
    capped, ordinary = Mock(), Mock()
    connect.side_effect = [capped, ordinary]
    timed_cursor = capped.cursor.return_value
    error = RuntimeError("coordinator canceled query")
    error.error_name = "EXCEEDED_TIME_LIMIT"
    timed_cursor.fetchall.side_effect = error
    ordinary.cursor.return_value.description = None
    connector = PrestoDatabase(_URL)

    with pytest.raises(StatementTimeout) as timeout:
        connector.execute("SELECT slow", timeout_s=requested)
    assert timeout.value.__cause__ is error
    assert timeout.value.timeout_s == effective
    assert connect.call_args.kwargs["session_properties"] == {
        "query_max_run_time": f"{effective}s"
    }
    timed_cursor.cancel.assert_called_once()
    timed_cursor.close.assert_called_once()
    capped._http_session.close.assert_called_once()

    connector.execute("SELECT 1")
    connector.execute("SELECT 2")
    assert connect.call_count == 2
    assert connect.call_args.kwargs["session_properties"] is None
    ordinary._http_session.close.assert_not_called()
    connector.close()
    ordinary._http_session.close.assert_called_once()


def test_view_query_propagates_connector_errors(connect: Mock) -> None:
    connector = PrestoDatabase("presto://analyst@cluster.example/memory")
    cursor = connect.return_value.cursor.return_value
    cursor.execute.side_effect = PermissionError("catalog access denied")
    with pytest.raises(PermissionError, match="catalog access denied"):
        connector.get_views()
