# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Apache Pinot connector tests.

Server-free: the connector's HTTP client is replaced with an
``httpx.MockTransport`` that routes broker and controller requests to canned
JSON, so no Pinot cluster has to be reachable.
"""

from __future__ import annotations

import base64
import json
from typing import Any, Callable
from urllib.parse import quote

import httpx
import pandas as pd
import pytest

from auto_ontology.catalog.constants import TableTypes
from auto_ontology.connectors.base import StatementTimeout
from auto_ontology.connectors.connection_string_factory import build_connection_string
from auto_ontology.connectors.db_errors import is_infrastructure_error
from auto_ontology.connectors.pinot import (
    PinotDatabase,
    PinotError,
    _parse_connection_string,
)
from auto_ontology.connectors.registry import (
    CONNECTOR_REGISTRY,
    redact_connection_string,
)

BROKER = "http://broker.example.com:8099"
CONTROLLER = "http://broker.example.com:9000"


def _connection(**overrides: object) -> dict[str, object]:
    connection: dict[str, object] = {
        "type": "pinot",
        "host": "broker.example.com",
        "database": "default",
    }
    connection.update(overrides)
    return connection


# ----------------------------------------------------------------------
# Fake cluster
# ----------------------------------------------------------------------


def _result(columns: list[tuple[str, str]], rows: list[list[Any]]) -> dict[str, Any]:
    return {
        "resultTable": {
            "dataSchema": {
                "columnNames": [name for name, _ in columns],
                "columnDataTypes": [kind for _, kind in columns],
            },
            "rows": rows,
        },
        "exceptions": [],
    }


class _FakeCluster:
    """A broker and a controller behind one mock transport."""

    def __init__(self) -> None:
        self.queries: list[dict[str, Any]] = []
        self.requests: list[httpx.Request] = []
        self.broker_responses: list[httpx.Response] = []
        self.tables: list[str] = []
        self.schemas: dict[str, dict[str, Any]] = {}
        self.schema_statuses: dict[str, int] = {}
        self.controller_status = 200
        self.health_status = 200

    def queue(self, body: dict[str, Any], status: int = 200) -> None:
        self.broker_responses.append(httpx.Response(status, json=body))

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        url = str(request.url)
        if url == f"{BROKER}/health":
            if self.health_status in (301, 302, 307):
                return httpx.Response(
                    self.health_status, headers={"Location": "https://sso.example/"}
                )
            return httpx.Response(self.health_status, text="OK")
        if url.startswith(f"{BROKER}/query/sql"):
            self.queries.append(json.loads(request.content))
            if self.broker_responses:
                return self.broker_responses.pop(0)
            return httpx.Response(200, json=_result([("1", "INT")], [[1]]))
        if url.startswith(CONTROLLER):
            if self.controller_status != 200:
                return httpx.Response(self.controller_status, text="boom")
            path = request.url.path
            if path == "/tables":
                return httpx.Response(200, json={"tables": self.tables})
            if path.startswith("/tables/") and path.endswith("/schema"):
                table = path[len("/tables/") : -len("/schema")]
                if table in self.schema_statuses:
                    return httpx.Response(
                        self.schema_statuses[table], json={"error": "denied"}
                    )
                if table in self.schemas:
                    return httpx.Response(200, json=self.schemas[table])
                return httpx.Response(404, json={"error": "not found"})
        return httpx.Response(599, text=f"unexpected request {url}")


def _database(
    url: str | None = None, **overrides: object
) -> tuple[PinotDatabase, _FakeCluster]:
    db = PinotDatabase(url or build_connection_string(_connection(**overrides)))
    cluster = _FakeCluster()
    # Seeded directly: ``_ensure_client`` only builds a client when there is
    # none. Headers and auth are copied so the tests see what would be sent.
    real = db._ensure_client()
    db._client = httpx.Client(
        headers=real.headers,
        auth=real.auth,
        transport=httpx.MockTransport(cluster.handle),
    )
    real.close()
    return db, cluster


# ----------------------------------------------------------------------
# Connection strings
# ----------------------------------------------------------------------


def test_registered_under_its_scheme() -> None:
    assert CONNECTOR_REGISTRY["pinot"] is PinotDatabase


def test_factory_defaults_the_broker_port() -> None:
    assert build_connection_string(_connection()) == (
        "pinot://broker.example.com:8099/default"
    )


def test_factory_sends_user_and_password_as_basic_auth() -> None:
    url = build_connection_string(_connection(user="admin", password="s3/cr@t"))
    settings = _parse_connection_string(url)
    assert settings["username"] == "admin"
    assert settings["password"] == "s3/cr@t"
    assert settings["token"] is None


@pytest.mark.parametrize("password", [" pw", "pw ", " tok en "])
def test_factory_sends_a_password_as_entered(password: str) -> None:
    """A credential can begin or end with whitespace; stripping it causes a 401."""
    basic = _parse_connection_string(
        build_connection_string(_connection(user="admin", password=password))
    )
    assert basic["password"] == password
    token = _parse_connection_string(
        build_connection_string(_connection(password=password))
    )
    assert token["token"] == password


@pytest.mark.parametrize("password", ["", "   "])
def test_factory_treats_a_blank_password_as_none(password: str) -> None:
    url = build_connection_string(_connection(user="admin", password=password))
    settings = _parse_connection_string(url)
    assert settings["password"] is None
    assert settings["token"] is None


def test_factory_sends_a_password_without_a_user_as_a_token() -> None:
    url = build_connection_string(_connection(password="tok&en"))
    assert "@" not in url
    settings = _parse_connection_string(url)
    assert settings["token"] == "tok&en"
    assert settings["username"] is None


def test_factory_keeps_a_pasted_scheme_and_the_controller() -> None:
    url = build_connection_string(
        _connection(
            host="https://broker.example.com",
            port="443",
            controller="https://controller.example.com",
        )
    )
    settings = _parse_connection_string(url)
    assert settings["broker_url"] == "https://broker.example.com:443"
    # A full URL without a port means its scheme's port, as behind an ingress.
    assert settings["controller_url"] == "https://controller.example.com:443"


def test_factory_takes_a_port_pasted_into_the_host() -> None:
    url = build_connection_string(_connection(host="https://broker.example.com:443"))
    assert url == "pinot://broker.example.com:443/default?http_scheme=https"
    assert _parse_connection_string(url)["broker_url"] == (
        "https://broker.example.com:443"
    )


def test_factory_takes_a_port_from_a_bracketed_ipv6_host() -> None:
    url = build_connection_string(_connection(host="https://[::1]:8443"))
    assert url == "pinot://[::1]:8443/default?http_scheme=https"
    assert _parse_connection_string(url)["broker_url"] == "https://[::1]:8443"


@pytest.mark.parametrize(
    ("host", "port", "expected"),
    [
        ("[::1]", "8443", "pinot://[::1]:8443/default"),
        ("::1", "", "pinot://[::1]:8099/default"),
        ("fe80::1", "9000", "pinot://[fe80::1]:9000/default"),
    ],
)
def test_factory_brackets_ipv6_hosts(host: str, port: str, expected: str) -> None:
    assert build_connection_string(_connection(host=host, port=port)) == expected


@pytest.mark.parametrize(
    "host",
    [
        "broker/default?http_scheme=http&x=",
        "broker?http_scheme=http",
        "broker#frag",
        "admin:pw@broker",
        "https://broker/path",
        "broker\\path",
        "bro ker",
        "[::1]x",
        "[not-ipv6]",
        "broker:http",
    ],
)
def test_factory_refuses_url_syntax_in_the_host(host: str) -> None:
    # A path or query in the host would land ahead of the connection's own
    # options, so it could switch a credentialed connection to plain http.
    with pytest.raises(ValueError, match="Pinot"):
        build_connection_string(
            _connection(host=host, user="admin", password="pw", http_scheme="https")
        )


@pytest.mark.parametrize("port", ["80a", "0", "65536", "8099/x"])
def test_factory_refuses_a_non_numeric_port(port: str) -> None:
    with pytest.raises(ValueError, match="Pinot port"):
        build_connection_string(_connection(port=port))


def test_port_field_wins_over_a_pasted_port() -> None:
    url = build_connection_string(_connection(host="broker:1234", port="8099"))
    assert url == "pinot://broker:8099/default"


def test_raw_plus_in_a_token_is_kept() -> None:
    """``parse_qs`` would read a base64 ``+`` as a space."""
    settings = _parse_connection_string("pinot://broker/default?token=ab+c%2Fd%25e")
    assert settings["token"] == "ab+c/d%e"


def test_factory_token_round_trips_exactly() -> None:
    token = "a+b/c=%2B"
    url = build_connection_string(_connection(password=token))
    assert _parse_connection_string(url)["token"] == token


def test_controller_defaults_to_the_broker_host() -> None:
    settings = _parse_connection_string("pinot://broker:8099/default")
    assert settings["controller_url"] == "http://broker:9000"


def test_bare_controller_host_takes_the_broker_scheme() -> None:
    settings = _parse_connection_string(
        "pinot://broker:8443/default?controller=ctl:9443"
    )
    assert settings["controller_url"] == "https://ctl:9443"


@pytest.mark.parametrize(
    "controller",
    ["https://admin:s3cret@ctl:9443", "ctl:9443/s3cret", "ftp://s3cret@ctl"],
)
def test_bad_controller_url_errors_leave_the_value_out(controller: str) -> None:
    with pytest.raises(ValueError, match="controller URL") as error:
        _parse_connection_string(
            f"pinot://broker:8443/default?controller={quote(controller, safe='')}"
        )
    assert "s3cret" not in str(error.value)


@pytest.mark.parametrize(
    "controller", ["https://admin:s3cret@ctl:9443", "admin:s3cret@ctl", "s3cret@ctl"]
)
def test_factory_rejects_credentials_in_the_controller_url(controller: str) -> None:
    with pytest.raises(ValueError, match="must not contain credentials") as error:
        build_connection_string(_connection(controller=controller))
    assert "s3cret" not in str(error.value)


@pytest.mark.parametrize("value", [False, "false", "0", "no", "off"])
def test_factory_turns_multistage_off(value: object) -> None:
    url = build_connection_string(_connection(multistage=value))
    assert url.endswith("?multistage=false")
    assert _parse_connection_string(url)["multistage"] is False


@pytest.mark.parametrize("value", [None, True, "true"])
def test_factory_leaves_multistage_on_by_default(value: object) -> None:
    url = build_connection_string(_connection(multistage=value))
    assert "multistage" not in url


def test_factory_rejects_a_non_boolean_multistage() -> None:
    with pytest.raises(ValueError, match="multistage must be a boolean"):
        build_connection_string(_connection(multistage="maybe"))


@pytest.mark.parametrize("value", [False, "false", "0", "no", "off"])
def test_factory_turns_certificate_checks_off(value: object) -> None:
    """A self-signed or private-CA cluster can be connected from the UI."""
    url = build_connection_string(_connection(verify_ssl=value))
    assert url.endswith("?verify_ssl=false")
    assert _parse_connection_string(url)["verify_ssl"] is False


@pytest.mark.parametrize("value", [None, True, "true", "", "  "])
def test_factory_checks_certificates_by_default(value: object) -> None:
    url = build_connection_string(_connection(verify_ssl=value))
    assert "verify_ssl" not in url
    assert _parse_connection_string(url)["verify_ssl"] is True


def test_factory_writes_both_flags_when_both_are_off() -> None:
    url = build_connection_string(_connection(multistage=False, verify_ssl=False))
    settings = _parse_connection_string(url)
    assert settings["multistage"] is False
    assert settings["verify_ssl"] is False


def test_factory_rejects_a_non_boolean_verify_ssl() -> None:
    with pytest.raises(ValueError, match="verify_ssl must be a boolean"):
        build_connection_string(_connection(verify_ssl="sometimes"))


@pytest.mark.parametrize(
    ("host", "port"),
    [("https://broker.example.com", 443), ("http://broker.example.com", 80)],
)
def test_pasted_scheme_without_a_port_means_the_scheme_port(
    host: str, port: int
) -> None:
    url = build_connection_string(_connection(host=host))
    assert url.startswith(f"pinot://broker.example.com:{port}/")


def test_bare_broker_host_keeps_the_broker_port() -> None:
    url = build_connection_string(_connection(host="broker.example.com"))
    assert url.startswith("pinot://broker.example.com:8099/")


@pytest.mark.parametrize("credentials", [{"password": "tok"}, {"user": "admin"}])
def test_pasted_http_with_credentials_needs_an_explicit_protocol(
    credentials: dict[str, str],
) -> None:
    with pytest.raises(ValueError, match="set Protocol to http"):
        build_connection_string(_connection(host="http://broker:8099", **credentials))


def test_pasted_http_with_credentials_and_protocol_http_is_kept() -> None:
    url = build_connection_string(
        _connection(host="http://broker:8099", password="tok", http_scheme="http")
    )
    assert "http_scheme=http" in url


def test_pasted_http_without_credentials_is_kept() -> None:
    url = build_connection_string(_connection(host="http://broker:8099"))
    assert url.endswith("?http_scheme=http")


@pytest.mark.parametrize("value", ["", "  "])
def test_factory_treats_a_blank_multistage_as_unset(value: str) -> None:
    assert "multistage" not in build_connection_string(_connection(multistage=value))


@pytest.mark.parametrize("flag", ["multistage", "verify_ssl"])
@pytest.mark.parametrize("value", ["enabled", "t", "maybe"])
def test_unrecognized_boolean_flags_are_rejected(flag: str, value: str) -> None:
    with pytest.raises(ValueError, match=f"{flag} must be true or false"):
        _parse_connection_string(f"pinot://broker?{flag}={value}")


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("true", True),
        ("ON", True),
        ("1", True),
        ("false", False),
        ("off", False),
        ("0", False),
    ],
)
def test_boolean_flags_accept_true_and_false_spellings(
    value: str, expected: bool
) -> None:
    assert (
        _parse_connection_string(f"pinot://broker?multistage={value}")["multistage"]
        is expected
    )


@pytest.mark.parametrize("path", ["/db/extra", "/db%2Fextra"])
def test_database_with_a_slash_is_rejected(path: str) -> None:
    with pytest.raises(ValueError, match="cannot contain '/'"):
        _parse_connection_string(f"pinot://broker{path}")


def test_database_defaults_to_default() -> None:
    assert _parse_connection_string("pinot://broker")["database"] == "default"


@pytest.mark.parametrize("database", [None, "", "  "])
def test_factory_defaults_a_blank_database(database: object) -> None:
    connection = _connection()
    if database is None:
        del connection["database"]
    else:
        connection["database"] = database
    url = build_connection_string(connection)
    assert url == "pinot://broker.example.com:8099/default"


@pytest.mark.parametrize(
    "url",
    [
        "pinot:///default",
        "mysql://broker/default",
        "pinot://broker/default?http_scheme=ftp",
        "pinot://u:p@broker/default?token=t",
        "pinot://broker/default?controller=http://ctl:9000/api",
    ],
)
def test_rejects_invalid_urls(url: str) -> None:
    with pytest.raises(ValueError):
        _parse_connection_string(url)


def test_credentials_imply_tls() -> None:
    for url in (
        "pinot://admin:pw@broker:8099/default",
        "pinot://broker:8099/default?token=TOKEN",
    ):
        settings = _parse_connection_string(url)
        assert settings["broker_url"] == "https://broker:8099"
        assert settings["controller_url"] == "https://broker:9000"


def test_without_credentials_the_default_ports_stay_cleartext() -> None:
    settings = _parse_connection_string("pinot://broker:8099/default")
    assert settings["broker_url"] == "http://broker:8099"
    assert settings["controller_url"] == "http://broker:9000"


def test_cleartext_with_credentials_needs_an_explicit_http_scheme() -> None:
    settings = _parse_connection_string(
        "pinot://admin:pw@broker:8099/default?http_scheme=http"
    )
    assert settings["broker_url"] == "http://broker:8099"
    assert settings["controller_url"] == "http://broker:9000"


def test_credentials_are_not_sent_to_an_http_controller() -> None:
    for url in (
        "pinot://admin:pw@broker:8099/default?controller=http://ctl:9000",
        "pinot://broker:443/default?token=T&controller=http://ctl:9000",
        "pinot://admin:pw@broker/default?http_scheme=https&controller=http://ctl",
    ):
        with pytest.raises(ValueError, match="cleartext"):
            _parse_connection_string(url)


def test_parser_errors_never_echo_the_url() -> None:
    """The registry logs exception text verbatim, so it must hold no secret."""
    for url in ("pinot:///default?token=SECRET", "pinotx://u:SECRET@broker/default"):
        with pytest.raises(ValueError) as error:
            _parse_connection_string(url)
        assert "SECRET" not in str(error.value)


def test_encoded_parameter_names_are_not_accepted() -> None:
    """``%74oken`` would dodge the log redaction that looks for ``token=``."""
    settings = _parse_connection_string("pinot://broker/default?%74oken=SECRET")
    assert settings["token"] is None


def test_ipv6_hosts_keep_their_brackets() -> None:
    settings = _parse_connection_string("pinot://[::1]:8099/default")
    assert settings["broker_url"] == "http://[::1]:8099"
    assert settings["controller_url"] == "http://[::1]:9000"
    httpx.URL(settings["broker_url"])  # parses


@pytest.mark.parametrize(
    "name", ["token", "%74oken", "TOKEN", "%54oken", "to\tken", "tok\r\nen"]
)
def test_redact_masks_encoded_token_names(name: str) -> None:
    redacted = redact_connection_string(
        f"pinot://broker/default?{name}=SECRET&http_scheme=ftp"
    )
    assert "SECRET" not in redacted
    assert "http_scheme=ftp" in redacted


def test_failed_connector_log_never_holds_the_token(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A bad URL is logged in full by the registry; the token must not be."""
    from auto_ontology.connectors.registry import create_connector

    with pytest.raises(ValueError):
        create_connector("pinot://broker/default?%74oken=SECRET&http_scheme=ftp")
    assert caplog.records
    assert "SECRET" not in caplog.text


def test_redact_masks_a_controller_url_with_credentials() -> None:
    redacted = redact_connection_string(
        "pinot://broker/default?controller=https%3A%2F%2Fadmin%3As3cret%40ctl"
        "&http_scheme=https"
    )
    assert "s3cret" not in redacted
    assert "http_scheme=https" in redacted


def test_redact_masks_a_secret_in_the_controller_path() -> None:
    redacted = redact_connection_string(
        "pinot://broker/default?controller=ctl%3A9443%2Fs3cret"
    )
    assert "s3cret" not in redacted


def test_redact_keeps_whitespace_in_the_logged_string() -> None:
    """Only the name is matched without tabs; the string is logged as given."""
    url = "trino://user@host:443/catalog?source=a\tb"
    assert redact_connection_string(url) == url


@pytest.mark.parametrize(
    ("host", "scheme"), [("https://broker", "http"), ("http://broker", "https")]
)
def test_factory_rejects_a_protocol_that_contradicts_the_pasted_scheme(
    host: str, scheme: str
) -> None:
    with pytest.raises(ValueError, match="make them match"):
        build_connection_string(
            _connection(host=host, http_scheme=scheme, password="token")
        )


def test_factory_accepts_a_protocol_that_matches_the_pasted_scheme() -> None:
    url = build_connection_string(
        _connection(host="https://broker", http_scheme="HTTPS")
    )
    assert "http_scheme=https" in url


def test_failed_connector_log_never_holds_controller_credentials(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from auto_ontology.connectors.registry import create_connector

    with pytest.raises(ValueError):
        create_connector(
            "pinot://broker/default?controller=https%3A%2F%2Fadmin%3As3cret%40ctl"
        )
    assert caplog.records
    assert "s3cret" not in caplog.text


def test_redact_masks_the_token() -> None:
    redacted = redact_connection_string(
        "pinot://broker:8099/default?token=SECRET&http_scheme=https"
    )
    assert "SECRET" not in redacted
    assert "http_scheme=https" in redacted


# ----------------------------------------------------------------------
# Execution
# ----------------------------------------------------------------------


def test_execute_decodes_the_result_table() -> None:
    db, cluster = _database()
    cluster.queue(
        _result(
            [("city", "STRING"), ("n", "LONG"), ("ts", "TIMESTAMP")],
            [["SF", 3, "2026-01-02 03:04:05.0"], ["NY", 1, "2026-01-03 00:00:00.0"]],
        )
    )
    frame = db.execute('SELECT city, n, ts FROM "trips"')
    assert list(frame.columns) == ["city", "n", "ts"]
    assert frame["n"].tolist() == [3, 1]
    assert pd.api.types.is_datetime64_any_dtype(frame["ts"])
    assert cluster.queries[-1]["sql"] == 'SELECT city, n, ts FROM "trips"'


def test_repeated_timestamp_column_names_are_each_parsed() -> None:
    db, cluster = _database()
    cluster.queue(
        _result(
            [("ts", "TIMESTAMP"), ("ts", "TIMESTAMP")],
            [["2026-01-02 03:04:05.0", "2026-01-03 00:00:00.0"]],
        )
    )
    frame = db.execute("SELECT ts, ts FROM t")
    assert list(frame.columns) == ["ts", "ts"]
    assert all(pd.api.types.is_datetime64_any_dtype(frame.iloc[:, i]) for i in range(2))


def test_multistage_engine_is_on_by_default() -> None:
    db, cluster = _database()
    db.execute("SELECT 1")
    assert cluster.queries[-1]["queryOptions"] == "useMultistageEngine=true"


def test_multistage_can_be_turned_off() -> None:
    db, cluster = _database("pinot://broker.example.com:8099/default?multistage=false")
    db.execute("SELECT 1")
    # Explicit, since a broker may be configured to default to multi-stage.
    assert cluster.queries[-1]["queryOptions"] == "useMultistageEngine=false"


def test_timeout_travels_as_a_query_option() -> None:
    db, cluster = _database()
    db.execute("SELECT 1", timeout_s=2.5)
    assert cluster.queries[-1]["queryOptions"] == (
        "useMultistageEngine=true;timeoutMs=2500"
    )


def test_empty_result_is_an_empty_frame() -> None:
    db, cluster = _database()
    cluster.queue({"exceptions": [], "numDocsScanned": 0})
    assert db.execute("SELECT 1").empty


def test_parameters_are_refused() -> None:
    db, _ = _database()
    with pytest.raises(ValueError):
        db.execute("SELECT ?", [1])


def test_exceptions_alongside_rows_fail_the_statement() -> None:
    """A broker that lost a server still answers 200 with the rows it has."""
    db, cluster = _database()
    body = _result([("n", "LONG")], [[1]])
    body["exceptions"] = [{"errorCode": 200, "message": "QueryExecutionError:\nat x"}]
    cluster.queue(body)
    with pytest.raises(PinotError, match=r"\[200\] QueryExecutionError:$"):
        db.execute("SELECT n FROM t")


def test_partial_result_fails_the_statement() -> None:
    db, cluster = _database()
    body = _result([("n", "LONG")], [[1]])
    body["partialResult"] = True
    cluster.queue(body)
    with pytest.raises(PinotError, match="partial result"):
        db.execute("SELECT n FROM a JOIN b ON a.id = b.id")


@pytest.mark.parametrize(
    ("flags", "named"),
    [
        ({"maxRowsInJoinReached": True}, "maxRowsInJoinReached"),
        (
            {"partialResult": True, "maxRowsInWindowReached": True},
            "maxRowsInWindowReached",
        ),
        (
            {"partialResult": True, "maxRowsInDistinctReached": True},
            "maxRowsInDistinctReached",
        ),
        (
            {"partialResult": True, "earlyTerminationReasons": ["TIMEOUT"]},
            "earlyTerminationReasons",
        ),
        # The group limit plus another limit: the other one still fails it.
        (
            {
                "partialResult": True,
                "numGroupsLimitReached": True,
                "maxRowsInJoinReached": True,
            },
            "maxRowsInJoinReached",
        ),
    ],
)
def test_limit_flags_fail_the_statement(flags: dict[str, Any], named: str) -> None:
    db, cluster = _database()
    body = _result([("n", "LONG")], [[1]])
    body.update(flags)
    cluster.queue(body)
    with pytest.raises(PinotError, match="partial result") as error:
        db.execute("SELECT n, COUNT(*) FROM t GROUP BY n")
    assert named in str(error.value)


@pytest.mark.parametrize(
    "flags",
    [
        # Pinot sets partialResult for the group limit too.
        {"partialResult": True, "numGroupsLimitReached": True},
        # Pinot 1.0 single-stage: only the group-limit flag.
        {"numGroupsLimitReached": True},
    ],
)
def test_group_limit_returns_the_rows_with_a_warning(
    flags: dict[str, bool], caplog: pytest.LogCaptureFixture
) -> None:
    """The groups Pinot kept are usable, and rewriting the SQL rarely helps."""
    db, cluster = _database()
    body = _result([("city", "STRING"), ("n", "LONG")], [["a", 3], ["b", 2]])
    body.update(flags)
    cluster.queue(body)
    sql = "SELECT city, COUNT(*) FROM trips WHERE city <> 'secret' GROUP BY city"
    frame = db.execute(sql)
    assert frame["city"].tolist() == ["a", "b"]
    warnings = [r for r in caplog.records if "numGroupsLimit" in r.getMessage()]
    assert len(warnings) == 1
    assert "secret" not in warnings[0].getMessage()


def test_complete_result_with_false_flags_is_returned() -> None:
    db, cluster = _database()
    body = _result([("n", "LONG")], [[1]])
    body.update(
        partialResult=False,
        numGroupsLimitReached=False,
        # Only a warning: every group is still in the result.
        numGroupsWarningLimitReached=True,
    )
    cluster.queue(body)
    assert db.execute("SELECT n FROM t")["n"].tolist() == [1]


@pytest.mark.parametrize("code", [240, 250, 400])
def test_timeout_codes_are_statement_timeouts(code: int) -> None:
    db, cluster = _database()
    cluster.queue(
        {"exceptions": [{"errorCode": code, "message": "timed out"}]}, status=408
    )
    with pytest.raises(StatementTimeout):
        db.execute("SELECT 1", timeout_s=5)


@pytest.mark.parametrize("status", [401, 403, 500, 503])
def test_rejected_credentials_and_broker_failures_are_infrastructure(
    status: int,
) -> None:
    """A rewritten query cannot fix these, so text-to-SQL must not retry them."""
    db, cluster = _database()
    cluster.queue({"code": status, "error": "nope"}, status=status)
    with pytest.raises(PinotError) as error:
        db.execute("SELECT 1")
    assert f"HTTP {status}" in str(error.value)
    assert is_infrastructure_error(str(error.value), "SELECT 1")


def test_a_bad_request_without_exceptions_is_not_infrastructure() -> None:
    db, cluster = _database()
    cluster.queue({"code": 400, "error": "bad"}, status=400)
    with pytest.raises(PinotError) as error:
        db.execute("SELECT 1")
    assert not is_infrastructure_error(str(error.value), "SELECT 1")


def test_timeout_code_without_a_cap_is_an_ordinary_error() -> None:
    db, cluster = _database()
    cluster.queue({"exceptions": [{"errorCode": 250, "message": "timed out"}]})
    with pytest.raises(PinotError):
        db.execute("SELECT 1")


def test_client_read_timeout_with_a_cap_is_a_statement_timeout() -> None:
    db, _ = _database()

    def stall(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("stalled", request=request)

    db._client = httpx.Client(transport=httpx.MockTransport(stall))
    with pytest.raises(StatementTimeout):
        db.execute("SELECT 1", timeout_s=1)


def test_uncapped_read_timeout_is_a_client_timeout_not_an_outage() -> None:
    """No statement cap was set, so it is not a StatementTimeout; a slow query
    must not be reported as an unreachable cluster either."""
    db, _ = _database()

    def stall(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("stalled", request=request)

    db._client = httpx.Client(transport=httpx.MockTransport(stall))
    with pytest.raises(PinotError, match="client read timeout") as error:
        db.execute("SELECT 1")
    assert not isinstance(error.value, StatementTimeout)
    assert not is_infrastructure_error(str(error.value), "SELECT 1")


def test_single_stage_warns_on_a_possible_implicit_limit(
    caplog: pytest.LogCaptureFixture,
) -> None:
    db, cluster = _database("pinot://broker.example.com:8099/default?multistage=false")
    for sql in ("SELECT city FROM trips", "SELECT city FROM trips LIMIT 10"):
        cluster.queue(_result([("city", "STRING")], [[str(i)] for i in range(10)]))
        db.execute(sql)
    warnings = [r for r in caplog.records if "implicit LIMIT" in r.getMessage()]
    assert len(warnings) == 1
    # The statement is identified, not logged: its literals can be user data.
    message = warnings[0].getMessage()
    assert "SELECT" not in message
    assert message.endswith("chars)")


def test_single_stage_keeps_rows_when_sqlglot_cannot_tokenize() -> None:
    # An unterminated literal raises sqlglot's TokenError, which is not a
    # ParseError. The broker's answer must still come back.
    db, cluster = _database("pinot://broker.example.com:8099/default?multistage=false")
    # Ten rows, the implicit cap, so the LIMIT check parses the SQL.
    cluster.queue(_result([("city", "STRING")], [[str(i)] for i in range(10)]))
    frame = db.execute("SELECT city FROM trips WHERE city = 'a")
    assert len(frame) == 10


def test_unreachable_broker_reads_as_infrastructure() -> None:
    db, _ = _database()

    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("All connection attempts failed", request=request)

    db._client = httpx.Client(transport=httpx.MockTransport(refuse))
    with pytest.raises(PinotError) as error:
        db.execute("SELECT 1")
    assert is_infrastructure_error(error.value, "SELECT 1")


def test_unavailable_servers_read_as_infrastructure() -> None:
    db, cluster = _database()
    cluster.queue({"exceptions": [{"errorCode": 427, "message": "1 servers"}]})
    with pytest.raises(PinotError) as error:
        db.execute("SELECT 1")
    assert is_infrastructure_error(error.value, "SELECT 1")


def test_sql_errors_do_not_read_as_infrastructure() -> None:
    db, cluster = _database()
    cluster.queue(
        {"exceptions": [{"errorCode": 710, "message": "Unknown column: nope"}]},
        status=400,
    )
    with pytest.raises(PinotError) as error:
        db.execute("SELECT nope FROM t")
    assert not is_infrastructure_error(error.value, "SELECT nope FROM t")


def test_non_json_error_response_is_reported() -> None:
    db, cluster = _database()
    cluster.broker_responses.append(httpx.Response(502, text="Bad Gateway"))
    with pytest.raises(PinotError, match="HTTP 502"):
        db.execute("SELECT 1")


# ----------------------------------------------------------------------
# Authentication and database scoping
# ----------------------------------------------------------------------


def _sent(cluster: _FakeCluster, header: str) -> set[str | None]:
    return {request.headers.get(header) for request in cluster.requests}


def test_basic_auth_reaches_broker_and_controller() -> None:
    db, cluster = _database(user="admin", password="pw", http_scheme="http")
    db.ping()
    expected = "Basic " + base64.b64encode(b"admin:pw").decode()
    assert _sent(cluster, "authorization") == {expected}
    assert {r.url.port for r in cluster.requests} == {8099, 9000}


def test_token_is_sent_as_bearer() -> None:
    db, cluster = _database(password="TOKEN", http_scheme="http")
    db.ping()
    assert _sent(cluster, "authorization") == {"Bearer TOKEN"}


def test_default_database_sends_no_header() -> None:
    db, cluster = _database()
    db.ping()
    assert _sent(cluster, "database") == {None}


def test_named_database_is_sent_as_a_header() -> None:
    db, cluster = _database(database="analytics")
    db.ping()
    assert _sent(cluster, "database") == {"analytics"}


def test_single_stage_ping_counts_a_table_instead_of_select_1() -> None:
    """Pinot 1.4's single-stage engine rejects a table-free ``SELECT 1``."""
    db, cluster = _database("pinot://broker.example.com:8099/default?multistage=false")
    cluster.tables = ["trips"]
    db.ping()
    assert cluster.queries == [
        {
            "sql": 'SELECT COUNT(*) FROM "trips"',
            "queryOptions": "useMultistageEngine=false",
        }
    ]


def test_single_stage_ping_without_tables_reads_broker_health() -> None:
    db, cluster = _database("pinot://broker.example.com:8099/default?multistage=false")
    db.ping()
    assert cluster.queries == []
    assert cluster.requests[-1].url.path == "/health"


@pytest.mark.parametrize("status", [302, 307, 503])
def test_single_stage_ping_requires_a_successful_health_response(status: int) -> None:
    # A redirect to a login page is not a healthy broker.
    db, cluster = _database("pinot://broker.example.com:8099/default?multistage=false")
    cluster.health_status = status
    with pytest.raises(PinotError, match="unhealthy"):
        db.ping()


def test_ping_fails_when_the_controller_is_down() -> None:
    db, cluster = _database()
    cluster.controller_status = 503
    with pytest.raises(PinotError, match="controller"):
        db.ping()


def test_multistage_ping_probes_the_broker_before_the_controller() -> None:
    """A wrong controller must not hide whether the broker answers."""
    db, cluster = _database()
    cluster.controller_status = 503
    with pytest.raises(PinotError, match="controller"):
        db.ping()
    assert cluster.queries == [
        {"sql": "SELECT 1", "queryOptions": "useMultistageEngine=true"}
    ]


def _refuse_controller(db: PinotDatabase, cluster: _FakeCluster) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        if ":9000" in str(request.url):
            raise httpx.ConnectError("TLS handshake failed", request=request)
        if request.url.path == "/query/sql":
            # The broker answers on whichever scheme the settings chose.
            return httpx.Response(200, json=_result([("1", "INT")], [[1]]))
        return cluster.handle(request)

    db._client = httpx.Client(transport=httpx.MockTransport(handle))


def test_unreachable_inferred_controller_names_the_controller_setting() -> None:
    # With a token the inferred controller is https://, while a stock
    # controller serves plain http on 9000.
    db, cluster = _database(password="tok")
    _refuse_controller(db, cluster)
    with pytest.raises(PinotError) as error:
        db.ping()
    message = str(error.value)
    assert "https://broker.example.com:9000" in message
    assert "controller=" in message and "http_scheme=http" in message


def test_unreachable_explicit_controller_has_no_hint() -> None:
    db, cluster = _database(
        "pinot://broker.example.com:8099/default?controller=controller.example.com:9000"
    )
    _refuse_controller(db, cluster)
    with pytest.raises(PinotError) as error:
        db.ping()
    assert "controller=" not in str(error.value)


# ----------------------------------------------------------------------
# Introspection
# ----------------------------------------------------------------------


def _trips_schema(null_handling: bool = False) -> dict[str, Any]:
    return {
        "schemaName": "trips",
        "enableColumnBasedNullHandling": null_handling,
        "primaryKeyColumns": ["trip_id", "city"],
        "dimensionFieldSpecs": [
            {"name": "trip_id", "dataType": "STRING", "notNull": True},
            {"name": "city", "dataType": "STRING"},
            {"name": "tags", "dataType": "STRING", "singleValueField": False},
        ],
        "metricFieldSpecs": [{"name": "fare", "dataType": "DOUBLE"}],
        "dateTimeFieldSpecs": [
            {
                "name": "ts",
                "dataType": "TIMESTAMP",
                "format": "1:MILLISECONDS:TIMESTAMP",
                "granularity": "1:MILLISECONDS",
            }
        ],
    }


def test_get_tables_lists_logical_tables() -> None:
    db, cluster = _database()
    cluster.tables = ["trips", "airports"]
    cluster.schemas = {"trips": _trips_schema(), "airports": _trips_schema()}
    frame = db.get_tables()
    assert frame.to_dict("records") == [
        {
            "table_schema": "default",
            "table_name": "airports",
            "table_type": str(TableTypes.BASE_TABLE),
        },
        {
            "table_schema": "default",
            "table_name": "trips",
            "table_type": str(TableTypes.BASE_TABLE),
        },
    ]


def test_named_database_prefix_is_stripped() -> None:
    db, cluster = _database(database="analytics")
    cluster.tables = ["analytics.trips"]
    cluster.schemas["trips"] = _trips_schema()
    assert db.get_tables()["table_name"].tolist() == ["trips"]


def test_get_columns_reads_every_field_spec_in_order() -> None:
    db, cluster = _database()
    cluster.tables = ["trips"]
    cluster.schemas["trips"] = _trips_schema()
    frame = db.get_columns()
    assert frame["column_name"].tolist() == ["trip_id", "city", "tags", "fare", "ts"]
    assert frame["data_type"].tolist() == [
        "STRING",
        "STRING",
        "STRING_ARRAY",
        "DOUBLE",
        "TIMESTAMP",
    ]
    assert frame["ordinal_position"].tolist() == [1, 2, 3, 4, 5]
    assert set(frame["table_schema"]) == {"default"}


def test_legacy_time_field_spec_is_a_column() -> None:
    db, cluster = _database()
    cluster.tables = ["legacy"]
    cluster.schemas["legacy"] = {
        "schemaName": "legacy",
        "dimensionFieldSpecs": [{"name": "city", "dataType": "STRING"}],
        "metricFieldSpecs": [{"name": "fare", "dataType": "DOUBLE"}],
        "timeFieldSpec": {
            "incomingGranularitySpec": {
                "name": "epoch_s",
                "dataType": "LONG",
                "timeType": "SECONDS",
            },
            "outgoingGranularitySpec": {
                "name": "days",
                "dataType": "INT",
                "timeType": "DAYS",
            },
        },
        "dateTimeFieldSpecs": [{"name": "ts", "dataType": "TIMESTAMP"}],
    }
    frame = db.get_columns()
    assert frame["column_name"].tolist() == ["city", "fare", "days", "ts"]
    assert frame["data_type"].tolist() == ["STRING", "DOUBLE", "INT", "TIMESTAMP"]
    assert frame["ordinal_position"].tolist() == [1, 2, 3, 4]


def test_time_column_in_both_specs_is_one_column() -> None:
    db, cluster = _database()
    cluster.tables = ["migrated"]
    cluster.schemas["migrated"] = {
        "schemaName": "migrated",
        "dimensionFieldSpecs": [{"name": "city", "dataType": "STRING"}],
        "timeFieldSpec": {
            "incomingGranularitySpec": {"name": "ts", "dataType": "LONG"}
        },
        "dateTimeFieldSpecs": [{"name": "ts", "dataType": "TIMESTAMP"}],
    }
    frame = db.get_columns()
    assert frame[["column_name", "data_type"]].values.tolist() == [
        ["city", "STRING"],
        ["ts", "TIMESTAMP"],
    ]
    assert frame["ordinal_position"].tolist() == [1, 2]


def test_legacy_time_field_falls_back_to_incoming_spec() -> None:
    db, cluster = _database()
    cluster.tables = ["legacy"]
    cluster.schemas["legacy"] = {
        "schemaName": "legacy",
        "timeFieldSpec": {
            "incomingGranularitySpec": {"name": "epoch_s", "dataType": "LONG"}
        },
    }
    assert db.get_columns()[["column_name", "data_type"]].values.tolist() == [
        ["epoch_s", "LONG"]
    ]


def test_nullability_is_unknown_without_null_handling() -> None:
    db, cluster = _database()
    cluster.tables = ["trips"]
    cluster.schemas["trips"] = _trips_schema(null_handling=False)
    assert db.get_columns()["is_nullable"].isna().all()


def test_nullability_follows_not_null_with_null_handling() -> None:
    db, cluster = _database()
    cluster.tables = ["trips"]
    cluster.schemas["trips"] = _trips_schema(null_handling=True)
    assert db.get_columns()["is_nullable"].tolist() == [False, True, True, True, True]


def test_table_without_a_schema_is_dropped_from_tables_and_columns() -> None:
    """Listing a table with no columns would fail ingestion's coverage check."""
    db, cluster = _database()
    cluster.tables = ["trips", "orphan"]
    cluster.schemas["trips"] = _trips_schema()
    assert db.get_tables()["table_name"].tolist() == ["trips"]
    assert set(db.get_columns()["table_name"]) == {"trips"}


def test_table_with_a_forbidden_schema_is_dropped() -> None:
    """Pinot authorizes each schema on its own; one denial keeps the rest."""
    db, cluster = _database()
    cluster.tables = ["trips", "secret"]
    cluster.schemas["trips"] = _trips_schema()
    cluster.schema_statuses["secret"] = 403
    assert db.get_tables()["table_name"].tolist() == ["trips"]


def test_schema_with_no_named_fields_is_dropped() -> None:
    db, cluster = _database()
    cluster.tables = ["trips", "empty"]
    cluster.schemas["trips"] = _trips_schema()
    cluster.schemas["empty"] = {}
    assert db.get_tables()["table_name"].tolist() == ["trips"]
    assert set(db.get_columns()["table_name"]) == {"trips"}


def test_listing_failure_is_still_fatal() -> None:
    db, cluster = _database()
    cluster.controller_status = 403
    with pytest.raises(PinotError, match="HTTP 403"):
        db.get_tables()


def test_controller_redirect_is_rejected() -> None:
    db, cluster = _database()
    cluster.controller_status = 302
    with pytest.raises(PinotError, match="HTTP 302"):
        db.get_tables()


def test_broker_redirect_with_a_json_body_is_rejected() -> None:
    db, cluster = _database()
    cluster.queue({}, status=302)
    with pytest.raises(PinotError, match="HTTP 302"):
        db.execute("SELECT 1")


def test_no_describable_table_raises_rather_than_ingesting_nothing() -> None:
    db, cluster = _database()
    cluster.tables = ["orphan"]
    with pytest.raises(PinotError, match="schema for none"):
        db.get_tables()


def test_table_filter_skips_schema_calls_for_excluded_tables() -> None:
    """An excluded table is never described, so it cannot fail the pass."""
    from auto_ontology.catalog.table_filter import from_connection

    db, cluster = _database()
    db.table_filter = from_connection({"table_deny_regex": "^broken$"})
    cluster.tables = ["trips", "broken"]
    cluster.schemas["trips"] = _trips_schema()
    cluster.schema_statuses["broken"] = 500
    assert db.get_tables()["table_name"].tolist() == ["trips"]
    paths = [request.url.path for request in cluster.requests]
    assert "/tables/broken/schema" not in paths


def test_close_does_not_wait_for_introspection_in_flight() -> None:
    """Introspection holds its lock across slow controller calls."""
    import threading

    db, _ = _database()
    closed = threading.Event()
    with db._lock:
        worker = threading.Thread(target=lambda: (db.close(), closed.set()))
        worker.start()
        assert closed.wait(5), "close() waited for the introspection lock"
    worker.join(5)
    assert db._client is None


def test_introspection_cut_by_close_is_not_cached() -> None:
    db, cluster = _database()
    cluster.tables = ["trips"]
    cluster.schemas["trips"] = _trips_schema()

    def close_mid_pass(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/schema"):
            db.close()
        return cluster.handle(request)

    db._client = httpx.Client(transport=httpx.MockTransport(close_mid_pass))
    assert db.get_tables()["table_name"].tolist() == ["trips"]
    assert db._introspection is None


def test_close_drops_cached_schemas() -> None:
    db, cluster = _database()
    cluster.tables = ["trips"]
    cluster.schemas["trips"] = _trips_schema()
    db.get_tables()
    db.close()
    db._client = httpx.Client(transport=httpx.MockTransport(cluster.handle))
    cluster.tables = ["trips", "rides"]
    cluster.schemas["rides"] = _trips_schema()
    assert db.get_tables()["table_name"].tolist() == ["rides", "trips"]


def test_queries_do_not_wait_for_introspection() -> None:
    """Introspection holds its lock across controller calls; a query must not."""
    import threading

    db, cluster = _database()
    finished = threading.Event()
    with db._lock:
        worker = threading.Thread(
            target=lambda: (db.execute("SELECT 1"), finished.set())
        )
        worker.start()
        assert finished.wait(5), "execute() blocked on the introspection lock"
    worker.join()


def test_introspection_lists_and_describes_once() -> None:
    db, cluster = _database()
    cluster.tables = ["trips"]
    cluster.schemas["trips"] = _trips_schema()
    db.get_tables()
    db.get_columns()
    db.get_pks()
    paths = [request.url.path for request in cluster.requests]
    assert paths == ["/tables", "/tables/trips/schema"]


def test_get_pks_reports_upsert_keys_in_order() -> None:
    db, cluster = _database()
    cluster.tables = ["trips"]
    cluster.schemas["trips"] = _trips_schema()
    assert db.get_pks().to_dict("records") == [
        {
            "table_schema": "default",
            "table_name": "trips",
            "column_name": "trip_id",
            "ordinal_position": 1,
        },
        {
            "table_schema": "default",
            "table_name": "trips",
            "column_name": "city",
            "ordinal_position": 2,
        },
    ]


@pytest.mark.parametrize(
    ("method", "columns"),
    [
        (
            PinotDatabase.get_fks,
            [
                "table_schema",
                "table_name",
                "column_name",
                "referenced_schema",
                "referenced_table",
                "referenced_column",
            ],
        ),
        (
            PinotDatabase.get_views,
            ["table_schema", "table_name", "view_definition"],
        ),
        (PinotDatabase.get_queries, ["end_time", "query_text"]),
    ],
)
def test_unsupported_metadata_is_correctly_shaped_and_empty(
    method: Callable[[PinotDatabase], pd.DataFrame], columns: list[str]
) -> None:
    db, cluster = _database()
    frame = method(db)
    assert frame.empty
    assert list(frame.columns) == columns
    assert cluster.requests == []


def test_qualify_uses_a_named_database_as_schema() -> None:
    db, _ = _database(database="analytics")
    assert db.qualify("analytics", "trips") == '"analytics"."trips"'


def test_qualify_leaves_default_bare_for_pre_database_clusters() -> None:
    db, _ = _database()
    assert db.qualify("default", "trips") == '"trips"'


def test_empty_cluster_returns_shaped_frames() -> None:
    db, _ = _database()
    assert list(db.get_tables().columns) == [
        "table_schema",
        "table_name",
        "table_type",
    ]
    assert db.get_columns().empty
    assert db.get_pks().empty
