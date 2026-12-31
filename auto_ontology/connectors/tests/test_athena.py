# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Athena connector tests.

Everything here is AWS-free: the connector is exercised against a fake Athena
client, so no account, workgroup or bucket has to exist.
"""

from __future__ import annotations

import enum
import logging
import sys
import traceback
import uuid
from collections.abc import Iterator
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch
from urllib.parse import quote

import numpy as np
import pandas as pd
import pytest
from botocore import exceptions as botocore_exceptions
from botocore.exceptions import (
    ClientError,
    ConnectionClosedError,
    ConnectTimeoutError,
    CredentialRetrievalError,
    EndpointConnectionError,
    HTTPClientError,
    MetadataRetrievalError,
    NoCredentialsError,
    PartialCredentialsError,
    ProfileNotFound,
    ProxyConnectionError,
    ReadTimeoutError,
    RefreshWithMFAUnsupportedError,
    SSLError,
    SSOError,
    SSOTokenLoadError,
    TokenRetrievalError,
    UnauthorizedSSOTokenError,
    UnknownServiceError,
)
from sqlglot import exp

from auto_ontology.connectors import athena
from auto_ontology.connectors.athena import (
    AthenaDatabase,
    AthenaQueryError,
    _literal,
    _parse_connection_string,
    _qualified,
    _quoted_identifier,
    _quoted_literal,
)
from auto_ontology.connectors.base import StatementTimeout
from auto_ontology.connectors.connection_string_factory import build_connection_string
from auto_ontology.connectors.db_errors import (
    is_infrastructure_error,
    is_resource_exhausted,
)
from auto_ontology.connectors.registry import (
    CONNECTOR_REGISTRY,
    redact_connection_string,
)

URL = "athena://us-east-1/AwsDataCatalog"
# Query history is opt-in; the history tests ask for it.
HISTORY_URL = URL + "?include_query_history=true"
MARKER = "-- auto-ontology\n"


def _connection(**overrides: object) -> dict[str, object]:
    connection: dict[str, object] = {
        "type": "athena",
        "region": "us-east-1",
        "database": "AwsDataCatalog",
        "user": "AKIAEXAMPLE",
        "password": "secret",
    }
    connection.update(overrides)
    return connection


# ----------------------------------------------------------------------
# Fake client
# ----------------------------------------------------------------------


def _page(
    columns: list[tuple[str, str]],
    rows: list[list[str | None]],
    *,
    header: bool = True,
) -> dict[str, Any]:
    """One ``GetQueryResults`` page, shaped the way Athena returns it."""
    cells = [[name for name, _ in columns]] if header else []
    cells += rows
    return {
        "ResultSet": {
            "Rows": [
                {
                    "Data": [
                        {} if value is None else {"VarCharValue": value}
                        for value in row
                    ]
                }
                for row in cells
            ],
            "ResultSetMetadata": {
                "ColumnInfo": [{"Name": name, "Type": kind} for name, kind in columns]
            },
        }
    }


class _FakePaginator:
    def __init__(self, client: "_FakeAthena", operation: str) -> None:
        self._client = client
        self._operation = operation

    def paginate(self, **arguments: Any) -> list[dict[str, Any]]:
        self._client.paginated.append((self._operation, arguments))
        if self._operation == "get_query_results":
            return self._client.pages
        workgroup = arguments["WorkGroup"]
        if workgroup in self._client.history_errors:
            raise self._client.history_errors[workgroup]
        return [
            {"QueryExecutionIds": ids}
            for ids in self._client.history.get(workgroup, [])
        ]


class _FakeAthena:
    def __init__(self) -> None:
        self.started: list[dict[str, Any]] = []
        self.stopped: list[str] = []
        self.paginated: list[tuple[str, dict[str, Any]]] = []
        self.batches: list[list[str]] = []
        # States returned by successive polls; the last one repeats.
        self.states: list[str] = ["SUCCEEDED"]
        self.statement_type = "DML"
        self.status: dict[str, Any] = {}
        self.pages: list[dict[str, Any]] = [_page([("x", "integer")], [])]
        self.history: dict[str, list[list[str]]] = {}
        self.history_errors: dict[str, Exception] = {}
        self.executions: dict[str, dict[str, Any]] = {}
        self.stop_error: Exception | None = None
        self.closed = False

    def start_query_execution(self, **request: Any) -> dict[str, str]:
        self.started.append(request)
        return {"QueryExecutionId": f"q{len(self.started)}"}

    def get_query_execution(self, QueryExecutionId: str) -> dict[str, Any]:
        state = self.states.pop(0) if len(self.states) > 1 else self.states[0]
        return {
            "QueryExecution": {
                "QueryExecutionId": QueryExecutionId,
                "StatementType": self.statement_type,
                "Status": {"State": state, **self.status},
            }
        }

    def stop_query_execution(self, QueryExecutionId: str) -> None:
        self.stopped.append(QueryExecutionId)
        if self.stop_error is not None:
            raise self.stop_error

    def get_paginator(self, operation: str) -> _FakePaginator:
        return _FakePaginator(self, operation)

    def batch_get_query_execution(self, QueryExecutionIds: list[str]) -> dict[str, Any]:
        self.batches.append(list(QueryExecutionIds))
        return {
            "QueryExecutions": [self.executions[name] for name in QueryExecutionIds]
        }

    def close(self) -> None:
        self.closed = True


def _wire(database: AthenaDatabase) -> _FakeAthena:
    """Attach a fake client so no AWS call is ever made."""
    fake = _FakeAthena()
    database._athena = fake  # noqa: SLF001 - test double for boto3
    return fake


@pytest.fixture(autouse=True)
def _no_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(athena, "_sleep", lambda seconds: None)
    # A profile named in the environment has to exist for ``boto3`` to build a
    # client, even one that is given its own key pair.
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    monkeypatch.delenv("AWS_DEFAULT_PROFILE", raising=False)


class _Clock:
    """Stands in for the ``time`` module: sleeping is what moves it forward."""

    def __init__(self) -> None:
        # Starts at zero so that elapsed time is exact in floating point.
        self.now = 0.0
        self.slept: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    fake = _Clock()
    monkeypatch.setattr(athena, "time", fake)
    monkeypatch.setattr(athena, "_sleep", fake.sleep)
    return fake


# ----------------------------------------------------------------------
# Connection string
# ----------------------------------------------------------------------


def test_athena_is_registered() -> None:
    assert CONNECTOR_REGISTRY["athena"] is AthenaDatabase


def test_host_is_the_region() -> None:
    assert _parse_connection_string(URL)["region"] == "us-east-1"


def test_a_service_endpoint_is_reduced_to_its_region() -> None:
    settings = _parse_connection_string("athena://athena.eu-west-1.amazonaws.com")

    assert settings["region"] == "eu-west-1"


@pytest.mark.parametrize(
    "host",
    ["athena-fips.us-gov-west-1.amazonaws.com", "athena-fips.us-east-1.api.aws"],
)
def test_a_fips_endpoint_as_the_host_is_refused(host: str) -> None:
    """Reduced to its region, it would connect to the regular endpoint."""
    with pytest.raises(ValueError, match="FIPS") as caught:
        _parse_connection_string(f"athena://{host}")

    assert "endpoint_url=https://" in str(caught.value)
    assert host not in str(caught.value)


def test_catalog_and_workgroup_have_defaults() -> None:
    settings = _parse_connection_string("athena://us-east-1")

    assert settings["catalog"] == "AwsDataCatalog"
    assert settings["workgroup"] == "primary"
    assert settings["output_location"] is None


def test_catalog_comes_from_the_path() -> None:
    assert _parse_connection_string("athena://us-east-1/lake")["catalog"] == "lake"


def test_a_host_that_is_not_a_region_is_rejected() -> None:
    with pytest.raises(ValueError, match="AWS region"):
        _parse_connection_string("athena://localhost/AwsDataCatalog")


def test_a_region_that_is_not_one_is_rejected_when_saved() -> None:
    with pytest.raises(ValueError, match="AWS region"):
        _parse_connection_string(
            build_connection_string(_connection(region="not a region"))
        )


@pytest.mark.parametrize(
    "url",
    [
        # An unencoded "@" or "/" ends the credentials early, and what follows
        # is taken for the host.
        "athena://AKIA:ab@zqsecret/ef@us-east-1/AwsDataCatalog",
        "athena://zqsecret/ef@us-east-1/AwsDataCatalog",
        # ``urlparse`` refuses these itself, and quotes what it was given.
        "athena://AKIA:zqsecret\u2100@us-east-1/AwsDataCatalog",
        "athena://AKIA:x@[zqsecret]/AwsDataCatalog",
        f"{URL}?endpoint_url=https://user:zqsecret%E2%84%80@host/",
    ],
)
def test_a_rejected_url_does_not_show_a_piece_of_its_secret(url: str) -> None:
    with pytest.raises(ValueError) as caught:
        _parse_connection_string(url)

    assert "zqsecret" not in "".join(traceback.format_exception(caught.value))


def test_region_is_required() -> None:
    with pytest.raises(ValueError, match="missing region"):
        _parse_connection_string("athena:///AwsDataCatalog")


def test_non_athena_url_is_rejected() -> None:
    with pytest.raises(ValueError, match="Not an Athena URL"):
        _parse_connection_string("trino://analyst@host/hive")


def test_no_credentials_means_the_default_chain() -> None:
    settings = _parse_connection_string(URL)

    assert settings["access_key_id"] is None
    assert settings["secret_access_key"] is None
    assert settings["profile"] is None


def test_an_access_key_needs_its_secret() -> None:
    with pytest.raises(ValueError, match="both an access key ID and a secret"):
        _parse_connection_string("athena://AKIAEXAMPLE@us-east-1")


def test_a_profile_and_an_access_key_are_exclusive() -> None:
    with pytest.raises(ValueError, match="both a profile and an access key"):
        _parse_connection_string("athena://AKIA:secret@us-east-1?profile=analytics")


def test_a_session_token_needs_an_access_key() -> None:
    with pytest.raises(ValueError, match="session_token"):
        _parse_connection_string("athena://us-east-1?session_token=abc")


@pytest.mark.parametrize(
    "endpoint",
    [
        "https://vpce-0abc.athena.us-east-1.vpce.amazonaws.com",
        "HTTPS://athena.us-east-1.amazonaws.com",
        "http://localhost:4566",
        "http://127.0.0.1:4566",
        "http://[::1]:4566",
    ],
)
def test_an_endpoint_override_is_https_or_loopback(endpoint: str) -> None:
    settings = _parse_connection_string(
        f"{URL}?endpoint_url={quote(endpoint, safe='')}"
    )

    assert settings["endpoint_url"] == endpoint


@pytest.mark.parametrize(
    "endpoint",
    [
        "http://vpce-0abc.athena.us-east-1.vpce.amazonaws.com",
        "http://localhost.example.com:4566",
        "vpce-0abc.athena.us-east-1.vpce.amazonaws.com",
        "ftp://localhost",
        "https://",
    ],
)
def test_an_endpoint_override_that_is_not_https_or_loopback_is_refused(
    endpoint: str,
) -> None:
    with pytest.raises(ValueError, match="https://"):
        _parse_connection_string(f"{URL}?endpoint_url={quote(endpoint, safe='')}")


@pytest.mark.parametrize(
    "endpoint",
    ["http://evil.invalid\\@127.0.0.1:4566", "https://user:pw@host/"],
)
def test_an_endpoint_override_that_hides_its_host_is_refused(endpoint: str) -> None:
    """``urlparse`` reads the first as loopback; the HTTP client connects to
    ``evil.invalid``."""
    with pytest.raises(ValueError, match="must not contain a backslash"):
        _parse_connection_string(f"{URL}?endpoint_url={quote(endpoint, safe='')}")


@pytest.mark.parametrize("character", ["%0A", "%0D", "%20", "%09", "%00", "%7F"])
@pytest.mark.parametrize(
    ("url", "setting"),
    [
        ("athena://AKIA{}HIDDEN:s3cr3t@us-east-1", "access key ID"),
        ("athena://AKIAEXAMPLE:HIDDEN{}s3cr3t@us-east-1", "secret access key"),
        (
            "athena://ASIAEXAMPLE:s3cr3t@us-east-1?session_token=HIDDEN{}REST",
            "session_token",
        ),
    ],
)
def test_a_credential_with_whitespace_or_control_characters_is_refused(
    url: str, setting: str, character: str
) -> None:
    """The HTTP client would refuse the header and quote it in its error."""
    with pytest.raises(ValueError, match=setting) as caught:
        AthenaDatabase(url.format(character))

    message = str(caught.value)
    assert not any(part in message for part in ("HIDDEN", "s3cr3t", "REST", "AKIA"))


@pytest.mark.parametrize("token", ["HIDDEN+", "+HIDDEN", "HIDDEN%20", "%0AHIDDEN"])
def test_whitespace_at_either_end_of_a_session_token_is_not_trimmed_away(
    token: str,
) -> None:
    """An unencoded + is read as a space. Trimmed, the token would be a wrong one,
    and AWS's answer would not say why."""
    with pytest.raises(ValueError, match="session_token.*Percent-encode") as caught:
        _parse_connection_string(
            f"athena://ASIAEXAMPLE:secret@us-east-1?session_token={token}"
        )

    assert "HIDDEN" not in str(caught.value)


def test_an_encoded_plus_in_a_session_token_is_kept() -> None:
    settings = _parse_connection_string(
        "athena://ASIAEXAMPLE:secret@us-east-1?session_token=%2Bto%2Bken%2B"
    )

    assert settings["session_token"] == "+to+ken+"


def test_output_location_must_be_s3() -> None:
    with pytest.raises(ValueError, match="s3://"):
        _parse_connection_string("athena://us-east-1?output_location=/tmp/results")


@pytest.mark.parametrize(
    "url",
    [
        "zqsecret://us-east-1/AwsDataCatalog",
        "athena://zqsecret/AwsDataCatalog",
        "athena://athena-fips.zqsecret.amazonaws.com/AwsDataCatalog",
        "athena://zqsecret@us-east-1/AwsDataCatalog",
        "athena://:zqsecret@us-east-1/AwsDataCatalog",
        "athena://AKIA:secret@us-east-1?profile=zqsecret",
        f"{URL}?session_token=zqsecret",
        f"{URL}?output_location=https://user:zqsecret@host/x",
        f"{URL}?s3_staging_dir=zqsecret",
        f"{URL}?max_rows=zqsecret",
        f"{URL}?endpoint_url=zqsecret",
        f"{URL}?endpoint_url=http://zqsecret.example.com",
        f"{URL}?endpoint_url=https://user:zqsecret@host/",
        # These are free text, so they are refused only beside a bad setting.
        "athena://us-east-1/zqsecret?max_rows=0&workgroup=zqsecret&schema=zqsecret"
        "&history_workgroup=zqsecret&include_query_history=zqsecret&zqsecret=1",
    ],
)
def test_a_rejected_setting_is_not_repeated_in_the_error(url: str) -> None:
    """The error is logged and returned to the caller, and any setting can hold
    a credential that was pasted into the wrong place."""
    with pytest.raises(ValueError) as caught:
        _parse_connection_string(url)

    assert "zqsecret" not in "".join(traceback.format_exception(caught.value))


def test_pyathena_parameter_names_are_accepted() -> None:
    settings = _parse_connection_string(
        "athena://us-east-1?work_group=ontology&s3_staging_dir=s3://bucket/out/"
    )

    assert settings["workgroup"] == "ontology"
    assert settings["output_location"] == "s3://bucket/out/"


@pytest.mark.parametrize(
    ("option", "enabled"),
    [
        ("", False),
        ("&include_query_history=false", False),
        ("&include_query_history=0", False),
        ("&include_query_history=true", True),
        ("&include_query_history=TRUE", True),
        ("&include_query_history=1", True),
        ("&include_query_history=yes", True),
    ],
)
def test_query_history_is_off_unless_asked_for(option: str, enabled: bool) -> None:
    settings = _parse_connection_string("athena://us-east-1?workgroup=wg" + option)

    assert settings["include_query_history"] is enabled


def test_naming_a_history_workgroup_does_not_turn_history_on() -> None:
    settings = _parse_connection_string("athena://us-east-1?history_workgroup=analysts")

    assert settings["include_query_history"] is False


def test_history_is_read_from_the_connection_workgroup_by_default() -> None:
    settings = _parse_connection_string("athena://us-east-1?workgroup=ontology")

    assert settings["history_workgroups"] == ["ontology"]


def test_history_workgroups_can_be_named() -> None:
    settings = _parse_connection_string(
        "athena://us-east-1?workgroup=ontology"
        "&history_workgroup=analysts&history_workgroup=dbt"
    )

    assert settings["history_workgroups"] == ["analysts", "dbt"]


def test_a_saved_connection_round_trips() -> None:
    settings = _parse_connection_string(
        build_connection_string(
            _connection(
                workgroup="ontology",
                output_location="s3://bucket/athena results/",
                schema="sales",
            )
        )
    )

    assert settings["region"] == "us-east-1"
    assert settings["catalog"] == "AwsDataCatalog"
    assert settings["access_key_id"] == "AKIAEXAMPLE"
    assert settings["workgroup"] == "ontology"
    assert settings["output_location"] == "s3://bucket/athena results/"
    assert settings["schema"] == "sales"


@pytest.mark.parametrize(
    ("value", "enabled"),
    [
        (None, False),
        (False, False),
        ("", False),
        ("false", False),
        (True, True),
        ("true", True),
        ("yes", True),
        ("1", True),
    ],
)
def test_a_saved_connection_carries_its_query_history_choice(
    value: object, enabled: bool
) -> None:
    url = build_connection_string(_connection(include_query_history=value))

    assert ("include_query_history=true" in url) is enabled
    assert _parse_connection_string(url)["include_query_history"] is enabled


def test_a_workgroup_sent_as_a_number_is_kept_as_its_name() -> None:
    """A JSON ``0`` is the workgroup named "0", not a missing one: leaving it
    out would run the queries in ``primary`` while an edit compares it as "0"."""
    url = build_connection_string(_connection(workgroup=0))

    assert _parse_connection_string(url)["workgroup"] == "0"
    assert "workgroup" not in build_connection_string(_connection(workgroup=None))
    # The schema and the token are blank when falsy, as the service reads them.
    blank = build_connection_string(_connection(schema=0, session_token=0))
    assert "schema=" not in blank and "session_token=" not in blank


def test_a_secret_with_reserved_characters_survives_the_round_trip() -> None:
    secret = "wJalr/XUtnFEMI+K7MDENG/bPxRfi@CY"

    settings = _parse_connection_string(
        build_connection_string(_connection(password=secret))
    )

    assert settings["secret_access_key"] == secret


def test_a_saved_connection_keeps_its_session_token() -> None:
    token = "IQoJb3JpZ2luX2Vj+abc/def=="

    settings = _parse_connection_string(
        build_connection_string(_connection(session_token=token))
    )

    assert settings["session_token"] == token


def test_a_session_token_is_never_returned_to_the_ui() -> None:
    from auto_ontology.server.connections.service import SECRET_FIELDS

    assert "session_token" in SECRET_FIELDS


@pytest.mark.parametrize("missing", ["user", "password"])
def test_a_saved_connection_cannot_borrow_the_pods_identity(missing: str) -> None:
    """The default credential chain is for ``CONNECTION_STRINGS`` only."""
    with pytest.raises(ValueError, match=missing):
        build_connection_string(_connection(**{missing: ""}))


def test_credentials_are_masked_in_logs() -> None:
    redacted = redact_connection_string(
        "athena://AKIA:s3cret@us-east-1/lake?session_token=tok%2Ben"
    )

    assert redacted == "athena://AKIA:***@us-east-1/lake?session_token=***"


def test_a_session_token_is_masked_however_its_name_is_spelled() -> None:
    """The parser decodes parameter names, so the mask has to as well."""
    url = "athena://AKIA:s3cret@us-east-1/lake?workgroup=w&session%5Ftoken=tok%2Ben&schema=s"

    assert _parse_connection_string(url)["session_token"] == "tok+en"
    assert redact_connection_string(url) == (
        "athena://AKIA:***@us-east-1/lake?workgroup=w&session%5Ftoken=***&schema=s"
    )


@pytest.mark.parametrize(
    "name", ["session_to\tken", "session\n_token", "sess\rion_token"]
)
def test_a_session_token_is_masked_when_its_name_holds_a_stray_control_character(
    name: str,
) -> None:
    """``urlparse`` drops literal tabs and line breaks, so the parser still
    reads the name as ``session_token``."""
    url = f"athena://AKIA:s3cret@us-east-1/lake?{name}=SECRETTOKEN&schema=s"

    assert _parse_connection_string(url)["session_token"] == "SECRETTOKEN"
    assert "SECRETTOKEN" not in redact_connection_string(url)
    assert redact_connection_string(url).endswith("=***&schema=s")


def test_one_unbuildable_saved_connection_does_not_drop_the_others(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An Athena record saved without its secret cannot be built. The healthy
    connection saved beside it must still load."""
    from auto_ontology.connectors import registry
    from auto_ontology.dal import connections as dal_connections

    saved = [_connection(password=""), _connection(database="lake")]
    built: list[str] = []

    def create(connection_string: str, **_: object) -> object:
        built.append(connection_string)
        return type("Connector", (), {"database_name": "lake"})()

    monkeypatch.setattr(dal_connections, "list_connections", lambda: saved)
    monkeypatch.setattr(registry, "create_connector", create)
    monkeypatch.setattr(registry, "_connectors", None)
    monkeypatch.delenv("CONNECTION_STRINGS", raising=False)

    connectors = registry.get_connectors()

    assert [connector.database_name for connector in connectors] == ["lake"]
    assert len(built) == 1 and built[0].endswith("/lake")


def test_building_a_connector_makes_no_aws_call() -> None:
    database = AthenaDatabase(URL)

    assert database._athena is None  # noqa: SLF001


# ----------------------------------------------------------------------
# Identity
# ----------------------------------------------------------------------


def test_dialect_is_athena() -> None:
    assert AthenaDatabase(URL).dialect == "athena"


def test_database_name_is_the_catalog() -> None:
    assert AthenaDatabase("athena://us-east-1/lake").database_name == "lake"


def test_the_region_is_part_of_what_is_ingested() -> None:
    """``AwsDataCatalog`` is another catalog in another region."""
    terms = AthenaDatabase.ingest_scope_terms

    assert terms(_connection(region="us-east-1"), []) == ["region=us-east-1"]
    assert terms(_connection(region=" US-East-1 "), []) == ["region=us-east-1"]
    assert terms(_connection(region="athena.eu-west-1.amazonaws.com"), []) == [
        "region=eu-west-1"
    ]
    assert terms(_connection(region="us-east-1"), []) != terms(
        _connection(region="eu-west-1"), []
    )


def test_identifiers_are_double_quoted() -> None:
    assert _quoted_identifier("order") == '"order"'
    assert _quoted_identifier('we"ird') == '"we""ird"'
    assert _qualified("lake", "sales", "orders") == '"lake"."sales"."orders"'


def test_literals_escape_single_quotes() -> None:
    assert _quoted_literal("o'brien") == "'o''brien'"


def test_qualify_prepends_the_bound_catalog() -> None:
    database = AthenaDatabase("athena://us-east-1/lake")

    assert database.qualify("sales", "orders") == '"lake"."sales"."orders"'


def test_qualify_rejects_a_missing_schema() -> None:
    with pytest.raises(ValueError, match="requires a schema"):
        AthenaDatabase(URL).qualify(None, "orders")


# ----------------------------------------------------------------------
# Execution
# ----------------------------------------------------------------------


def test_a_statement_carries_the_marker_catalog_and_workgroup() -> None:
    database = AthenaDatabase("athena://us-east-1/lake?workgroup=ontology")
    fake = _wire(database)

    database.execute("SELECT 1")

    assert fake.started == [
        {
            "QueryString": MARKER + "SELECT 1",
            "QueryExecutionContext": {"Catalog": "lake"},
            "WorkGroup": "ontology",
        }
    ]


def test_output_location_is_sent_only_when_configured() -> None:
    database = AthenaDatabase(URL + "?output_location=s3://bucket/out/")
    fake = _wire(database)

    database.execute("SELECT 1")

    assert fake.started[0]["ResultConfiguration"] == {
        "OutputLocation": "s3://bucket/out/"
    }


def test_a_single_pinned_schema_becomes_the_default_database() -> None:
    database = AthenaDatabase(URL + "?schema=sales")
    fake = _wire(database)

    database.execute("SELECT * FROM orders")

    assert fake.started[0]["QueryExecutionContext"] == {
        "Catalog": "AwsDataCatalog",
        "Database": "sales",
    }


def test_several_schemas_bind_no_default_database() -> None:
    database = AthenaDatabase(URL, schemas=["sales", "finance"])
    fake = _wire(database)

    database.execute("SELECT 1")

    assert fake.started[0]["QueryExecutionContext"] == {"Catalog": "AwsDataCatalog"}


def test_parameters_are_sent_as_sql_literals() -> None:
    database = AthenaDatabase(URL)
    fake = _wire(database)

    database.execute("SELECT ? , ?, ?", ["o'brien", 3, True])

    assert fake.started[0]["ExecutionParameters"] == ["'o''brien'", "3", "true"]


def test_literals_cover_dates_and_nulls() -> None:
    assert _literal(None) == "NULL"
    assert _literal(Decimal("1.50")) == "1.50"
    assert _literal(date(2026, 1, 2)) == "DATE '2026-01-02'"
    assert _literal(datetime(2026, 1, 2, 3, 4, 5)) == (
        "TIMESTAMP '2026-01-02 03:04:05.000'"
    )


def test_numpy_scalars_are_literals_of_their_own_type() -> None:
    """A value read out of a DataFrame is a numpy scalar, not an ``int``."""
    assert _literal(np.int64(5)) == "5"
    assert _literal(np.float32(0.5)) == "0.5E0"
    assert _literal(np.float64(1.5)) == "1.5E0"
    assert _literal(np.bool_(True)) == "true"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (1.0, "1.0E0"),
        (0.1, "0.1E0"),
        (-0.0, "-0.0E0"),
        (1.5e-7, "1.5E-07"),
        (1e16, "1E+16"),
        (5e-324, "5E-324"),
        (1.7976931348623157e308, "1.7976931348623157E+308"),
    ],
)
def test_a_float_is_written_so_the_engine_reads_a_double(
    value: float, expected: str
) -> None:
    """Without an exponent it reads a DECIMAL, and ``? / 3`` changes meaning."""
    assert _literal(value) == expected
    # ``repr`` tells -0.0 from 0.0.
    assert repr(float(expected)) == repr(value)


class _Region(str, enum.Enum):
    SOUTH = "south"


class _Level(enum.IntEnum):
    HIGH = 3


class _Day(enum.Enum):
    FIRST = date(2026, 1, 2)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (b"a\xff", "X'61FF'"),
        (b"", "X''"),
        (bytearray(b"abc"), "X'616263'"),
        (memoryview(b"abcd")[::2], "X'6163'"),
        (time(3, 4, 5), "TIME '03:04:05.000'"),
        (time(3, 4, 5, 123456), "TIME '03:04:05.123456'"),
        (
            uuid.UUID("12345678-1234-5678-1234-567812345678"),
            "UUID '12345678-1234-5678-1234-567812345678'",
        ),
        (_Region.SOUTH, "'south'"),
        (_Level.HIGH, "3"),
        (_Day.FIRST, "DATE '2026-01-02'"),
        (np.str_("o'brien"), "'o''brien'"),
    ],
)
def test_a_value_is_written_as_a_literal_of_its_own_type(
    value: object, expected: str
) -> None:
    assert _literal(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        ["HIDDEN"],
        ("HIDDEN",),
        {"HIDDEN": 1},
        {"HIDDEN"},
        np.array(["HIDDEN"]),
        pd.Series(["HIDDEN"]),
        timedelta(seconds=5),
        1 + 2j,
        object(),
    ],
    ids=lambda value: type(value).__name__,
)
def test_a_value_of_a_type_with_no_literal_is_refused(value: object) -> None:
    """Its Python text would be compared as a string, and match nothing."""
    with pytest.raises(TypeError, match=type(value).__name__) as caught:
        _literal(value)

    assert "HIDDEN" not in str(caught.value)


def test_a_numpy_timedelta_is_refused_and_not_sent_as_a_number() -> None:
    with pytest.raises(TypeError, match="Timedelta"):
        _literal(np.timedelta64(5, "s"))

    assert _literal(np.timedelta64("NaT", "s")) == "NULL"


def test_a_time_of_day_with_a_zone_is_refused() -> None:
    with pytest.raises(ValueError, match="time zone"):
        _literal(time(3, 4, tzinfo=timezone.utc))


@pytest.mark.parametrize(
    ("parameters", "sent"),
    [(np.array([1, 2]), ["1", "2"]), (np.array([]), None), ([], None), (None, None)],
)
def test_parameters_may_be_an_array(parameters: Any, sent: list[str] | None) -> None:
    database = AthenaDatabase(URL)
    fake = _wire(database)

    database.execute("SELECT 1", parameters)

    assert fake.started[0].get("ExecutionParameters") == sent


def test_a_missing_value_from_a_frame_is_null() -> None:
    assert _literal(pd.NaT) == "NULL"
    assert _literal(pd.NA) == "NULL"


def test_a_numpy_datetime_is_a_timestamp_or_null() -> None:
    assert _literal(np.datetime64("2026-01-02T03:04:05")) == (
        "TIMESTAMP '2026-01-02 03:04:05.000'"
    )
    assert _literal(np.datetime64("NaT", "ns")) == "NULL"


@pytest.mark.parametrize(
    "value",
    [
        np.datetime64("2026-01-02T03:04:05.123000001"),
        pd.Timestamp("2026-01-02T03:04:05.123000001"),
    ],
)
def test_a_timestamp_keeps_its_nanoseconds(value: object) -> None:
    """Cut to milliseconds it would no longer equal the stored value."""
    assert _literal(value) == "TIMESTAMP '2026-01-02 03:04:05.123000001'"


def test_a_small_decimal_is_not_written_with_an_exponent() -> None:
    """The engine reads ``1E-7`` as a double, not a decimal."""
    assert _literal(Decimal("1E-7")) == "0.0000001"


def test_a_whole_decimal_is_typed_so_it_stays_a_decimal() -> None:
    """Without the type, ``1E+5`` is a double and ``100`` an integer."""
    assert _literal(Decimal("1E+5")) == "DECIMAL '100000'"
    assert _literal(Decimal("100")) == "DECIMAL '100'"
    assert _literal(Decimal("1E+30")) == f"DECIMAL '1{'0' * 30}'"
    assert _literal(Decimal("1.50")) == "1.50"
    assert _literal(Decimal("0E+50")) == "DECIMAL '0'"


def test_an_integer_past_bigint_is_a_decimal() -> None:
    assert _literal(2**63 - 1) == "9223372036854775807"
    assert _literal(2**63) == "DECIMAL '9223372036854775808'"
    assert _literal(-(2**63)) == "DECIMAL '-9223372036854775808'"
    assert _literal(np.uint64(2**64 - 1)) == "DECIMAL '18446744073709551615'"


@pytest.mark.parametrize(
    "value",
    [
        10**38,
        Decimal("1E+38"),
        Decimal("1E+1000"),
        Decimal("1E-39"),
        Decimal("1" * 30 + "." + "1" * 9),
    ],
)
def test_a_number_with_more_digits_than_a_decimal_holds_is_refused(
    value: object,
) -> None:
    with pytest.raises(ValueError, match="no literal"):
        _literal(value)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2026-01-02 03:04:05.123", datetime(2026, 1, 2, 3, 4, 5, 123000)),
        ("2026-01-02 03:04:05.123456", datetime(2026, 1, 2, 3, 4, 5, 123456)),
        (
            "2026-01-02 03:04:05.123456789",
            pd.Timestamp("2026-01-02 03:04:05.123456789"),
        ),
        # Trailing zeros are ignored, so these are still plain datetimes.
        ("9999-12-31 23:59:59.000000000", datetime(9999, 12, 31, 23, 59, 59)),
        (
            "2026-01-02 03:04:05.123456000000",
            datetime(2026, 1, 2, 3, 4, 5, 123456),
        ),
        # Too many digits for a Timestamp, or a year outside its range: the
        # original text is kept.
        ("2026-01-02 03:04:05.123456789012", "2026-01-02 03:04:05.123456789012"),
        ("9999-12-31 23:59:59.1234567", "9999-12-31 23:59:59.1234567"),
    ],
)
def test_a_timestamp_is_read_without_losing_fractional_digits(
    text: str, expected: object
) -> None:
    convert = athena._converter_for("timestamp(9)")  # noqa: SLF001

    value = athena._convert(text, convert)  # noqa: SLF001

    assert value == expected
    assert type(value) is type(expected)


def test_a_zoned_timestamp_stays_text_when_its_type_carries_a_precision() -> None:
    convert = athena._converter_for("timestamp(3) with time zone")  # noqa: SLF001

    assert convert is None
    assert athena._converter_for("timestamp(3)") is not None  # noqa: SLF001
    assert athena._converter_for("decimal(10,2)") is not None  # noqa: SLF001


def test_a_nanosecond_timestamp_read_from_a_result_is_written_back_whole() -> None:
    convert = athena._converter_for("timestamp(9)")  # noqa: SLF001
    value = athena._convert("2026-01-02 03:04:05.123456789", convert)  # noqa: SLF001

    assert _literal(value) == "TIMESTAMP '2026-01-02 03:04:05.123456789'"


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf"), np.float64("nan"), Decimal("NaN")],
)
def test_a_number_with_no_literal_is_refused(value: object) -> None:
    """Written out bare, ``nan`` would be read as a column name."""
    with pytest.raises(ValueError, match="no literal"):
        _literal(value)


def test_a_zoned_timestamp_is_written_in_utc_with_the_zone_named() -> None:
    plus_two = timezone(timedelta(hours=2))

    assert _literal(datetime(2026, 1, 2, 3, 4, 5, tzinfo=plus_two)) == (
        "TIMESTAMP '2026-01-02 01:04:05.000 UTC'"
    )
    assert _literal(pd.Timestamp("2026-01-02 03:04:05", tz="UTC")) == (
        "TIMESTAMP '2026-01-02 03:04:05.000 UTC'"
    )


def test_a_timestamp_keeps_its_microseconds() -> None:
    """Cut to milliseconds it would not equal the value it was read from."""
    assert _literal(datetime(2026, 1, 2, 3, 4, 5, 123456)) == (
        "TIMESTAMP '2026-01-02 03:04:05.123456'"
    )
    assert _literal(datetime(2026, 1, 2, 3, 4, 5, 123456, tzinfo=timezone.utc)) == (
        "TIMESTAMP '2026-01-02 03:04:05.123456 UTC'"
    )
    # Whole milliseconds stay in Athena's own precision.
    assert _literal(datetime(2026, 1, 2, 3, 4, 5, 123000)) == (
        "TIMESTAMP '2026-01-02 03:04:05.123'"
    )


def test_the_header_row_of_a_select_is_not_data() -> None:
    database = AthenaDatabase(URL)
    fake = _wire(database)
    fake.pages = [_page([("name", "varchar")], [["ada"], ["grace"]])]

    frame = database.execute("SELECT name FROM people")

    assert list(frame.columns) == ["name"]
    assert frame["name"].tolist() == ["ada", "grace"]


def test_a_row_equal_to_the_column_names_is_kept_after_the_header() -> None:
    database = AthenaDatabase(URL)
    fake = _wire(database)
    fake.pages = [_page([("name", "varchar")], [["name"]])]

    frame = database.execute("SELECT 'name' AS name")

    assert frame["name"].tolist() == ["name"]


def test_a_utility_statement_has_no_header_row_to_drop() -> None:
    database = AthenaDatabase(URL)
    fake = _wire(database)
    fake.statement_type = "DDL"
    fake.pages = [_page([("tab_name", "string")], [["tab_name"]], header=False)]

    frame = database.execute("SHOW TABLES")

    assert frame["tab_name"].tolist() == ["tab_name"]


def test_values_are_converted_by_column_type() -> None:
    database = AthenaDatabase(URL)
    fake = _wire(database)
    fake.pages = [
        _page(
            [
                ("flag", "boolean"),
                ("n", "bigint"),
                ("ratio", "double"),
                ("amount", "decimal"),
                ("day", "date"),
                ("at", "timestamp"),
                ("zoned", "timestamp with time zone"),
                ("label", "varchar"),
            ],
            [
                [
                    "true",
                    "42",
                    "0.5",
                    "12.30",
                    "2026-01-02",
                    "2026-01-02 03:04:05.678",
                    "2026-01-02 03:04:05.678 UTC",
                    "x",
                ]
            ],
        )
    ]

    row = database.execute("SELECT ...").iloc[0]

    assert row["flag"] is True or row["flag"] == True  # noqa: E712 - numpy bool
    assert row["n"] == 42
    assert row["ratio"] == 0.5
    assert row["amount"] == Decimal("12.30")
    assert row["day"] == date(2026, 1, 2)
    assert row["at"] == datetime(2026, 1, 2, 3, 4, 5, 678000)
    assert row["zoned"] == "2026-01-02 03:04:05.678 UTC"
    assert row["label"] == "x"


def test_a_parameterised_type_name_is_still_converted() -> None:
    database = AthenaDatabase(URL)
    fake = _wire(database)
    fake.pages = [
        _page([("amount", "decimal(10,2)"), ("code", "varchar(5)")], [["12.30", "ab"]])
    ]

    row = database.execute("SELECT ...").iloc[0]

    assert row["amount"] == Decimal("12.30")
    assert row["code"] == "ab"


def test_null_cells_are_none() -> None:
    database = AthenaDatabase(URL)
    fake = _wire(database)
    fake.pages = [_page([("n", "integer"), ("s", "varchar")], [[None, None]])]

    frame = database.execute("SELECT ...")

    assert frame.iloc[0].isna().all()


def test_a_value_that_does_not_fit_its_type_is_kept_as_text() -> None:
    database = AthenaDatabase(URL)
    fake = _wire(database)
    fake.pages = [_page([("day", "date")], [["+10000-01-01"]])]

    frame = database.execute("SELECT ...")

    assert frame["day"].tolist() == ["+10000-01-01"]


def test_every_result_page_is_read() -> None:
    database = AthenaDatabase(URL)
    fake = _wire(database)
    columns = [("n", "integer")]
    fake.pages = [
        _page(columns, [["1"], ["2"]]),
        _page(columns, [["3"]], header=False),
    ]

    frame = database.execute("SELECT n FROM t")

    assert frame["n"].tolist() == [1, 2, 3]
    assert fake.paginated == [
        (
            "get_query_results",
            {"QueryExecutionId": "q1", "PaginationConfig": {"PageSize": 1000}},
        )
    ]


def test_a_header_that_comes_after_an_empty_page_is_not_data() -> None:
    database = AthenaDatabase(URL)
    fake = _wire(database)
    columns = [("name", "varchar")]
    fake.pages = [
        _page(columns, [], header=False),
        _page(columns, [["ada"]]),
        # Only the first row can be the header; a later one like it is data.
        _page(columns, [["name"]], header=False),
    ]

    frame = database.execute("SELECT name FROM people")

    assert frame["name"].tolist() == ["ada", "name"]


@pytest.mark.parametrize("kind", ["double", "real"])
@pytest.mark.parametrize(
    ("cells", "dtype", "expected"),
    [
        (["1.5", None, "NaN"], object, "[1.5, None, nan]"),
        ([None, "NaN"], object, "[None, nan]"),
        ([None, None], object, "[None, None]"),
        (["NaN", "NaN"], float, "[nan, nan]"),
        (["1.5", "NaN"], float, "[1.5, nan]"),
        # Without a NaN beside it, a NULL is pandas' own missing value.
        (["1.5", None], float, "[1.5, nan]"),
        (["1.5", "Infinity"], float, "[1.5, inf]"),
    ],
)
def test_a_null_beside_a_nan_can_be_told_from_it(
    cells: list[str | None], dtype: type, expected: str, kind: str
) -> None:
    database = AthenaDatabase(URL)
    fake = _wire(database)
    fake.pages = [_page([("ratio", kind)], [[cell] for cell in cells])]

    frame = database.execute("SELECT ratio FROM t")

    assert frame["ratio"].dtype == dtype
    assert str(frame["ratio"].tolist()) == expected


def test_a_row_with_fewer_cells_than_columns_is_filled_with_nulls() -> None:
    database = AthenaDatabase(URL)
    fake = _wire(database)
    fake.pages = [_page([("a", "varchar"), ("b", "varchar")], [["x"]])]

    assert database.execute("SELECT a, b FROM t").iloc[0].tolist() == ["x", None]


def test_an_empty_select_keeps_its_columns() -> None:
    database = AthenaDatabase(URL)
    fake = _wire(database)
    fake.pages = [_page([("a", "integer"), ("b", "varchar")], [])]

    frame = database.execute("SELECT a, b FROM t WHERE false")

    assert list(frame.columns) == ["a", "b"]
    assert frame.empty


def test_an_empty_string_is_not_read_as_null() -> None:
    """A NULL is a cell with no ``VarCharValue``; an empty one is a string."""
    database = AthenaDatabase(URL)
    fake = _wire(database)
    fake.pages = [_page([("s", "varchar")], [[""], [None]])]

    frame = database.execute("SELECT s FROM t")

    assert frame["s"].tolist() == ["", None]


def test_max_rows_defaults_and_can_be_set() -> None:
    assert _parse_connection_string(URL)["max_rows"] == 50_000
    assert _parse_connection_string(f"{URL}?max_rows=10")["max_rows"] == 10


def test_the_row_cap_is_declared_for_readers_that_judge_a_short_result() -> None:
    """Profiling uses this to tell a cut result from a complete one."""
    assert AthenaDatabase(URL).result_row_cap == 50_000
    assert AthenaDatabase(f"{URL}?max_rows=20").result_row_cap == 20


@pytest.mark.parametrize("value", ["0", "-5", "many", "1.5"])
def test_max_rows_must_be_a_positive_whole_number(value: str) -> None:
    with pytest.raises(ValueError, match="max_rows"):
        _parse_connection_string(f"{URL}?max_rows={value}")


def test_a_result_is_read_only_up_to_max_rows(
    caplog: pytest.LogCaptureFixture,
) -> None:
    database = AthenaDatabase(f"{URL}?max_rows=3")
    fake = _wire(database)
    columns = [("n", "integer")]
    served: list[int] = []

    def pages() -> Iterator[dict[str, Any]]:
        for number, rows in enumerate([[["1"], ["2"]], [["3"], ["4"]], [["5"]]]):
            served.append(number)
            yield _page(columns, rows, header=number == 0)

    fake.pages = pages()  # type: ignore[assignment]

    with caplog.at_level(logging.WARNING, logger=athena.__name__):
        frame = database.execute("SELECT n FROM t")

    assert frame["n"].tolist() == [1, 2, 3]
    # The third page is never asked for: the cut is found on the second.
    assert served == [0, 1]
    assert "truncated at max_rows=3" in caplog.text


def test_a_result_of_exactly_max_rows_is_not_reported_as_cut(
    caplog: pytest.LogCaptureFixture,
) -> None:
    database = AthenaDatabase(f"{URL}?max_rows=2")
    fake = _wire(database)
    fake.pages = [_page([("n", "integer")], [["1"], ["2"]])]

    with caplog.at_level(logging.WARNING, logger=athena.__name__):
        frame = database.execute("SELECT n FROM t")

    assert frame["n"].tolist() == [1, 2]
    assert "truncated" not in caplog.text


@pytest.mark.parametrize(
    ("read", "columns"),
    [
        ("get_schemas", ["schema_name"]),
        ("get_tables", ["table_schema", "table_name", "table_type"]),
        (
            "get_columns",
            [
                "table_schema",
                "table_name",
                "column_name",
                "data_type",
                "is_nullable",
                "ordinal_position",
            ],
        ),
        ("get_views", ["table_schema", "table_name", "view_definition"]),
    ],
)
def test_metadata_is_read_past_max_rows(read: str, columns: list[str]) -> None:
    """A cut-off ``get_columns`` would ingest tables without their columns."""
    database = AthenaDatabase(f"{URL}?max_rows=1")
    fake = _wire(database)
    fake.pages = [
        _page(
            [(name, "varchar") for name in columns],
            [[f"{name} {row}" for name in columns] for row in (1, 2)],
        )
    ]

    assert len(getattr(database, read)()) == 2


def test_the_timeout_covers_reading_the_result(clock: _Clock) -> None:
    """A statement that finishes at once can still take minutes to hand back."""
    database = AthenaDatabase(URL)
    fake = _wire(database)
    columns = [("n", "integer")]
    served: list[int] = []

    def pages() -> Iterator[dict[str, Any]]:
        for number in range(10):
            served.append(number)
            clock.now += 4.0
            yield _page(columns, [[str(number)]], header=number == 0)

    fake.pages = pages()  # type: ignore[assignment]

    with pytest.raises(StatementTimeout):
        database.execute("SELECT n FROM big", timeout_s=10)

    # Pages at 4s, 8s and 12s; the fourth is not requested past the deadline.
    assert served == [0, 1, 2]
    # The statement had already succeeded, so there was nothing to stop.
    assert fake.stopped == []


def test_reading_a_result_has_no_deadline_without_a_timeout(clock: _Clock) -> None:
    database = AthenaDatabase(URL)
    fake = _wire(database)

    def pages() -> Iterator[dict[str, Any]]:
        for number in range(3):
            clock.now += 3600.0
            yield _page([("n", "integer")], [[str(number)]], header=number == 0)

    fake.pages = pages()  # type: ignore[assignment]

    assert database.execute("SELECT n FROM big")["n"].tolist() == [0, 1, 2]


@pytest.mark.parametrize(("arrives_at", "late"), [(12.0, True), (9.0, False)])
def test_a_late_page_is_late_even_when_it_reaches_max_rows(
    clock: _Clock, arrives_at: float, late: bool
) -> None:
    """The cut must not let a page through that the deadline would refuse."""
    database = AthenaDatabase(f"{URL}?max_rows=1")
    fake = _wire(database)

    def pages() -> Iterator[dict[str, Any]]:
        clock.now = arrives_at
        yield _page([("n", "integer")], [["1"], ["2"]])

    fake.pages = pages()  # type: ignore[assignment]

    if late:
        with pytest.raises(StatementTimeout):
            database.execute("SELECT n FROM big", timeout_s=10)
    else:
        frame = database.execute("SELECT n FROM big", timeout_s=10)
        assert frame["n"].tolist() == [1]


def test_duplicate_column_names_are_preserved() -> None:
    database = AthenaDatabase(URL)
    fake = _wire(database)
    fake.pages = [_page([("id", "integer"), ("id", "integer")], [["1", "2"]])]

    frame = database.execute("SELECT a.id, b.id FROM a JOIN b ON true")

    assert list(frame.columns) == ["id", "id"]
    assert frame.iloc[0].tolist() == [1, 2]


def test_a_statement_is_polled_until_it_finishes() -> None:
    database = AthenaDatabase(URL)
    fake = _wire(database)
    fake.states = ["QUEUED", "RUNNING", "RUNNING", "SUCCEEDED"]

    database.execute("SELECT 1")

    assert fake.states == ["SUCCEEDED"]
    assert fake.stopped == []


def test_a_failed_statement_raises_athenas_reason() -> None:
    database = AthenaDatabase(URL)
    fake = _wire(database)
    fake.states = ["FAILED"]
    fake.status = {
        "StateChangeReason": "COLUMN_NOT_FOUND: line 1:8: Column 'nope' cannot be resolved",
        "AthenaError": {"ErrorCategory": 2, "ErrorType": 1006},
    }

    with pytest.raises(AthenaQueryError, match="Column 'nope'") as caught:
        database.execute("SELECT nope FROM t")

    assert caught.value.state == "FAILED"
    assert caught.value.error_category == 2
    assert caught.value.query_execution_id == "q1"
    # Already finished: there is nothing left to stop.
    assert fake.stopped == []


def test_a_cancelled_statement_is_an_error() -> None:
    database = AthenaDatabase(URL)
    fake = _wire(database)
    fake.states = ["CANCELLED"]
    fake.status = {
        "StateChangeReason": "Query cancelled! : Bytes scanned limit was exceeded"
    }

    with pytest.raises(AthenaQueryError, match="Bytes scanned limit"):
        database.execute("SELECT * FROM huge")


def _error_of(state: str, status: dict[str, Any]) -> AthenaQueryError:
    database = AthenaDatabase(URL)
    fake = _wire(database)
    fake.states = [state]
    fake.status = status
    with pytest.raises(AthenaQueryError) as caught:
        database.execute("SELECT * FROM huge", timeout_s=3600)
    return caught.value


@pytest.mark.parametrize(
    ("state", "status", "exhausted"),
    [
        (
            "CANCELLED",
            {
                "StateChangeReason": "Query cancelled! : Bytes scanned limit was exceeded"
            },
            True,
        ),
        ("CANCELLED", {"StateChangeReason": "BYTES SCANNED LIMIT WAS EXCEEDED."}, True),
        (
            "FAILED",
            {"StateChangeReason": "Query exhausted resources at this scale factor"},
            True,
        ),
        # The error type says so whatever the text is.
        (
            "FAILED",
            {
                "StateChangeReason": "reworded",
                "AthenaError": {"ErrorCategory": 1, "ErrorType": 8},
            },
            True,
        ),
        (
            "FAILED",
            {
                "StateChangeReason": "GENERIC_INTERNAL_ERROR",
                "AthenaError": {"ErrorCategory": 1, "ErrorType": 200},
            },
            False,
        ),
        (
            "FAILED",
            {
                "StateChangeReason": "SYNTAX_ERROR: line 1:8: mismatched input",
                "AthenaError": {"ErrorCategory": 2, "ErrorType": 1006},
            },
            False,
        ),
        (
            "FAILED",
            {"StateChangeReason": "unrelated", "AthenaError": {"ErrorType": 3}},
            True,
        ),
        (
            "FAILED",
            {"StateChangeReason": " QUERY exhausted resources at this scale factor."},
            True,
        ),
        # Where there is a type, it decides against the text too.
        (
            "FAILED",
            {
                "StateChangeReason": "Query exhausted resources at this scale factor",
                "AthenaError": {"ErrorType": 1011},
            },
            False,
        ),
        # The failure quotes a value from the statement.
        (
            "FAILED",
            {
                "StateChangeReason": "INVALID_CAST_ARGUMENT: Cannot cast "
                "'Query exhausted resources at this scale factor' to INT",
                "AthenaError": {"ErrorCategory": 2, "ErrorType": 1001},
            },
            False,
        ),
        (
            "FAILED",
            {
                "StateChangeReason": "INVALID_CAST_ARGUMENT: Cannot cast "
                "'Query exhausted resources at this scale factor' to INT"
            },
            False,
        ),
        (
            "FAILED",
            {
                "StateChangeReason": "INVALID_CAST_ARGUMENT: Cannot cast "
                "'Bytes scanned limit was exceeded' to INT"
            },
            False,
        ),
        ("CANCELLED", {"StateChangeReason": "Query cancelled by user"}, False),
        (
            "CANCELLED",
            {"AthenaError": {"ErrorCategory": 2, "ErrorType": 1014}},
            False,
        ),
    ],
)
def test_a_query_that_needed_too_much_is_told_from_one_that_is_wrong(
    state: str, status: dict[str, Any], exhausted: bool
) -> None:
    """The reasons are as AWS documents them, not as seen on a live workgroup."""
    error = _error_of(state, status)

    assert is_resource_exhausted(error) is exhausted
    assert error.error_type == ("INSUFFICIENT_RESOURCES" if exhausted else None)
    # The source is up: a cheaper query can still succeed.
    assert not is_infrastructure_error(error)


def test_our_own_timeout_is_not_a_query_that_needed_too_much(clock: _Clock) -> None:
    """Even when the workgroup's limit ends the query as it is being stopped."""
    database = AthenaDatabase(URL)
    fake = _wire(database)
    fake.states = ["RUNNING"]

    def stop(QueryExecutionId: str) -> None:  # noqa: N803
        fake.states = ["CANCELLED"]
        fake.status = {"StateChangeReason": "Bytes scanned limit was exceeded"}

    fake.stop_query_execution = stop  # type: ignore[method-assign]

    with pytest.raises(StatementTimeout) as caught:
        database.execute("SELECT * FROM huge", timeout_s=1)

    assert not is_resource_exhausted(caught.value)
    assert not is_infrastructure_error(caught.value)


def test_a_foreign_key_check_that_hits_the_data_limit_is_skipped_not_repeated() -> None:
    """Run again as text it would bill another scan, and then count as no match."""
    from auto_ontology.semantic import semantic_fk

    database = AthenaDatabase(URL)
    fake = _wire(database)
    fake.states = ["CANCELLED"]
    fake.status = {
        "StateChangeReason": "Query cancelled! : Bytes scanned limit was exceeded"
    }
    key = {
        "attribute_id": "customer-id",
        "column_id": "customer-id-column",
        "column_name": "id",
        "data_type": "integer",
        "distinct_values": "[1, 2]",
        "table_id": "customers-id",
        "table_name": "customers",
        "schema_name": "sales",
    }
    column = {
        "id": "source-column",
        "name": "customer_id",
        "table_id": "orders-id",
        "table_name": "orders",
        "schema_name": "sales",
        "distinct_values": "[1, 2]",
    }
    with patch.object(semantic_fk, "fetch_value_key_candidates", return_value=[key]):
        keys = semantic_fk._KeyIndex("AwsDataCatalog", database)  # noqa: SLF001

    with patch.object(semantic_fk, "record_probe_skip") as skipped:
        joined = semantic_fk._join_returns_rows(  # noqa: SLF001
            keys, column, "customer-id"
        )

    # ``None`` leaves the column to a later run; ``False`` would be "no match".
    assert joined is None
    assert len(fake.started) == 1
    skipped.assert_called_once_with(
        database,
        "FK join",
        "sales.orders",
        "customer_id -> sales.customers.id",
        "AthenaQueryError",
    )


def test_a_failure_without_a_state_reason_uses_the_error_message() -> None:
    error = _error_of("FAILED", {"AthenaError": {"ErrorMessage": "Iceberg error"}})

    assert error.reason == "Iceberg error"
    assert "Iceberg error" in str(error)


def test_polling_backs_off_to_one_call_every_two_seconds(clock: _Clock) -> None:
    database = AthenaDatabase(URL)
    fake = _wire(database)
    fake.states = ["RUNNING"] * 9 + ["SUCCEEDED"]

    database.execute("SELECT 1")

    assert clock.slept[:3] == pytest.approx([0.2, 0.3, 0.45])
    assert clock.slept == sorted(clock.slept)
    assert clock.slept[-2:] == [2.0, 2.0]


# ----------------------------------------------------------------------
# Statement timeout
# ----------------------------------------------------------------------


def test_every_athena_statement_can_be_capped() -> None:
    assert AthenaDatabase.supports_statement_timeout is True


def test_a_statement_past_the_cap_is_stopped(clock: _Clock) -> None:
    database = AthenaDatabase(URL)
    fake = _wire(database)
    fake.states = ["RUNNING"]

    with pytest.raises(StatementTimeout) as caught:
        database.execute("SELECT * FROM huge", timeout_s=5)

    assert caught.value.timeout_s == 5
    assert fake.stopped == ["q1"]
    # The last wait is cut to what was left, so the cap is not overshot.
    assert sum(clock.slept) == pytest.approx(5)


def test_the_deadline_is_read_before_each_status_request(clock: _Clock) -> None:
    """Past the cap, the statement is stopped without one more status call,
    which could itself stall."""
    database = AthenaDatabase(URL)
    fake = _wire(database)
    fake.states = ["RUNNING"]
    polls: list[float] = []
    poll = fake.get_query_execution

    def counted(QueryExecutionId: str) -> dict[str, Any]:  # noqa: N803
        polls.append(clock.now)
        return poll(QueryExecutionId)

    fake.get_query_execution = counted  # type: ignore[method-assign]

    with pytest.raises(StatementTimeout):
        database.execute("SELECT 1", timeout_s=0.5)

    assert polls and max(polls) < 0.5
    assert fake.stopped == ["q1"]


def test_a_slow_status_request_is_not_followed_by_a_wait(clock: _Clock) -> None:
    """The request takes time of its own. Past the cap when it answers, the
    statement is stopped then, not one poll delay later."""
    database = AthenaDatabase(URL)
    fake = _wire(database)
    fake.states = ["RUNNING"]
    poll = fake.get_query_execution

    def slow(QueryExecutionId: str) -> dict[str, Any]:  # noqa: N803
        clock.now += 0.25
        return poll(QueryExecutionId)

    fake.get_query_execution = slow  # type: ignore[method-assign]

    with pytest.raises(StatementTimeout):
        database.execute("SELECT 1", timeout_s=0.125)

    assert clock.slept == []
    assert clock.now == 0.25
    assert fake.stopped == ["q1"]


def test_requests_do_not_wait_on_a_silent_socket_for_botocores_default() -> None:
    database, _ = _stubbed("athena://AKIAEXAMPLE:secret@us-east-1")

    config = database._client().meta.config  # noqa: SLF001

    assert (config.connect_timeout, config.read_timeout) == (5, 20)


def _client_proxies(monkeypatch: pytest.MonkeyPatch, options: str) -> object:
    """Return the ``proxies`` setting of the client built for *options*."""
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.example.com:3128")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example.com:3128")
    database = AthenaDatabase(f"athena://AKIAEXAMPLE:secret@us-east-1{options}")
    return database._client().meta.config.proxies  # noqa: SLF001


@pytest.mark.parametrize(
    "endpoint",
    ["http://localhost:4566", "HTTP://127.0.0.1:4566", "http://[::1]:4566"],
)
def test_a_loopback_http_endpoint_ignores_the_environments_proxies(
    monkeypatch: pytest.MonkeyPatch, endpoint: str
) -> None:
    option = f"?endpoint_url={quote(endpoint, safe='')}"

    # Empty, not ``None``: botocore reads the environment when it is ``None``.
    assert _client_proxies(monkeypatch, option) == {}


@pytest.mark.parametrize(
    "option",
    [
        "",
        "?endpoint_url=https://vpce-0abc.athena.us-east-1.vpce.amazonaws.com",
        "?endpoint_url=https://localhost:4566",
    ],
)
def test_an_https_endpoint_keeps_the_environments_proxies(
    monkeypatch: pytest.MonkeyPatch, option: str
) -> None:
    assert _client_proxies(monkeypatch, option) is None


@pytest.mark.parametrize("source", ["service variable", "variable", "config file"])
@pytest.mark.parametrize(
    ("option", "endpoint"),
    [
        ("", "https://athena.eu-west-1.amazonaws.com"),
        ("?endpoint_url=https://vpce.example.com", "https://vpce.example.com"),
    ],
)
def test_an_endpoint_from_the_aws_environment_is_not_used(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    source: str,
    option: str,
    endpoint: str,
) -> None:
    """It would skip the checks the URL's own ``endpoint_url`` goes through."""
    for name in (
        "AWS_ENDPOINT_URL_ATHENA",
        "AWS_ENDPOINT_URL",
        "AWS_USE_FIPS_ENDPOINT",
        "AWS_USE_DUALSTACK_ENDPOINT",
    ):
        monkeypatch.delenv(name, raising=False)
    config_file = tmp_path / "config"
    config_file.write_text("[default]\n")
    monkeypatch.setenv("AWS_CONFIG_FILE", str(config_file))
    if source == "service variable":
        monkeypatch.setenv("AWS_ENDPOINT_URL_ATHENA", "http://other.example.com")
    elif source == "variable":
        monkeypatch.setenv("AWS_ENDPOINT_URL", "http://other.example.com")
    else:
        config_file.write_text("[default]\nendpoint_url = http://other.example.com\n")

    database = AthenaDatabase(f"athena://AKIAEXAMPLE:secret@eu-west-1{option}")

    assert database._client().meta.endpoint_url == endpoint  # noqa: SLF001


def _boto3_arguments(
    monkeypatch: pytest.MonkeyPatch, url: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return what the session and the client are created with for *url*."""
    import boto3

    session: dict[str, Any] = {}
    client: dict[str, Any] = {}

    class Session:
        def __init__(self, **arguments: Any) -> None:
            session.update(arguments)

        def client(self, service: str, **arguments: Any) -> object:
            client.update(arguments, service=service)
            return object()

    monkeypatch.setattr(boto3.session, "Session", Session)
    AthenaDatabase(url)._client()  # noqa: SLF001
    return session, client


def test_the_session_gets_the_urls_region_and_temporary_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session, _ = _boto3_arguments(
        monkeypatch, "athena://ASIAEXAMPLE:s%2Fcret@eu-west-1?session_token=tok%2Ben"
    )

    assert session == {
        "region_name": "eu-west-1",
        "aws_access_key_id": "ASIAEXAMPLE",
        "aws_secret_access_key": "s/cret",
        "aws_session_token": "tok+en",
    }


def test_the_session_gets_the_urls_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    session, _ = _boto3_arguments(monkeypatch, "athena://eu-west-1?profile=analytics")

    assert session == {"region_name": "eu-west-1", "profile_name": "analytics"}


def test_the_client_gets_the_urls_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    _, client = _boto3_arguments(
        monkeypatch, f"{URL}?endpoint_url=https://vpce.example.com"
    )

    assert client["service"] == "athena"
    assert client["endpoint_url"] == "https://vpce.example.com"


_CONNECTION_ERRORS = [
    ConnectTimeoutError(endpoint_url="https://athena.us-east-1.amazonaws.com/"),
    ReadTimeoutError(endpoint_url="https://athena.us-east-1.amazonaws.com/"),
    ConnectionClosedError(endpoint_url="https://athena.us-east-1.amazonaws.com/"),
]


@pytest.mark.parametrize("error", _CONNECTION_ERRORS, ids=lambda e: type(e).__name__)
@pytest.mark.parametrize(
    ("call", "stopped"),
    [
        ("start_query_execution", []),
        ("get_query_execution", ["q1"]),
        ("get_paginator", []),
    ],
)
def test_a_lost_connection_is_not_mistaken_for_bad_sql(
    call: str, stopped: list[str], error: Exception
) -> None:
    """Rewriting the query cannot help, and sampling the next table cannot
    either, so the callers have to be able to tell."""
    database = AthenaDatabase(URL)
    fake = _wire(database)

    def unreachable(*_: Any, **__: Any) -> Any:
        raise error

    setattr(fake, call, unreachable)

    with pytest.raises(RuntimeError, match="^Could not connect to Athena") as caught:
        database.execute("SELECT 1")

    assert is_infrastructure_error(caught.value)
    assert caught.value.__cause__ is error
    # A statement that was started may still be running, so it is stopped.
    assert fake.stopped == stopped


@pytest.mark.parametrize("error", _CONNECTION_ERRORS, ids=lambda e: type(e).__name__)
@pytest.mark.parametrize("call", ["get_paginator", "batch_get_query_execution"])
def test_a_connection_lost_while_reading_history_is_logged_as_one(
    caplog: pytest.LogCaptureFixture, call: str, error: Exception
) -> None:
    database = AthenaDatabase(HISTORY_URL)
    fake = _wire(database)
    fake.history = {"primary": [["h0"]]}

    def unreachable(*_: Any, **__: Any) -> Any:
        raise error

    setattr(fake, call, unreachable)

    with caplog.at_level(logging.ERROR, logger=athena.__name__):
        assert database.get_queries().empty

    exc_info = caplog.records[0].exc_info
    assert exc_info is not None and exc_info[1] is not None
    assert is_infrastructure_error(exc_info[1])


def _client_error(code: str) -> ClientError:
    return ClientError(
        {"Error": {"Code": code, "Message": "token SECRET-FROM-AWS"}},
        "StartQueryExecution",
    )


@pytest.mark.parametrize(
    ("code", "problem"),
    [
        ("ExpiredTokenException", "expired"),
        ("ExpiredToken", "expired"),
        ("UnrecognizedClientException", "not recognised"),
        ("InvalidClientTokenId", "not recognised"),
        ("InvalidSignatureException", "secret access key"),
        ("SignatureDoesNotMatch", "secret access key"),
        ("IncompleteSignatureException", "access key ID"),
        ("IncompleteSignature", "access key ID"),
    ],
)
@pytest.mark.parametrize(
    ("call", "stopped"),
    [
        ("start_query_execution", []),
        ("get_query_execution", ["q1"]),
        ("get_paginator", []),
    ],
)
def test_rejected_credentials_are_not_mistaken_for_bad_sql(
    call: str, stopped: list[str], code: str, problem: str
) -> None:
    database = AthenaDatabase(URL)
    fake = _wire(database)
    error = _client_error(code)

    def rejected(*_: Any, **__: Any) -> Any:
        raise error

    setattr(fake, call, rejected)

    # What the connection test runs, and shows the message of.
    with pytest.raises(RuntimeError, match="^Could not connect to Athena") as caught:
        database.get_schemas()

    assert is_infrastructure_error(caught.value)
    assert problem in str(caught.value)
    assert code in str(caught.value)
    # AWS's own text can quote the signed request, session token included, and
    # callers log the traceback as well as the message.
    logged = "".join(traceback.format_exception(caught.value))
    assert "SECRET-FROM-AWS" not in logged
    assert fake.stopped == stopped


@pytest.mark.parametrize(
    ("error", "problem"),
    [
        (NoCredentialsError(), "no AWS credentials were found"),
        (
            PartialCredentialsError(provider="env", cred_var="AWS_SECRET_ACCESS_KEY"),
            "incomplete .*AWS_SECRET_ACCESS_KEY",
        ),
    ],
    ids=lambda value: type(value).__name__,
)
def test_missing_credentials_are_not_mistaken_for_bad_sql(
    error: Exception, problem: str
) -> None:
    database = AthenaDatabase(URL)
    fake = _wire(database)

    def unsigned(**_: Any) -> Any:
        raise error

    fake.start_query_execution = unsigned  # type: ignore[method-assign]

    with pytest.raises(
        RuntimeError, match=f"^Could not connect to Athena: .*{problem}"
    ) as caught:
        database.get_schemas()

    assert is_infrastructure_error(caught.value)
    assert caught.value.__cause__ is error


def _login_errors() -> list[tuple[Exception, str]]:
    """The ``aws login`` errors, which the oldest botocore allowed does not have."""
    problems = {
        "LoginRefreshRequired": "sign in again",
        # Signing in again does not add a permission.
        "LoginInsufficientPermissions": "lacks the signin:CreateOAuth2Token permission",
        "LoginError": "session could not be used",
        "LoginTokenLoadError": "session could not be used",
        "LoginAuthorizationCodeError": "session could not be used",
    }
    return [
        (getattr(botocore_exceptions, name)(error_msg="SECRET-X"), problem)
        for name, problem in problems.items()
        if hasattr(botocore_exceptions, name)
    ]


@pytest.mark.parametrize(
    ("error", "problem"),
    [
        (
            CredentialRetrievalError(provider="custom-process", error_msg="SECRET-X"),
            "could not be retrieved",
        ),
        (MetadataRetrievalError(error_msg="SECRET-X"), "could not be retrieved"),
        (TokenRetrievalError(provider="sso", error_msg="SECRET-X"), "sign in again"),
        (SSOTokenLoadError(error_msg="SECRET-X"), "sign in again"),
        (UnauthorizedSSOTokenError(), "sign in again"),
        # The rest do not say why, so neither does the message.
        (SSOError(), "session could not be used"),
        *_login_errors(),
        (RefreshWithMFAUnsupportedError(), "MFA"),
        (ProfileNotFound(profile="SECRET-X"), "profile"),
    ],
    ids=lambda value: type(value).__name__,
)
def test_credentials_that_cannot_be_obtained_are_not_mistaken_for_bad_sql(
    error: Exception, problem: str
) -> None:
    database = AthenaDatabase(URL)
    fake = _wire(database)

    def unsigned(**_: Any) -> Any:
        raise error

    fake.start_query_execution = unsigned  # type: ignore[method-assign]

    with pytest.raises(RuntimeError, match="^Could not connect to Athena") as caught:
        database.get_schemas()

    assert is_infrastructure_error(caught.value)
    assert problem in str(caught.value)
    assert type(error).__name__ in str(caught.value)
    # The text can be what a credential process or an endpoint printed.
    assert "SECRET-X" not in "".join(traceback.format_exception(caught.value))


def test_a_botocore_error_that_is_not_about_credentials_is_raised_unchanged() -> None:
    database = AthenaDatabase(URL)
    fake = _wire(database)
    error = UnknownServiceError(service_name="athena", known_service_names="")

    def fail(**_: Any) -> Any:
        raise error

    fake.start_query_execution = fail  # type: ignore[method-assign]

    with pytest.raises(UnknownServiceError) as caught:
        database.execute("SELECT 1")

    assert caught.value is error


def test_a_header_the_http_client_refuses_is_not_quoted() -> None:
    database = AthenaDatabase(URL)
    fake = _wire(database)

    def refuse(**_: Any) -> Any:
        raise HTTPClientError(error=ValueError("Invalid header value b'SECRET-X'"))

    fake.start_query_execution = refuse  # type: ignore[method-assign]

    with pytest.raises(RuntimeError, match="^Could not connect to Athena") as caught:
        database.get_schemas()

    assert is_infrastructure_error(caught.value)
    assert "HTTPClientError" in str(caught.value)
    assert "SECRET-X" not in "".join(traceback.format_exception(caught.value))


def test_a_proxy_that_cannot_be_reached_is_named_without_its_url() -> None:
    """botocore masks the first text equal to the user name or the password,
    which can be a part of ``http``."""
    from botocore.httpsession import mask_proxy_url

    masked = mask_proxy_url("http://http:http@proxy.example:3128")
    database = AthenaDatabase(URL)
    fake = _wire(database)

    def unreachable(**_: Any) -> Any:
        raise ProxyConnectionError(proxy_url=masked, error="refused")

    fake.start_query_execution = unreachable  # type: ignore[method-assign]

    with pytest.raises(RuntimeError, match="ProxyConnectionError") as caught:
        database.execute("SELECT 1")

    assert is_infrastructure_error(caught.value)
    assert "proxy.example" not in "".join(traceback.format_exception(caught.value))


@pytest.mark.parametrize(
    ("error", "text"),
    [
        (
            EndpointConnectionError(endpoint_url="https://athena.us-esat-1.example/"),
            "Could not connect to the endpoint URL: "
            '"https://athena.us-esat-1.example/"',
        ),
        (
            SSLError(
                endpoint_url="https://vpce.example.com/",
                error="certificate verify failed",
            ),
            "SSL validation failed for https://vpce.example.com/ "
            "certificate verify failed",
        ),
    ],
    ids=lambda value: type(value).__name__,
)
def test_an_endpoint_or_certificate_problem_keeps_its_text(
    error: Exception, text: str
) -> None:
    """It is what is needed to correct a region or a certificate."""
    database = AthenaDatabase(URL)
    fake = _wire(database)

    def fail(**_: Any) -> Any:
        raise error

    fake.start_query_execution = fail  # type: ignore[method-assign]

    with pytest.raises(type(error)) as caught:
        database.execute("SELECT 1")

    assert caught.value is error
    assert str(caught.value) == text


def test_an_endpoint_that_cannot_be_reached_is_an_infrastructure_error() -> None:
    error = EndpointConnectionError(endpoint_url="https://athena.us-esat-1.example/")

    assert is_infrastructure_error(error)


@pytest.mark.parametrize(
    "stop_error",
    [
        _client_error("InvalidSignatureException"),
        ConnectionClosedError(endpoint_url="https://athena.us-east-1.amazonaws.com/"),
    ],
    ids=lambda e: type(e).__name__,
)
def test_a_failed_stop_does_not_log_what_aws_said_about_the_credentials(
    caplog: pytest.LogCaptureFixture, stop_error: Exception
) -> None:
    """The stop fails while the first error is being handled, so a traceback of
    the second would carry the first."""
    database = AthenaDatabase(URL)
    fake = _wire(database)
    fake.stop_error = stop_error

    def rejected(**_: Any) -> Any:
        raise _client_error("InvalidSignatureException")

    fake.get_query_execution = rejected  # type: ignore[method-assign]

    with caplog.at_level(logging.DEBUG), pytest.raises(RuntimeError):
        database.execute("SELECT 1")

    assert "Failed to stop Athena query q1" in caplog.text
    assert "Could not connect to Athena" in caplog.text
    assert "SECRET-FROM-AWS" not in caplog.text


@pytest.mark.parametrize("call", ["get_paginator", "batch_get_query_execution"])
def test_credentials_rejected_while_reading_history_are_logged_as_such(
    caplog: pytest.LogCaptureFixture, call: str
) -> None:
    database = AthenaDatabase(HISTORY_URL)
    fake = _wire(database)
    fake.history = {"primary": [["h0"]]}

    def rejected(*_: Any, **__: Any) -> Any:
        raise _client_error("InvalidSignatureException")

    setattr(fake, call, rejected)

    with caplog.at_level(logging.ERROR, logger=athena.__name__):
        assert database.get_queries().empty

    exc_info = caplog.records[0].exc_info
    assert exc_info is not None and exc_info[1] is not None
    assert is_infrastructure_error(exc_info[1])
    # ``caplog.text`` is what is written out, traceback included.
    assert "Could not connect to Athena" in caplog.text
    assert "SECRET-FROM-AWS" not in caplog.text


@pytest.mark.parametrize("code", ["AccessDeniedException", "InvalidRequestException"])
def test_a_refusal_that_is_not_about_the_credentials_is_raised_unchanged(
    code: str,
) -> None:
    """Another query may well be allowed, so this one is not a dead connection."""
    database = AthenaDatabase(URL)
    fake = _wire(database)
    error = _client_error(code)

    def refused(**_: Any) -> Any:
        raise error

    fake.start_query_execution = refused  # type: ignore[method-assign]

    with pytest.raises(ClientError) as caught:
        database.execute("SELECT 1")

    assert caught.value is error
    assert not is_infrastructure_error(caught.value)


def test_a_statement_inside_the_cap_is_not_stopped(clock: _Clock) -> None:
    database = AthenaDatabase(URL)
    fake = _wire(database)
    fake.states = ["RUNNING", "RUNNING", "SUCCEEDED"]

    database.execute("SELECT 1", timeout_s=30)

    assert fake.stopped == []


def test_athenas_own_timeout_is_a_statement_timeout() -> None:
    database = AthenaDatabase(URL)
    fake = _wire(database)
    fake.states = ["FAILED"]
    fake.status = {"StateChangeReason": "Query timeout"}

    with pytest.raises(StatementTimeout):
        database.execute("SELECT * FROM huge", timeout_s=3600)


_CAST_OF_A_TIMEOUT = "INVALID_CAST_ARGUMENT: Cannot cast 'query timeout' to INT"


@pytest.mark.parametrize(
    ("reason", "error_type", "timed_out"),
    [
        ("unrelated", 206, True),
        ("unrelated", 210, True),
        (" QUERY TIMEOUT", None, True),
        ("Query timed out", None, True),
        # Where there is a type, it decides against the text too.
        ("Query timeout", 1001, False),
        # The failure quotes a value from the statement.
        (_CAST_OF_A_TIMEOUT, 1001, False),
        (_CAST_OF_A_TIMEOUT, None, False),
    ],
)
@pytest.mark.parametrize("timeout_s", [3600, None])
def test_athenas_own_timeout_is_told_from_a_failure_that_mentions_one(
    timeout_s: float | None, reason: str, error_type: int | None, timed_out: bool
) -> None:
    database = AthenaDatabase(URL)
    fake = _wire(database)
    fake.states = ["FAILED"]
    fake.status = {"StateChangeReason": reason}
    if error_type is not None:
        fake.status["AthenaError"] = {"ErrorType": error_type}

    with pytest.raises((StatementTimeout, AthenaQueryError)) as caught:
        database.execute("SELECT * FROM huge", timeout_s=timeout_s)

    # Without a cap there is no statement timeout to report.
    expected = StatementTimeout if timed_out and timeout_s else AthenaQueryError
    assert type(caught.value) is expected
    assert not is_resource_exhausted(caught.value)


def test_athenas_own_timeout_without_a_cap_is_a_query_error() -> None:
    database = AthenaDatabase(URL)
    fake = _wire(database)
    fake.states = ["FAILED"]
    fake.status = {"StateChangeReason": "Query timeout"}

    with pytest.raises(AthenaQueryError, match="Query timeout"):
        database.execute("SELECT * FROM huge")


def test_an_interrupted_wait_stops_the_statement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An abandoned Athena query keeps scanning, and billing, until it ends."""
    database = AthenaDatabase(URL)
    fake = _wire(database)
    fake.states = ["RUNNING"]

    def interrupted(seconds: float) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(athena, "_sleep", interrupted)

    with pytest.raises(KeyboardInterrupt):
        database.execute("SELECT * FROM huge")

    assert fake.stopped == ["q1"]


def test_a_failed_stop_does_not_hide_the_timeout(clock: _Clock) -> None:
    database = AthenaDatabase(URL)
    fake = _wire(database)
    fake.states = ["RUNNING"]
    fake.stop_error = RuntimeError("AccessDenied: athena:StopQueryExecution")

    with pytest.raises(StatementTimeout):
        database.execute("SELECT * FROM huge", timeout_s=1)


# ----------------------------------------------------------------------
# Metadata
# ----------------------------------------------------------------------


def test_get_schemas_lists_the_catalogs_databases() -> None:
    database = AthenaDatabase(URL)
    fake = _wire(database)
    fake.pages = [_page([("schema_name", "varchar")], [["finance"], ["sales"]])]

    assert database.get_schemas() == ["finance", "sales"]
    assert '"information_schema"."schemata"' in fake.started[0]["QueryString"]
    assert "schema_name <> 'information_schema'" in fake.started[0]["QueryString"]


def test_get_schemas_keeps_to_a_pinned_schema() -> None:
    database = AthenaDatabase(f"{URL}?schema=Sales")
    fake = _wire(database)
    fake.pages = [_page([("schema_name", "varchar")], [["sales"]])]

    assert database.get_schemas() == ["sales"]
    assert "schema_name IN ('sales')" in fake.started[0]["QueryString"]


def test_get_schemas_keeps_to_the_allowlist() -> None:
    database = AthenaDatabase(URL, schemas=["sales", "finance"])
    fake = _wire(database)

    database.get_schemas()

    assert "schema_name IN ('finance', 'sales')" in fake.started[0]["QueryString"]


def test_no_allowlist_still_excludes_information_schema() -> None:
    database = AthenaDatabase(URL)
    fake = _wire(database)

    database.get_tables()

    assert "table_schema <> 'information_schema'" in fake.started[0]["QueryString"]


def test_schema_allowlist_is_pushed_down_as_escaped_literals() -> None:
    database = AthenaDatabase(URL, schemas=["Sales", "o'brien"])
    fake = _wire(database)

    database.get_columns()

    assert "table_schema IN ('sales', 'o''brien')" in fake.started[0]["QueryString"]


def test_a_pinned_schema_seeds_the_allowlist() -> None:
    database = AthenaDatabase(URL + "?schema=sales")
    fake = _wire(database)

    database.get_tables()

    assert "table_schema IN ('sales')" in fake.started[0]["QueryString"]


def test_tables_carry_the_canonical_table_type() -> None:
    database = AthenaDatabase(URL)
    fake = _wire(database)
    columns = [
        ("table_schema", "varchar"),
        ("table_name", "varchar"),
        ("table_type", "varchar"),
    ]
    fake.pages = [
        _page(columns, [["sales", "orders", "base table"], ["sales", "v", "view"]])
    ]

    frame = database.get_tables()

    assert frame["table_type"].tolist() == ["base table", "view"]
    assert "WHEN 'VIEW' THEN 'view'" in fake.started[0]["QueryString"]


def test_nullability_is_a_boolean() -> None:
    database = AthenaDatabase(URL)
    fake = _wire(database)
    fake.pages = [
        _page(
            [
                ("table_schema", "varchar"),
                ("table_name", "varchar"),
                ("column_name", "varchar"),
                ("data_type", "varchar"),
                ("is_nullable", "boolean"),
                ("ordinal_position", "bigint"),
            ],
            [
                ["sales", "orders", "id", "bigint", "true", "1"],
                ["sales", "orders", "placed_at", "timestamp", "false", "2"],
            ],
        )
    ]

    frame = database.get_columns()

    assert "is_nullable = 'YES' AS is_nullable" in fake.started[0]["QueryString"]
    assert frame["is_nullable"].dtype == bool
    assert frame["is_nullable"].tolist() == [True, False]
    assert frame["ordinal_position"].tolist() == [1, 2]


def test_a_bigint_beside_a_null_keeps_its_exact_value() -> None:
    """pandas would read the column as float64 and round past 2**53. The name
    is repeated because a result may do that too."""
    database = AthenaDatabase(URL)
    fake = _wire(database)
    fake.pages = [
        _page(
            [("id", "bigint"), ("id", "bigint"), ("n", "integer")],
            [["9007199254740993", "1", "7"], [None, "2", "8"]],
        )
    ]

    frame = database.execute("SELECT 1")

    assert frame.iloc[:, 0].tolist() == [9007199254740993, None]
    assert frame.iloc[:, 1].tolist() == [1, 2]
    assert frame.iloc[:, 1].dtype == "int64"
    assert frame["n"].dtype == "int64"


def test_rows_outside_the_allowlist_are_dropped_whatever_their_case() -> None:
    database = AthenaDatabase(URL, schemas=["Sales"])
    fake = _wire(database)
    columns = [
        ("table_schema", "varchar"),
        ("table_name", "varchar"),
        ("table_type", "varchar"),
    ]
    fake.pages = [
        _page(
            columns,
            [["sales", "orders", "base table"], ["finance", "ledger", "base table"]],
        )
    ]

    assert database.get_tables()["table_name"].tolist() == ["orders"]


def test_empty_metadata_results_keep_the_expected_columns() -> None:
    database = AthenaDatabase(URL)
    fake = _wire(database)
    fake.pages = [{"ResultSet": {"Rows": [], "ResultSetMetadata": {"ColumnInfo": []}}}]

    assert list(database.get_tables().columns) == [
        "table_schema",
        "table_name",
        "table_type",
    ]
    assert list(database.get_columns().columns) == [
        "table_schema",
        "table_name",
        "column_name",
        "data_type",
        "is_nullable",
        "ordinal_position",
    ]
    assert list(database.get_views().columns) == [
        "table_schema",
        "table_name",
        "view_definition",
    ]


def test_views_are_empty_when_the_catalog_cannot_list_them() -> None:
    database = AthenaDatabase(URL)
    fake = _wire(database)
    fake.states = ["FAILED"]
    fake.status = {"StateChangeReason": "NOT_SUPPORTED: views"}

    frame = database.get_views()

    assert frame.empty
    assert list(frame.columns) == ["table_schema", "table_name", "view_definition"]


@pytest.mark.parametrize(
    ("state", "reason"),
    [
        ("FAILED", "Insufficient Lake Formation permission(s) on views"),
        ("FAILED", "GENERIC_INTERNAL_ERROR: Rate exceeded"),
        ("CANCELLED", "Query cancelled by user"),
    ],
)
def test_a_view_listing_that_failed_is_not_mistaken_for_no_views(
    state: str, reason: str
) -> None:
    database = AthenaDatabase(URL)
    fake = _wire(database)
    fake.states = [state]
    fake.status = {"StateChangeReason": reason}

    with pytest.raises(AthenaQueryError) as caught:
        database.get_views()

    assert reason in str(caught.value)


def test_a_view_listing_that_never_ran_is_not_mistaken_for_no_views() -> None:
    database = AthenaDatabase(URL)
    fake = _wire(database)

    def refused(**request: Any) -> dict[str, str]:
        raise RuntimeError("AccessDeniedException: athena:StartQueryExecution")

    fake.start_query_execution = refused  # type: ignore[method-assign]

    with pytest.raises(RuntimeError, match="AccessDenied"):
        database.get_views()


def test_keys_are_empty_frames_not_errors() -> None:
    database = AthenaDatabase(URL)
    fake = _wire(database)

    assert list(database.get_pks().columns) == [
        "table_schema",
        "table_name",
        "column_name",
        "ordinal_position",
    ]
    assert list(database.get_fks().columns) == [
        "table_schema",
        "table_name",
        "column_name",
        "referenced_schema",
        "referenced_table",
        "referenced_column",
    ]
    assert fake.started == []


# ----------------------------------------------------------------------
# Query history
# ----------------------------------------------------------------------

NOW = datetime.now(timezone.utc)


def _execution(
    query: str,
    *,
    ended_hours_ago: float = 1,
    state: str = "SUCCEEDED",
    statement_type: str = "DML",
    substatement_type: str | None = "SELECT",
    catalog: str | None = "awsdatacatalog",
    database: str | None = None,
) -> dict[str, Any]:
    ended = NOW - timedelta(hours=ended_hours_ago)
    execution: dict[str, Any] = {
        "Query": query,
        "StatementType": statement_type,
        "Status": {
            "State": state,
            "SubmissionDateTime": ended - timedelta(seconds=30),
            "CompletionDateTime": ended,
        },
        "QueryExecutionContext": {"Catalog": catalog} if catalog else {},
    }
    if database:
        execution["QueryExecutionContext"]["Database"] = database
    if substatement_type:
        execution["SubstatementType"] = substatement_type
    return execution


def _with_history(
    database: AthenaDatabase, workgroup: str, executions: list[dict[str, Any]]
) -> _FakeAthena:
    fake = _wire(database)
    names = [f"h{index}" for index in range(len(executions))]
    fake.executions = dict(zip(names, executions))
    # Two to a page, so the walk across pages is exercised.
    fake.history = {workgroup: [names[i : i + 2] for i in range(0, len(names), 2)]}
    return fake


def test_history_is_not_read_unless_the_connection_opts_in() -> None:
    database = AthenaDatabase(URL)
    fake = _with_history(database, "primary", [_execution("SELECT 1")])

    frame = database.get_queries(hours=24)

    assert list(frame.columns) == ["end_time", "query_text"]
    assert frame.empty
    # Not asked for, so AWS is not asked either.
    assert fake.paginated == []
    assert fake.batches == []


def test_a_named_history_workgroup_is_not_read_without_opting_in() -> None:
    database = AthenaDatabase(URL + "?history_workgroup=analysts")
    fake = _with_history(database, "analysts", [_execution("SELECT 1")])

    assert database.get_queries().empty
    assert fake.paginated == []


def test_history_returns_recent_successful_selects_newest_first() -> None:
    database = AthenaDatabase(HISTORY_URL)
    _with_history(
        database,
        "primary",
        [
            _execution("SELECT 1", ended_hours_ago=3),
            _execution("SELECT 2", ended_hours_ago=1),
            _execution("WITH a AS (SELECT 3) SELECT * FROM a", ended_hours_ago=2),
        ],
    )

    frame = database.get_queries(hours=24)

    assert list(frame.columns) == ["end_time", "query_text"]
    assert frame["query_text"].tolist() == [
        "SELECT 2",
        "WITH a AS (SELECT 3) SELECT * FROM a",
        "SELECT 1",
    ]


def test_history_without_a_catalog_belongs_to_the_default_one() -> None:
    """Athena leaves the catalog out of an execution that ran in the default
    one, so a connection to another catalog must not take it as its own."""
    executions = [_execution("SELECT * FROM orders", catalog=None, database="sales")]
    default = AthenaDatabase(HISTORY_URL)
    _with_history(default, "primary", executions)
    other = AthenaDatabase("athena://us-east-1/lake?include_query_history=true")
    _with_history(other, "primary", executions)

    assert default.get_queries(hours=24)["query_text"].tolist() == [
        'SELECT * FROM "sales".orders'
    ]
    assert other.get_queries(hours=24).empty


def test_history_keeps_a_query_that_waited_long_before_it_ran() -> None:
    """An execution is in the window by when it ended. One queued for hours in
    a capacity reservation was submitted long before and still belongs."""
    queued = _execution("SELECT queued", ended_hours_ago=1)
    queued["Status"]["SubmissionDateTime"] = NOW - timedelta(hours=40)
    old = _execution("SELECT old", ended_hours_ago=30)
    database = AthenaDatabase(HISTORY_URL)
    _with_history(database, "primary", [queued, old])

    frame = database.get_queries(hours=24)

    assert frame["query_text"].tolist() == ["SELECT queued"]


def test_history_leaves_out_what_is_not_worth_learning_from() -> None:
    database = AthenaDatabase(HISTORY_URL)
    _with_history(
        database,
        "primary",
        [
            _execution("SELECT kept FROM t", database="sales"),
            _execution(MARKER + "SELECT * FROM t LIMIT 1000"),
            _execution("SELECT * FROM information_schema.tables"),
            _execution("SELECT broken", state="FAILED"),
            _execution("SHOW TABLES", statement_type="DDL", substatement_type=None),
            _execution("INSERT INTO t SELECT 1", substatement_type="INSERT"),
            _execution("SELECT elsewhere FROM t", catalog="other_catalog"),
            _execution("SELECT stale FROM t", ended_hours_ago=30),
        ],
    )

    frame = database.get_queries(hours=24)

    assert frame["query_text"].tolist() == ['SELECT kept FROM "sales".t']


@pytest.mark.parametrize(
    ("query", "kept"),
    [
        ("SELECT * FROM sales.events WHERE source <> 'information_schema'", True),
        ("SELECT information_schema FROM sales.events", True),
        ("SELECT * FROM information_schema.tables", False),
        ('SELECT * FROM "INFORMATION_SCHEMA".tables', False),
        ("SELECT * FROM awsdatacatalog.Information_Schema.columns", False),
        (
            "SELECT * FROM sales.events WHERE t IN"
            " (SELECT table_name FROM information_schema.tables)",
            False,
        ),
    ],
)
def test_history_leaves_out_only_statements_that_read_the_metadata_schema(
    query: str, kept: bool
) -> None:
    assert _history_after(query) == sorted([query] * kept + ["SELECT 1"])


@pytest.mark.parametrize(
    ("query", "kept"),
    [
        (
            "SELECT * FROM TABLE(other_catalog.system.query("
            "query => 'SELECT id FROM t')) x JOIN sales.orders o ON o.id = x.id",
            False,
        ),
        ("SELECT * FROM TABLE(sequence(1, 3)) s, sales.orders", False),
        ("SELECT * FROM sales.orders CROSS JOIN UNNEST(xs) AS u(x)", True),
        ("SELECT * FROM UNNEST(ARRAY[1, 2]) AS u(x), sales.orders", True),
        (
            "SELECT * FROM sales.orders o CROSS JOIN LATERAL (SELECT o.id) p",
            True,
        ),
        ("SELECT * FROM (VALUES 1, 2) v(x), sales.orders", True),
        ("SELECT * FROM sales.orders TABLESAMPLE BERNOULLI (10)", True),
    ],
)
def test_history_leaves_out_a_statement_that_reads_a_table_function(
    query: str, kept: bool
) -> None:
    """It can run SQL in another catalog, which its name does not show."""
    assert _history_after(query) == sorted([query] * kept + ["SELECT 1"])


def test_history_leaves_out_a_bare_table_of_the_metadata_schema() -> None:
    database = AthenaDatabase(HISTORY_URL)
    _with_history(
        database,
        "primary",
        [
            _execution("SELECT * FROM tables", database="information_schema"),
            _execution("SELECT * FROM sales.t", database="information_schema"),
        ],
    )

    assert database.get_queries()["query_text"].tolist() == ["SELECT * FROM sales.t"]


def test_history_without_a_completion_time_uses_the_submission_time() -> None:
    recent, old = _execution("SELECT 1"), _execution("SELECT 2", ended_hours_ago=30)
    for execution in (recent, old):
        del execution["Status"]["CompletionDateTime"]
    database = AthenaDatabase(HISTORY_URL)
    _with_history(database, "primary", [recent, old])

    frame = database.get_queries(hours=24)

    assert frame["query_text"].tolist() == ["SELECT 1"]
    assert frame["end_time"].tolist() == [recent["Status"]["SubmissionDateTime"]]


def test_an_empty_history_page_does_not_end_the_walk() -> None:
    database = AthenaDatabase(HISTORY_URL)
    fake = _wire(database)
    fake.executions = {"a": _execution("SELECT 1")}
    fake.history = {"primary": [[], ["a"]]}

    assert database.get_queries()["query_text"].tolist() == ["SELECT 1"]
    # AWS refuses a batch of no IDs, so none is asked for.
    assert fake.batches == [["a"]]


@pytest.mark.parametrize(
    ("name", "limit", "said"),
    [
        ("_QUERY_HISTORY_SCAN_LIMIT", 4, "4 executions examined"),
        ("_QUERY_HISTORY_LIMIT", 4, "4 statements kept"),
        # Six is all there is, so nothing was left behind.
        ("_QUERY_HISTORY_SCAN_LIMIT", 6, None),
        ("_QUERY_HISTORY_LIMIT", 6, None),
    ],
)
def test_a_history_walk_that_a_limit_ends_early_says_so(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    name: str,
    limit: int,
    said: str | None,
) -> None:
    monkeypatch.setattr(athena, name, limit)
    database = AthenaDatabase(HISTORY_URL + "&history_workgroup=analysts")
    _with_history(
        database, "analysts", [_execution(f"SELECT 'HIDDEN', {n}") for n in range(6)]
    )

    with caplog.at_level(logging.WARNING, logger=athena.__name__):
        database.get_queries()

    messages = [record.getMessage() for record in caplog.records]
    if said is None:
        assert messages == []
    else:
        assert len(messages) == 1
        assert "analysts" in messages[0] and said in messages[0]
        assert "HIDDEN" not in messages[0]


def test_history_leaves_out_queries_run_in_a_schema_that_was_not_ingested() -> None:
    """``orders`` in ``finance`` is not the ``orders`` that was ingested."""
    database = AthenaDatabase(HISTORY_URL, schemas=["Sales"])
    _with_history(
        database,
        "primary",
        [
            _execution("SELECT 1 FROM orders", database="sales"),
            _execution("SELECT 2 FROM orders", database="finance"),
            _execution("SELECT 3 FROM sales.orders"),
            _execution("SELECT 4 FROM sales.orders", database="finance"),
        ],
    )

    assert sorted(database.get_queries()["query_text"]) == [
        'SELECT 1 FROM "sales".orders',
        "SELECT 3 FROM sales.orders",
    ]


@pytest.mark.parametrize("database_field", [{}, {"Database": ""}, {"Database": None}])
@pytest.mark.parametrize(
    ("schemas", "expected"),
    [
        (["sales"], []),
        (["sales", "Default"], ['SELECT * FROM "default".orders']),
        (None, ['SELECT * FROM "default".orders']),
    ],
)
def test_history_without_a_database_ran_in_the_default_one(
    schemas: list[str] | None, expected: list[str], database_field: dict[str, Any]
) -> None:
    """Its ``orders`` is ``default.orders``, not the ``orders`` in ``sales``."""
    execution = _execution("SELECT * FROM orders")
    execution["QueryExecutionContext"].update(database_field)
    database = AthenaDatabase(HISTORY_URL, schemas=schemas)
    _with_history(database, "primary", [execution])

    assert database.get_queries()["query_text"].tolist() == expected


@pytest.mark.parametrize(
    ("query", "kept"),
    [
        ("SELECT * FROM sales.orders", True),
        ("SELECT * FROM orders", False),
        ("SELECT * FROM sales.orders o JOIN items i ON i.id = o.id", False),
        ("SELECT * FROM sales.orders WHERE id IN (SELECT id FROM items)", False),
        ("SELECT * FROM (sales.orders CROSS JOIN items)", False),
        # A CTE is not a table, whatever the case it is written in.
        ("WITH Recent AS (SELECT * FROM sales.orders) SELECT * FROM recent", True),
        ("WITH orders AS (SELECT * FROM orders) SELECT * FROM orders", False),
        ("SELECT FROM WHERE (", False),
        ("SELECT * FROM sales.items, (TABLE orders) t", False),
        ("WITH a AS (TABLE orders) SELECT * FROM a", False),
        ("TABLE orders", False),
        ("VALUES 1, 2", True),
        ("VALUES ((SELECT max(n) FROM orders))", False),
    ],
)
def test_history_without_a_database_is_dropped_only_for_a_bare_table(
    query: str, kept: bool
) -> None:
    """Only a bare name reads ``default``, which was not ingested here."""
    database = AthenaDatabase(HISTORY_URL, schemas=["sales"])
    _with_history(database, "primary", [_execution(query)])

    assert database.get_queries()["query_text"].tolist() == ([query] if kept else [])


def test_history_is_not_narrowed_without_a_schema_allowlist() -> None:
    database = AthenaDatabase(HISTORY_URL)
    _with_history(
        database, "primary", [_execution("SELECT 1 FROM orders", database="finance")]
    )

    assert database.get_queries()["query_text"].tolist() == [
        'SELECT 1 FROM "finance".orders'
    ]


def test_history_reads_the_text_of_executions_without_a_substatement_type() -> None:
    kept = [
        "SELECT 1",
        "with a AS (SELECT 2) SELECT * FROM a",
        "/* nightly */ -- revenue\n(SELECT 3)",
    ]
    writes = [
        "INSERT INTO t SELECT 1",
        "MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN DELETE",
        "UNLOAD (SELECT 1) TO 's3://bucket/out/' WITH (format = 'PARQUET')",
        "-- select\nDELETE FROM t",
        "SELECTED",
    ]
    database = AthenaDatabase(HISTORY_URL)
    _with_history(
        database,
        "primary",
        [_execution(query, substatement_type=None) for query in kept + writes],
    )

    assert sorted(database.get_queries()["query_text"]) == sorted(kept)


def test_one_old_execution_does_not_end_the_history_walk() -> None:
    """The API does not promise newest-first, so an old execution says
    nothing about the ones listed after it."""
    database = AthenaDatabase(HISTORY_URL)
    fake = _with_history(
        database,
        "primary",
        [
            _execution("SELECT 1", ended_hours_ago=1),
            _execution("SELECT stray", ended_hours_ago=40),
            _execution("SELECT 2", ended_hours_ago=2),
            _execution("SELECT 3", ended_hours_ago=3),
        ],
    )

    frame = database.get_queries(hours=24)

    assert fake.batches == [["h0", "h1"], ["h2", "h3"]]
    assert frame["query_text"].tolist() == ["SELECT 1", "SELECT 2", "SELECT 3"]


def test_a_page_with_nothing_recent_does_not_end_the_history_walk() -> None:
    """Nor does a whole page of old executions: one inside the window can
    still be listed after it."""
    database = AthenaDatabase(HISTORY_URL)
    fake = _with_history(
        database,
        "primary",
        [
            _execution("SELECT 1", ended_hours_ago=1),
            _execution("SELECT 2", ended_hours_ago=2),
            _execution("SELECT old", ended_hours_ago=40),
            _execution("SELECT older", ended_hours_ago=41),
            _execution("SELECT late", ended_hours_ago=3),
            _execution("SELECT ancient", ended_hours_ago=43),
        ],
    )

    frame = database.get_queries(hours=24)

    assert fake.batches == [["h0", "h1"], ["h2", "h3"], ["h4", "h5"]]
    assert frame["query_text"].tolist() == ["SELECT 1", "SELECT 2", "SELECT late"]


def test_old_executions_count_toward_the_scan_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no stop at old executions, the scan limit is what bounds a
    workgroup whose history is long."""
    monkeypatch.setattr(athena, "_QUERY_HISTORY_SCAN_LIMIT", 4)
    database = AthenaDatabase(HISTORY_URL)
    fake = _with_history(
        database,
        "primary",
        [
            _execution("SELECT 1", ended_hours_ago=1),
            _execution("SELECT old", ended_hours_ago=40),
            _execution("SELECT older", ended_hours_ago=41),
            _execution("SELECT oldest", ended_hours_ago=42),
            _execution("SELECT unreached", ended_hours_ago=2),
            _execution("SELECT ancient", ended_hours_ago=43),
        ],
    )

    frame = database.get_queries(hours=24)

    assert fake.batches == [["h0", "h1"], ["h2", "h3"]]
    assert frame["query_text"].tolist() == ["SELECT 1"]


def test_history_stops_at_the_statement_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The walk ends at the page that reaches the limit, and what that page
    holds beyond it is cut, oldest first."""
    monkeypatch.setattr(athena, "_QUERY_HISTORY_LIMIT", 3)
    database = AthenaDatabase(HISTORY_URL)
    fake = _with_history(
        database,
        "primary",
        [_execution(f"SELECT {n}", ended_hours_ago=n) for n in range(1, 7)],
    )

    frame = database.get_queries(hours=24)

    assert fake.batches == [["h0", "h1"], ["h2", "h3"]]
    assert frame["query_text"].tolist() == ["SELECT 1", "SELECT 2", "SELECT 3"]


def test_a_batch_that_returns_no_executions_does_not_end_the_history_walk() -> None:
    """Athena can hand a whole batch back unprocessed, which says nothing
    about how old its executions are."""
    database = AthenaDatabase(HISTORY_URL)
    fake = _with_history(
        database,
        "primary",
        [
            _execution("SELECT skipped 1", ended_hours_ago=1),
            _execution("SELECT skipped 2", ended_hours_ago=1),
            _execution("SELECT 3", ended_hours_ago=2),
        ],
    )
    answer = fake.batch_get_query_execution

    def first_batch_unprocessed(QueryExecutionIds: list[str]) -> dict[str, Any]:  # noqa: N803
        if QueryExecutionIds == ["h0", "h1"]:
            fake.batches.append(list(QueryExecutionIds))
            return {
                "QueryExecutions": [],
                "UnprocessedQueryExecutionIds": [
                    {"QueryExecutionId": name} for name in QueryExecutionIds
                ],
            }
        return answer(QueryExecutionIds)

    fake.batch_get_query_execution = first_batch_unprocessed  # type: ignore[method-assign]

    frame = database.get_queries(hours=24)

    assert fake.batches == [["h0", "h1"], ["h2"]]
    assert frame["query_text"].tolist() == ["SELECT 3"]


def test_history_is_read_from_the_named_workgroups() -> None:
    database = AthenaDatabase(
        HISTORY_URL
        + "&workgroup=ontology&history_workgroup=analysts&history_workgroup=dbt"
    )
    fake = _wire(database)
    fake.executions = {
        "a": _execution("SELECT from_analysts"),
        "d": _execution("SELECT from_dbt"),
        "o": _execution("SELECT from_ontology"),
    }
    fake.history = {"analysts": [["a"]], "dbt": [["d"]], "ontology": [["o"]]}

    frame = database.get_queries()

    assert sorted(frame["query_text"]) == ["SELECT from_analysts", "SELECT from_dbt"]


def test_an_unreadable_workgroup_does_not_discard_the_others() -> None:
    database = AthenaDatabase(
        HISTORY_URL + "&history_workgroup=locked&history_workgroup=analysts"
    )
    fake = _wire(database)
    fake.history_errors = {
        "locked": RuntimeError("AccessDenied: athena:ListQueryExecutions")
    }
    fake.executions = {"a": _execution("SELECT from_analysts")}
    fake.history = {"analysts": [["a"]]}

    frame = database.get_queries()

    assert frame["query_text"].tolist() == ["SELECT from_analysts"]


def test_a_busy_workgroup_does_not_use_up_the_next_ones_allowance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(athena, "_QUERY_HISTORY_SCAN_LIMIT", 2)
    database = AthenaDatabase(
        HISTORY_URL + "&history_workgroup=busy&history_workgroup=quiet"
    )
    fake = _wire(database)
    fake.executions = {
        "b1": _execution("SELECT b1", ended_hours_ago=5),
        "b2": _execution("SELECT b2", ended_hours_ago=6),
        "b3": _execution("SELECT b3", ended_hours_ago=7),
        "q1": _execution("SELECT q1", ended_hours_ago=1),
        "q2": _execution("SELECT q2", ended_hours_ago=2),
    }
    fake.history = {"busy": [["b1", "b2"], ["b3"]], "quiet": [["q1"], ["q2"]]}

    frame = database.get_queries()

    # busy stops at its own limit; quiet is still walked past its first page.
    assert frame["query_text"].tolist() == [
        "SELECT q1",
        "SELECT q2",
        "SELECT b1",
        "SELECT b2",
    ]


def test_unprocessed_batches_still_count_toward_the_scan_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A batch handed back unprocessed does not end the walk, so it has to
    count: otherwise a run of them would be walked without any bound."""
    monkeypatch.setattr(athena, "_QUERY_HISTORY_SCAN_LIMIT", 4)
    database = AthenaDatabase(HISTORY_URL)
    fake = _wire(database)
    fake.history = {"primary": [["h0", "h1"], ["h2", "h3"], ["h4", "h5"]]}

    def unprocessed(QueryExecutionIds: list[str]) -> dict[str, Any]:  # noqa: N803
        fake.batches.append(list(QueryExecutionIds))
        return {
            "QueryExecutions": [],
            "UnprocessedQueryExecutionIds": [
                {"QueryExecutionId": name} for name in QueryExecutionIds
            ],
        }

    fake.batch_get_query_execution = unprocessed  # type: ignore[method-assign]

    frame = database.get_queries(hours=24)

    # Four listed executions is the limit; the third page is never fetched.
    assert fake.batches == [["h0", "h1"], ["h2", "h3"]]
    assert frame.empty


def test_history_that_cannot_be_read_does_not_fail_ingestion() -> None:
    database = AthenaDatabase(HISTORY_URL)
    fake = _wire(database)
    fake.history_errors = {
        "primary": RuntimeError("AccessDenied: athena:ListQueryExecutions")
    }

    frame = database.get_queries()

    assert frame.empty
    assert list(frame.columns) == ["end_time", "query_text"]


def test_history_is_empty_for_a_quiet_workgroup() -> None:
    database = AthenaDatabase(HISTORY_URL)
    _wire(database)

    frame = database.get_queries()

    assert isinstance(frame, pd.DataFrame)
    assert list(frame.columns) == ["end_time", "query_text"]


# ----------------------------------------------------------------------
# Lifecycle
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("SELECT * FROM orders", 'SELECT * FROM "sales".orders'),
        ('SELECT * FROM "orders" o', 'SELECT * FROM "sales"."orders" o'),
        ("SELECT * FROM finance.orders", "SELECT * FROM finance.orders"),
        (
            "SELECT o.id -- caf\u00e9\nFROM orders o, items",
            'SELECT o.id -- caf\u00e9\nFROM "sales".orders o, "sales".items',
        ),
        # A CTE is not a table, even one named like the table it reads.
        (
            "WITH orders AS (SELECT * FROM orders) SELECT * FROM orders",
            'WITH orders AS (SELECT * FROM "sales".orders) SELECT * FROM orders',
        ),
        # Athena ignores the case of names, quoted or not.
        (
            "WITH recent AS (SELECT Id FROM Orders) SELECT Id FROM RECENT",
            'WITH recent AS (SELECT Id FROM "sales".Orders) SELECT Id FROM RECENT',
        ),
        (
            'WITH "Recent" AS (SELECT 1 AS a) SELECT a FROM recent, Items',
            'WITH "Recent" AS (SELECT 1 AS a) SELECT a FROM recent, "sales".Items',
        ),
        (
            "WITH Orders AS (SELECT * FROM ORDERS) SELECT * FROM orders",
            'WITH Orders AS (SELECT * FROM "sales".ORDERS) SELECT * FROM orders',
        ),
        (
            "SELECT 1 FROM Orders JOIN finance.orders ON true",
            'SELECT 1 FROM "sales".Orders JOIN finance.orders ON true',
        ),
        (
            "SELECT 1 FROM finance.orders JOIN Orders ON true",
            'SELECT 1 FROM finance.orders JOIN "sales".Orders ON true',
        ),
        (
            "SELECT 1 FROM a WHERE EXISTS (SELECT 1 FROM b WHERE b.i = a.i)"
            " UNION SELECT 1 FROM c",
            'SELECT 1 FROM "sales".a WHERE EXISTS'
            ' (SELECT 1 FROM "sales".b WHERE b.i = a.i)'
            ' UNION SELECT 1 FROM "sales".c',
        ),
        (
            "SELECT x FROM t CROSS JOIN UNNEST(arr) AS u(x)",
            'SELECT x FROM "sales".t CROSS JOIN UNNEST(arr) AS u(x)',
        ),
        # ``TABLE`` is a keyword, but quoted it is an ordinary table.
        ('SELECT * FROM "table"', 'SELECT * FROM "sales"."table"'),
        (
            "SELECT * FROM orders AS table_alias",
            'SELECT * FROM "sales".orders AS table_alias',
        ),
        (
            "SELECT * FROM (VALUES 1, 2) v(x), orders FOR VERSION AS OF 7",
            'SELECT * FROM (VALUES 1, 2) v(x), "sales".orders FOR VERSION AS OF 7',
        ),
        (
            'SELECT * FROM "sales"."orders", awsdatacatalog.sales.items',
            'SELECT * FROM "sales"."orders", awsdatacatalog.sales.items',
        ),
        (
            "SELECT * FROM orders WHERE day = (SELECT max(day) FROM orders)",
            'SELECT * FROM "sales".orders'
            ' WHERE day = (SELECT max(day) FROM "sales".orders)',
        ),
        (
            "SELECT * FROM finance.orders WHERE id IN (SELECT id FROM orders)",
            'SELECT * FROM finance.orders WHERE id IN (SELECT id FROM "sales".orders)',
        ),
        (
            "SELECT (SELECT max(n) FROM items) FROM orders o"
            " CROSS JOIN LATERAL (SELECT o.n FROM parts) p",
            'SELECT (SELECT max(n) FROM "sales".items) FROM "sales".orders o'
            ' CROSS JOIN LATERAL (SELECT o.n FROM "sales".parts) p',
        ),
        (
            "SELECT * FROM (orders CROSS JOIN items) TABLESAMPLE BERNOULLI (10)",
            'SELECT * FROM ("sales".orders CROSS JOIN "sales".items)'
            " TABLESAMPLE BERNOULLI (10)",
        ),
        (
            "SELECT * FROM orders MATCH_RECOGNIZE (PATTERN (A) DEFINE A AS true) m",
            'SELECT * FROM "sales".orders MATCH_RECOGNIZE'
            " (PATTERN (A) DEFINE A AS true) m",
        ),
        (
            "WITH RECURSIVE t(n) AS"
            " (SELECT n FROM orders UNION ALL SELECT n + 1 FROM t) SELECT * FROM t",
            "WITH RECURSIVE t(n) AS"
            ' (SELECT n FROM "sales".orders UNION ALL SELECT n + 1 FROM t)'
            " SELECT * FROM t",
        ),
        (
            "WITH a AS (WITH b AS (SELECT * FROM orders) SELECT * FROM b)"
            " (SELECT * FROM a) EXCEPT (SELECT * FROM b)",
            'WITH a AS (WITH b AS (SELECT * FROM "sales".orders) SELECT * FROM b)'
            ' (SELECT * FROM a) EXCEPT (SELECT * FROM "sales".b)',
        ),
        (
            'SELECT "table" AS t, table_x.id FROM orders table_x',
            'SELECT "table" AS t, table_x.id FROM "sales".orders table_x',
        ),
        # Joins in parentheses, with and without an alias.
        (
            "SELECT * FROM (orders JOIN items ON true) AS pair",
            'SELECT * FROM ("sales".orders JOIN "sales".items ON true) AS pair',
        ),
        (
            "WITH o AS (SELECT * FROM orders)"
            " SELECT * FROM (o JOIN items ON true) AS pair",
            'WITH o AS (SELECT * FROM "sales".orders)'
            ' SELECT * FROM (o JOIN "sales".items ON true) AS pair',
        ),
        ("SELECT * FROM (orders) AS o", 'SELECT * FROM ("sales".orders) AS o'),
        (
            "SELECT * FROM ((orders JOIN items ON true) JOIN parts ON true) x",
            'SELECT * FROM (("sales".orders JOIN "sales".items ON true)'
            ' JOIN "sales".parts ON true) x',
        ),
        (
            "SELECT * FROM ((orders JOIN items ON true) y JOIN parts ON true) x",
            'SELECT * FROM (("sales".orders JOIN "sales".items ON true) y'
            ' JOIN "sales".parts ON true) x',
        ),
        (
            "SELECT * FROM parts JOIN (orders JOIN items ON true) x ON true",
            'SELECT * FROM "sales".parts'
            ' JOIN ("sales".orders JOIN "sales".items ON true) x ON true',
        ),
        (
            "WITH a AS (SELECT * FROM (orders JOIN items ON true) x)"
            " SELECT * FROM a WHERE EXISTS"
            " (SELECT 1 FROM (parts JOIN a ON true) z)",
            'WITH a AS (SELECT * FROM ("sales".orders JOIN "sales".items ON true) x)'
            " SELECT * FROM a WHERE EXISTS"
            ' (SELECT 1 FROM ("sales".parts JOIN a ON true) z)',
        ),
        (
            "SELECT * FROM (orders JOIN (SELECT * FROM items) i"
            " ON i.id = (SELECT max(id) FROM parts)) x",
            'SELECT * FROM ("sales".orders JOIN (SELECT * FROM "sales".items) i'
            ' ON i.id = (SELECT max(id) FROM "sales".parts)) x',
        ),
        # A CTE is visible to the ones after it and to the query, not before.
        (
            "WITH a AS (SELECT * FROM b), b AS (SELECT * FROM a) SELECT * FROM b",
            'WITH a AS (SELECT * FROM "sales".b), b AS (SELECT * FROM a)'
            " SELECT * FROM b",
        ),
        ("VALUES 1, 2", "VALUES 1, 2"),
        (
            "VALUES ((SELECT max(n) FROM orders))",
            'VALUES ((SELECT max(n) FROM "sales".orders))',
        ),
        # What follows the semicolon is not a second statement.
        ("SELECT * FROM sales.orders; -- audit",) * 2,
        (
            "-- caf\u00e9\nSELECT * FROM orders; -- orders",
            '-- caf\u00e9\nSELECT * FROM "sales".orders; -- orders',
        ),
        ("SELECT * FROM orders; /* a */", 'SELECT * FROM "sales".orders; /* a */'),
        ("SELECT * FROM orders;;", 'SELECT * FROM "sales".orders;;'),
        (
            "SELECT 1 UNION ALL VALUES ((SELECT max(n) FROM orders))",
            'SELECT 1 UNION ALL VALUES ((SELECT max(n) FROM "sales".orders))',
        ),
    ],
)
def test_history_names_the_database_a_bare_table_was_read_from(
    query: str, expected: str
) -> None:
    database = AthenaDatabase(HISTORY_URL, schemas=["sales", "finance"])
    _with_history(database, "primary", [_execution(query, database="sales")])

    assert database.get_queries()["query_text"].tolist() == [expected]


@pytest.mark.parametrize("database_name", ["sales", None])
@pytest.mark.parametrize("schemas", [["sales", "finance"], ["default"], None])
@pytest.mark.parametrize(
    "query",
    [
        "SELECT FROM WHERE (",
        "SELECT * FROM orders; SELECT * FROM items; -- audit",
        # sqlglot has no reading of the query ``TABLE orders``: it takes the
        # keyword for a table, or the whole for a column with an alias.
        "TABLE orders",
        "SELECT * FROM (TABLE orders) t",
        "SELECT * FROM (table orders), items",
        "WITH a AS (TABLE orders) SELECT * FROM a, customers",
        "SELECT (TABLE orders) FROM sales.customers",
        "SELECT 1 FROM sales.customers WHERE id = ANY (table orders)",
        "SELECT 1 FROM sales.customers WHERE id IN (TABLE orders)",
        "SELECT 1 FROM sales.customers WHERE EXISTS (TABLE orders)",
    ],
)
def test_history_leaves_out_a_statement_whose_tables_are_not_known(
    query: str, schemas: list[str] | None, database_name: str | None
) -> None:
    """A bare name left in the text could be linked to the wrong schema."""
    database = AthenaDatabase(HISTORY_URL, schemas=schemas)
    _with_history(database, "primary", [_execution(query, database=database_name)])

    assert database.get_queries().empty


def test_a_statement_nested_too_deeply_to_read_does_not_end_the_history_walk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """How deep is too deep depends on how sqlglot was built, so the error is
    raised here rather than provoked."""
    parse = athena.sqlglot.parse_one

    def too_deep_for_orders(text: str, **options: Any) -> Any:
        if "orders" in text:
            raise RecursionError("maximum recursion depth exceeded")
        return parse(text, **options)

    monkeypatch.setattr(athena.sqlglot, "parse_one", too_deep_for_orders)

    assert _history_after("SELECT * FROM (SELECT * FROM orders)") == ["SELECT 1"]


def test_history_reads_a_statement_with_hundreds_of_ctes() -> None:
    """Each reads the one before it; the first and the last also read a table."""
    ctes = ["c0 AS (SELECT * FROM orders)"]
    ctes += [f"c{n} AS (SELECT * FROM C{n - 1})" for n in range(1, 300)]
    query = f"WITH {', '.join(ctes)} SELECT * FROM c299, c0, items, c300"
    database = AthenaDatabase(HISTORY_URL)
    _with_history(database, "primary", [_execution(query, database="sales")])

    assert database.get_queries()["query_text"].tolist() == [
        query.replace("FROM orders", 'FROM "sales".orders').replace(
            "items, c300", '"sales".items, "sales".c300'
        )
    ]


@pytest.mark.parametrize("ctes", ["", "WITH recent AS (SELECT * FROM items) "])
def test_history_reads_a_union_of_hundreds_of_branches(ctes: str) -> None:
    branches = ["SELECT * FROM orders", "SELECT * FROM Recent"] * 100
    query = ctes + " UNION ALL ".join(branches)
    expected = query.replace("FROM orders", 'FROM "sales".orders').replace(
        "FROM items", 'FROM "sales".items'
    )
    if not ctes:
        expected = expected.replace("FROM Recent", 'FROM "sales".Recent')
    database = AthenaDatabase(HISTORY_URL)
    _with_history(database, "primary", [_execution(query, database="sales")])

    assert database.get_queries()["query_text"].tolist() == [expected]


def test_tables_are_found_in_a_tree_deeper_than_the_recursion_limit() -> None:
    """sqlglot nests one level deeper for every branch of a long ``UNION ALL``.
    The tree is built by hand, so that only the walk over it is tested."""
    levels = sys.getrecursionlimit() + 100
    statement: exp.Expression = exp.select("*").from_("orders")
    for _ in range(levels):
        statement = exp.Union(
            this=statement, expression=exp.select("*").from_("items"), distinct=False
        )

    tables = athena._tables_outside_ctes(statement)  # noqa: SLF001

    assert len(tables) == levels + 1


def _history_after(query: str) -> list[str]:
    """Read *query* and one ordinary statement listed after it."""
    database = AthenaDatabase(HISTORY_URL)
    _with_history(
        database,
        "primary",
        [_execution(query, database="sales"), _execution("SELECT 1")],
    )
    return sorted(database.get_queries()["query_text"])


@pytest.mark.parametrize(
    "query",
    [
        "SELECT * FROM orders WHERE v IS JSON WITH UNIQUE KEYS",
        "SELECT JSON_QUERY(v, 'lax $.a' WITH WRAPPER) FROM orders",
        "SELECT * FROM orders CROSS JOIN UNNEST(xs) WITH ORDINALITY AS t(x, n)",
        "SELECT CAST(d AS TIMESTAMP WITH TIME ZONE) FROM orders",
        "SELECT * FROM orders ORDER BY id FETCH FIRST 3 ROWS WITH TIES",
        "SELECT a, count(*) FROM orders GROUP BY a WITH ROLLUP",
    ],
)
def test_a_with_that_defines_no_cte_is_read_like_any_other_text(query: str) -> None:
    qualified = query.replace("FROM orders", 'FROM "sales".orders')

    assert _history_after(query) == sorted([qualified, "SELECT 1"])


def test_a_create_table_as_select_in_the_history_is_left_out() -> None:
    query = "CREATE TABLE x WITH (format = 'PARQUET') AS SELECT * FROM orders"

    assert _history_after(query) == ["SELECT 1"]


def test_an_unexpected_parser_error_does_not_end_the_history_walk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parse = athena.sqlglot.parse_one

    def fail_on_orders(text: str, **options: Any) -> Any:
        if "orders" in text:
            raise AttributeError("a shape the parser did not expect")
        return parse(text, **options)

    monkeypatch.setattr(athena.sqlglot, "parse_one", fail_on_orders)

    assert _history_after("SELECT * FROM orders") == ["SELECT 1"]


def test_history_links_a_bare_table_to_the_schema_it_ran_in() -> None:
    from auto_ontology.catalog.parsers.sqlglot_extractor import (
        extract_tables_and_columns,
    )

    database = AthenaDatabase(HISTORY_URL, schemas=["sales", "finance"])
    _with_history(
        database, "primary", [_execution("SELECT id FROM orders", database="sales")]
    )
    columns = pd.DataFrame({"table_name": ["orders"], "column_name": ["id"]})
    # ``finance`` comes first, which is where a bare name used to land.
    schemas = {
        name: SimpleNamespace(
            columns_df=columns, table_exists=lambda table: table == "orders"
        )
        for name in ("finance", "sales")
    }
    text = database.get_queries()["query_text"].iloc[0]

    matches = extract_tables_and_columns(text, ["athena"], schemas).tables

    assert [match.schema_name for match in matches.values()] == ["sales"]


@pytest.mark.parametrize(
    ("catalog", "query", "kept"),
    [
        ("AwsDataCatalog", "SELECT id FROM sales.orders", True),
        ("AwsDataCatalog", "SELECT id FROM awsdatacatalog.sales.orders", True),
        ("AwsDataCatalog", 'SELECT id FROM "AWSDATACATALOG".sales.orders', True),
        ("AwsDataCatalog", "SELECT id FROM other_catalog.sales.orders", False),
        ("AwsDataCatalog", 'SELECT id FROM "s3tablescatalog/bkt".sales.orders', False),
        (
            "AwsDataCatalog",
            "WITH o AS (SELECT id FROM lake.sales.orders)"
            " SELECT o.id FROM o JOIN sales.orders s ON s.id = o.id",
            False,
        ),
        (
            "s3tablescatalog%2Fbkt",
            'SELECT id FROM "s3tablescatalog/bkt".sales.orders',
            True,
        ),
        ("s3tablescatalog%2Fbkt", "SELECT id FROM awsdatacatalog.sales.orders", False),
    ],
)
def test_history_leaves_out_a_statement_that_reads_another_catalog(
    catalog: str, query: str, kept: bool
) -> None:
    """The extractor drops the catalog, so it would be linked to this one's
    ``sales.orders``."""
    from auto_ontology.catalog.parsers.sqlglot_extractor import (
        extract_tables_and_columns,
    )

    database = AthenaDatabase(
        f"athena://us-east-1/{catalog}?include_query_history=true"
    )
    _with_history(
        database, "primary", [_execution(query, catalog=database.database_name)]
    )

    texts = database.get_queries()["query_text"].tolist()

    assert texts == ([query] if kept else [])
    schemas = {
        "sales": SimpleNamespace(
            columns_df=pd.DataFrame({"table_name": ["orders"], "column_name": ["id"]}),
            table_exists=lambda table: table == "orders",
        )
    }
    for text in texts:
        matches = extract_tables_and_columns(text, ["athena"], schemas).tables
        assert [match.schema_name for match in matches.values()] == ["sales"]


def test_a_failure_on_a_later_page_keeps_the_history_already_read() -> None:
    database = AthenaDatabase(HISTORY_URL)
    fake = _with_history(
        database, "primary", [_execution(f"SELECT {n}") for n in range(4)]
    )
    read = fake.batch_get_query_execution

    def fail_on_the_second_page(QueryExecutionIds: list[str]) -> dict[str, Any]:
        if fake.batches:
            raise RuntimeError("ThrottlingException")
        return read(QueryExecutionIds)

    fake.batch_get_query_execution = fail_on_the_second_page  # type: ignore[method-assign]

    assert sorted(database.get_queries()["query_text"]) == ["SELECT 0", "SELECT 1"]


def test_one_schema_named_in_two_cases_is_still_the_default_database() -> None:
    database = AthenaDatabase(URL, schemas=["Sales", "sales"])
    fake = _wire(database)

    database.execute("SELECT 1")

    context = fake.started[0]["QueryExecutionContext"]
    assert context["Database"].casefold() == "sales"


def test_ping_runs_a_real_query() -> None:
    database = AthenaDatabase(URL)
    fake = _wire(database)

    database.ping()

    assert '"information_schema"."schemata"' in fake.started[0]["QueryString"]


def test_close_releases_the_client() -> None:
    database = AthenaDatabase(URL)
    fake = _wire(database)

    database.close()

    assert fake.closed is True
    assert database._athena is None  # noqa: SLF001


def test_an_error_while_closing_is_not_raised() -> None:
    database = AthenaDatabase(URL)
    fake = _wire(database)

    def fail() -> None:
        raise OSError("already closed")

    fake.close = fail  # type: ignore[method-assign]

    database.close()

    assert database._athena is None  # noqa: SLF001


# ----------------------------------------------------------------------
# API contract
# ----------------------------------------------------------------------
#
# The fake client above accepts any request. These run the connector against a
# real ``boto3`` client under botocore's stubber, which validates every request
# and response against the Athena service model, still without a network call.


def _stubbed(url: str) -> tuple[AthenaDatabase, Any]:
    from botocore.stub import Stubber

    database = AthenaDatabase(url)
    return database, Stubber(database._client())  # noqa: SLF001


def test_a_statement_matches_the_athena_api_model() -> None:
    database, stub = _stubbed(
        "athena://AKIAEXAMPLE:secret@us-east-1/lake"
        "?workgroup=ontology&output_location=s3://bucket/out/&schema=sales"
    )
    stub.add_response(
        "start_query_execution",
        {"QueryExecutionId": "q-1"},
        {
            "QueryString": MARKER + "SELECT n FROM t WHERE n > ?",
            "QueryExecutionContext": {"Catalog": "lake", "Database": "sales"},
            "WorkGroup": "ontology",
            "ResultConfiguration": {"OutputLocation": "s3://bucket/out/"},
            "ExecutionParameters": ["1"],
        },
    )
    stub.add_response(
        "get_query_execution",
        {
            "QueryExecution": {
                "QueryExecutionId": "q-1",
                "StatementType": "DML",
                "Status": {"State": "SUCCEEDED"},
            }
        },
        {"QueryExecutionId": "q-1"},
    )
    stub.add_response(
        "get_query_results",
        _page([("n", "integer")], [["2"]]),
        {"QueryExecutionId": "q-1", "MaxResults": 1000},
    )

    with stub:
        frame = database.execute("SELECT n FROM t WHERE n > ?", [1])
        stub.assert_no_pending_responses()

    assert frame["n"].tolist() == [2]


def test_a_timeout_matches_the_athena_api_model(clock: _Clock) -> None:
    database, stub = _stubbed("athena://AKIAEXAMPLE:secret@us-east-1")
    stub.add_response("start_query_execution", {"QueryExecutionId": "q-1"})
    running = {
        "QueryExecution": {"QueryExecutionId": "q-1", "Status": {"State": "RUNNING"}}
    }
    # One status request: the deadline is read before the next one is sent.
    stub.add_response("get_query_execution", running, {"QueryExecutionId": "q-1"})
    stub.add_response("stop_query_execution", {}, {"QueryExecutionId": "q-1"})

    with stub, pytest.raises(StatementTimeout):
        database.execute("SELECT * FROM huge", timeout_s=0.1)

    stub.assert_no_pending_responses()


def test_query_history_matches_the_athena_api_model() -> None:
    database, stub = _stubbed(
        "athena://AKIAEXAMPLE:secret@us-east-1?workgroup=wg&include_query_history=true"
    )
    stub.add_response(
        "list_query_executions",
        {"QueryExecutionIds": ["q-1"]},
        {"WorkGroup": "wg", "MaxResults": 50},
    )
    stub.add_response(
        "batch_get_query_execution",
        {"QueryExecutions": [{"QueryExecutionId": "q-1", **_execution("SELECT 1")}]},
        {"QueryExecutionIds": ["q-1"]},
    )

    with stub:
        frame = database.get_queries()
        stub.assert_no_pending_responses()

    assert frame["query_text"].tolist() == ["SELECT 1"]
