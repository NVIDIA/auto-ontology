# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import itertools
import logging
import time
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

import pytest
from pytest import MonkeyPatch

from auto_ontology.connectors.connection_string_factory import build_connection_string
from auto_ontology.connectors.registry import (
    _SECRET_QUERY_NAME,
    PostgresDatabase,
    create_connector,
    get_connectors,
    invalidate_connectors_cache,
    parse_connection_strings,
    redact_connection_string,
)


@pytest.mark.parametrize(
    "connection_string, expected",
    [
        (
            "postgresql://test-secret:test-secret@db.example/test",
            "postgresql://test-secret:***@db.example/test",
        ),
        (
            "postgresql://my-test-secret:test-secret@db.example/test",
            "postgresql://my-test-secret:***@db.example/test",
        ),
        (
            "postgresql://user:p%40ss%3Aword@[::1]:5432/test",
            "postgresql://user:***@[::1]:5432/test",
        ),
        ("postgresql://user@db.example/test", "postgresql://user@db.example/test"),
        ("postgresql://user:@db.example/test", "postgresql://user:@db.example/test"),
        ("postgresql://:secret@db.example/test", "postgresql://:***@db.example/test"),
        (
            "postgresql://user:p/ss@db.example/test",
            "postgresql://user:***@db.example/test",
        ),
        (
            "postgresql://user:p?ss@db.example/test",
            "postgresql://user:***@db.example/test",
        ),
        (
            "postgresql://user:p#ss@db.example/test",
            "postgresql://user:***@db.example/test",
        ),
        (
            "postgresql://user:p@ss@db.example/test",
            "postgresql://user:***@db.example/test",
        ),
        (
            "postgresql://user:p/s?a=1#b@db.example:5432/test?token=SECRET#frag",
            "postgresql://user:***@db.example:5432/test?token=***",
        ),
        (
            "postgresql://user:p/s?a=1#b@db.example:5432/test?token=SECRET&db=x#frag",
            "postgresql://user:***@db.example:5432/test?token=***&db=x#frag",
        ),
        (
            "postgresql://user:p?token=foo@db.example/test",
            "postgresql://user:***",
        ),
        (
            "postgresql://user:p@a/b@db.example/test",
            "postgresql://user:***@db.example/test",
        ),
        (
            "postgresql://user:p@a?k=v@db.example/test",
            "postgresql://user:***@db.example/test",
        ),
        (
            "postgresql://user:p@a#b@db.example/test",
            "postgresql://user:***@db.example/test",
        ),
        (
            "postgresql://user:p[ss@db.example/test",
            "postgresql://user:***@db.example/test",
        ),
        (
            "postgresql://user:secret\u2100pw@db.example/test",
            "postgresql://user:***@db.example/test",
        ),
        (
            "postgresql://user:secret@/mydb?host=/var/run/postgresql",
            "postgresql://user:***@/mydb?host=/var/run/postgresql",
        ),
        (
            "snowflake://alice@corp.com:secret@acct/db",
            "snowflake://alice@corp.com:***@acct/db",
        ),
        (
            "snowflake://alice@corp.com:p?k=v@acct?private_key=KEY",
            "snowflake://alice@corp.com:***@acct?private_key=***",
        ),
        (
            "snowflake://user:p?w@acct?%70rivate_key=PEM&warehouse=WH",
            "snowflake://user:***@acct?%70rivate_key=***&warehouse=WH",
        ),
        (
            "postgresql://u:secret@db.example/t?email=bob@example.com&token=SECRET",
            "postgresql://u:***@example.com&token=***",
        ),
        (
            "postgresql://u:secret@db.example/t?token=SECRET&email=bob@example.com",
            "postgresql://u:***@example.com",
        ),
        (
            "snowflake://u@acct:443?private_key=PEM&email=bob@example.com",
            "snowflake://u@acct:***@example.com",
        ),
        (
            "bigquery://proj?credentials=KEY&sa=bot@proj.iam.gserviceaccount.com",
            "bigquery://proj?credentials=***&sa=bot@proj.iam.gserviceaccount.com",
        ),
        (
            "bigquery://proj?%63redentials=KEY#frag",
            "bigquery://proj?%63redentials=***",
        ),
        (
            "bigquery://proj?%63redentials=KEY&location=US#frag",
            "bigquery://proj?%63redentials=***&location=US#frag",
        ),
        (
            "sqlite:///tmp/a:b/user@host.db",
            "sqlite:///tmp/a:b/user@host.db",
        ),
        (
            "snowflake://u:SECRET@bad&host/db",
            "snowflake://u:***@bad&host/db",
        ),
        (
            "snowflake://u:SECRET@bad=host/db",
            "snowflake://u:***@bad=host/db",
        ),
        (
            "snowflake://u:SECRET@bad host/db",
            "snowflake://u:***@bad host/db",
        ),
        (
            "snowflake://u:p/SECRET@bad&host/db",
            "snowflake://u:***@bad&host/db",
        ),
        (
            "snowflake://u:p?SECRET@bad&host/db",
            "snowflake://u:***@bad&host/db",
        ),
        (
            "snowflake://u:p?SECRET@bad&host",
            "snowflake://u:***@bad&host",
        ),
        (
            "snowflake://u:SECRET@bad&host/db?email=bob@example.com&private_key=KEY",
            "snowflake://u:***@example.com&private_key=***",
        ),
        (
            "snowflake://u@acct?private_key=KEY&note=bob@example.com/path",
            "snowflake://u@acct?private_key=***&note=bob@example.com/path",
        ),
        (
            "snowflake://u@acct?note=bob@example.com/path&private_key=KEY",
            "snowflake://u@acct?note=bob@example.com/path&private_key=***",
        ),
        (
            "snowflake://u@acct:443?private_key=KEY&note=bob@example.com/path",
            "snowflake://u@acct:***@example.com/path",
        ),
        (
            "snowflake://u:SECRET@acct?note=bob@example.com/path&private_key=KEY",
            "snowflake://u:***@example.com/path&private_key=***",
        ),
        (
            "snowflake://u:TOPSECRET?part@acct/db&x=1",
            "snowflake://u:***@acct/db&x=1",
        ),
        (
            "snowflake://u:p@SECRET?x=y@acct",
            "snowflake://u:***@acct",
        ),
        (
            "snowflake://alice@corp.com:1234?k=v@acct/db",
            "snowflake://alice@corp.com:***@acct/db",
        ),
        (
            "bigquery://proj?credentials=KEY&sa=bot@proj.iam.gserviceaccount.com/path",
            "bigquery://proj?credentials=***&sa=bot@proj.iam.gserviceaccount.com/path",
        ),
        (
            "bigquery://proj?credentials=KEY&sa=bot@proj.iam.gserviceaccount.com&credentials_file=/secrets/sa.json",
            "bigquery://proj?credentials=***&sa=bot@proj.iam.gserviceaccount.com&credentials_file=***",
        ),
        (
            'bigquery://proj?credentials={"type":"service_account","private_key":"KEY","client_email":"bot@proj.iam.gserviceaccount.com","token_uri":"https://oauth2.googleapis.com/token"}&location=US',
            "bigquery://proj?credentials=***&location=US",
        ),
        (
            "bigquery://proj?credentials=KEY&note=foo:bar@example.com/path",
            "bigquery://proj?credentials=***&note=foo:bar@example.com/path",
        ),
        (
            "bigquery://proj?credentials=KEY#bob@example.com/path",
            "bigquery://proj?credentials=***",
        ),
        (
            "bigquery://proj?credentials=KEY&location=US#bob@example.com/path",
            "bigquery://proj?credentials=***&location=US#bob@example.com/path",
        ),
        (
            "postgresql://[::1]:5432/t?token=SECRET&email=bob@example.com/path",
            "postgresql://[:***@example.com/path",
        ),
        (
            "//[::1]:5432/db?token=TEST_TOKEN",
            "//[::1]:5432/db?token=***",
        ),
        (
            "postgresql://[::1]:5432/db?token=SECRET&db=app",
            "postgresql://[::1]:5432/db?token=***&db=app",
        ),
        (
            "postgresql://[2001:db8::1]:5432/db?token=SECRET",
            "postgresql://[2001:db8::1]:5432/db?token=***",
        ),
        (
            "postgresql://user@[::1]:5432/db?token=SECRET",
            "postgresql://user@[::1]:5432/db?token=***",
        ),
        (
            "//[::1]:5432/TEST_PASSWORD@db",
            "//[:***@db",
        ),
        (
            "postgresql://[::1]:5432/TEST_PASSWORD@db",
            "postgresql://[:***@db",
        ),
        (
            "postgresql://[::1]/TEST_PASSWORD@db",
            "postgresql://[:***@db",
        ),
        (
            "postgresql://[user]:1234?k=v@db.example/test",
            "postgresql://[user]:***@db.example/test",
        ),
        (
            "//db.example:5432/t?access_token@scope=TEST_TOKEN",
            "//db.example:***",
        ),
        (
            "postgresql://db.example:5432/t?a=1&access_token@scope=TEST_TOKEN&b=2",
            "postgresql://db.example:***&b=2",
        ),
        (
            "postgresql://db.example:5432/t?a=1&access_token@scope=TEST_TOKEN&password=SECOND",
            "postgresql://db.example:***&password=***",
        ),
        (
            "postgresql://db.example:5432/t?x=1?access_token@scope=TEST_TOKEN",
            "postgresql://db.example:***",
        ),
        (
            "postgresql://db.example:5432/t?token?foo@bar=TEST_TOKEN",
            "postgresql://db.example:***",
        ),
        (
            "postgresql://db.example:5432/t?token@foo?bar=TEST_TOKEN",
            "postgresql://db.example:***",
        ),
        (
            "postgresql://db.example:5432/t#access_token@scope=TEST_TOKEN",
            "postgresql://db.example:***",
        ),
        (
            "postgresql://user:p?access_token@db.example/test",
            "postgresql://user:***@db.example/test",
        ),
        (
            "//user:secret@host/db",
            "//user:***@host/db",
        ),
        (
            " //user:secret@host/db",
            "//user:***@host/db",
        ),
        (
            "/\t/user:secret@host/db",
            "//user:***@host/db",
        ),
        (
            "\x00/\t/user:secret@host/db",
            "//user:***@host/db",
        ),
        (
            "postgresql:\t//user:secret@host/db",
            "postgresql://user:***@host/db",
        ),
        (
            "postgresql:/\t/user:secret@host/db",
            "postgresql://user:***@host/db",
        ),
        (
            "snowflake://u@acct?private_\tkey=SECRET",
            "snowflake://u@acct?private_key=***",
        ),
        (
            "//user:p/ss@host/db?token=SECRET",
            "//user:***@host/db?token=***",
        ),
        (
            "//user:secret@bad&host/db",
            "//user:***@bad&host/db",
        ),
        (
            "//user:secret@host/db?redirect=https://other",
            "//user:***@host/db?redirect=https://other",
        ),
        (
            "///tmp/a:b/user@host.db",
            "///tmp/a:b/user@host.db",
        ),
    ],
)
def test_redact_masks_the_password_segment(
    connection_string: str, expected: str
) -> None:
    assert redact_connection_string(connection_string) == expected


@pytest.mark.parametrize(
    "connection_string, secret",
    [
        ("snowflake://u@acct?private_key=PEMBODY&warehouse=WH", "PEMBODY"),
        ("snowflake://u@acct?private_key_passphrase=PHRASE", "PHRASE"),
        ("kyuubi://u@h:10000/db?truststore_password=TSPW", "TSPW"),
        ("trino://u@h/hive?access_token=TOK", "TOK"),
        ("postgresql://u@h/db?password=PW", "PW"),
    ],
)
def test_redact_masks_secrets_in_the_query_string(
    connection_string: str, secret: str
) -> None:
    redacted = redact_connection_string(connection_string)
    assert secret not in redacted
    assert "***" in redacted


def test_redact_keeps_non_secret_query_params() -> None:
    redacted = redact_connection_string(
        "snowflake://u:pw@acct?warehouse=WH&database=DB&private_key=K"
    )
    assert redacted == "snowflake://u:***@acct?warehouse=WH&database=DB&private_key=***"


def test_connector_failure_logs_the_redacted_password(
    caplog: pytest.LogCaptureFixture,
) -> None:
    connection_string = "postgresql://test-secret:test-secret@db.example/test"
    with patch.object(
        PostgresDatabase,
        "__init__",
        side_effect=RuntimeError("test connection failure"),
    ):
        with (
            caplog.at_level(logging.ERROR),
            pytest.raises(RuntimeError, match="test connection failure"),
        ):
            create_connector(connection_string)

    assert "postgresql://test-secret:***@db.example/test" in caplog.text
    assert connection_string not in caplog.text


@pytest.mark.parametrize(
    "connection_string, secret",
    [
        ("postgresql://user:s3cr3t/pw@db.example/test", "s3cr3t/pw"),
        ("postgresql://user:s3cr3t?pw@db.example/test", "s3cr3t?pw"),
        ("postgresql://user:s3cr3t#pw@db.example/test", "s3cr3t#pw"),
    ],
)
def test_connector_failure_redacts_unencoded_delimiter_passwords(
    connection_string: str,
    secret: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with patch.object(
        PostgresDatabase,
        "__init__",
        side_effect=RuntimeError("connection refused"),
    ):
        with (
            caplog.at_level(logging.ERROR),
            pytest.raises(RuntimeError, match="connection refused"),
        ):
            create_connector(connection_string)

    assert "postgresql://user:***@db.example/test" in caplog.text
    assert secret not in caplog.text


@pytest.mark.parametrize(
    "connection_string",
    [
        "postgresql://user:top-secret\u2100pw@db.example/test",
        "postgresql://user:p[top-secret]/pw@db.example/test",
    ],
)
def test_create_connector_masks_urlparse_value_error_netloc(
    connection_string: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caller_logger = logging.getLogger("test.caller")
    with caplog.at_level(logging.WARNING):
        with pytest.raises(ValueError) as exc_info:
            create_connector(connection_string)

        exc = exc_info.value
        assert exc.__cause__ is None
        assert exc.__suppress_context__ is True
        assert "postgresql://user:***@db.example/test" in str(exc)
        assert "top-secret" not in str(exc)

        # Callers that log the re-raised exception (e.g. resolve_database_names,
        # _dialect_by_database_name) must not receive or log raw credentials.
        try:
            raise exc
        except ValueError as err:
            caller_logger.exception("failed to open connector")
            caller_logger.warning("could not connect (%s)", err)

    assert "postgresql://user:***@db.example/test" in caplog.text
    assert "top-secret" not in caplog.text


def test_create_connector_masks_port_parse_value_error_from_password(
    caplog: pytest.LogCaptureFixture,
) -> None:
    connection_string = "postgresql://user:top-secret/pw@db.example/test"
    with patch.object(
        PostgresDatabase,
        "__init__",
        side_effect=ValueError(
            "Port could not be cast to integer value as 'top-secret'"
        ),
    ):
        with caplog.at_level(logging.ERROR), pytest.raises(ValueError) as exc_info:
            create_connector(connection_string)

    exc = exc_info.value
    assert exc.__cause__ is None
    assert exc.__suppress_context__ is True
    assert "postgresql://user:***@db.example/test" in str(exc)
    assert "top-secret" not in str(exc)
    assert "top-secret" not in caplog.text


def test_connector_failure_redacts_malformed_host_password(
    caplog: pytest.LogCaptureFixture,
) -> None:
    connection_string = "snowflake://u:TOPSECRET@bad&host/db"
    with caplog.at_level(logging.ERROR), pytest.raises(ValueError, match="warehouse"):
        create_connector(connection_string)

    assert "snowflake://u:***@bad&host/db" in caplog.text
    assert "TOPSECRET" not in caplog.text


@pytest.mark.parametrize(
    "connection_string, secret, expected_logged",
    [
        (
            "snowflake://u@acct?private_key=TOPSECRET_KEY&note=bob@example.com/path",
            "TOPSECRET_KEY",
            "snowflake://u@acct?private_key=***&note=bob@example.com/path",
        ),
        (
            "snowflake://u:TOPSECRET_PW@acct?private_key=TOPSECRET_KEY&note=bob@example.com/path",
            "TOPSECRET",
            None,
        ),
        (
            "bigquery://proj?credentials=TOPSECRET_KEY&sa=bot@proj.iam.gserviceaccount.com/path",
            "TOPSECRET_KEY",
            "bigquery://proj?credentials=***&sa=bot@proj.iam.gserviceaccount.com/path",
        ),
        (
            'bigquery://proj?credentials={"type":"service_account","private_key":"TOPSECRET_KEY","client_email":"bot@proj.iam.gserviceaccount.com","token_uri":"https://evil.example/token"}&credentials_file=/secrets/sa.json',
            "TOPSECRET_KEY",
            "bigquery://proj?credentials=***&credentials_file=***",
        ),
    ],
)
def test_connector_failure_redacts_query_secrets_with_slash_after_at(
    connection_string: str,
    secret: str,
    expected_logged: str | None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.ERROR), pytest.raises(ValueError):
        create_connector(connection_string)

    assert secret not in caplog.text
    if expected_logged is not None:
        assert expected_logged in caplog.text


@pytest.mark.parametrize(
    "connection_string, expected_logged",
    [
        ("//user:TOPSECRET@host/db", "//user:***@host/db"),
        ("//user:TOPSECRET\u2100pw@host/db", "//user:***@host/db"),
        ("/\t/user:TOPSECRET@host/db", "//user:***@host/db"),
        ("/\t/user:TOPSECRET\u2100pw@host/db", "//user:***@host/db"),
        ("\x00/\t/user:TOPSECRET@host/db", "//user:***@host/db"),
        ("snowflake:\t//user:TOPSECRET@host/db", "snowflake://user:***@host/db"),
        ("snowflake:/\t/user:TOPSECRET@host/db", "snowflake://user:***@host/db"),
    ],
)
def test_connector_failure_redacts_scheme_relative_userinfo(
    connection_string: str,
    expected_logged: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.ERROR), pytest.raises(ValueError) as exc_info:
        create_connector(connection_string)

    assert expected_logged in caplog.text
    assert "TOPSECRET" not in caplog.text
    assert "TOPSECRET" not in str(exc_info.value)


@pytest.mark.parametrize(
    "connection_string, secret",
    [
        # CodeRabbit registry.py:214 — path containing &key=value must not drop masking.
        ("snowflake://u:TOPSECRET?part@acct/db&x=1", "TOPSECRET"),
        ("snowflake://u:TOPSECRET?part@bad&x=1", "TOPSECRET"),
        # CodeRabbit registry.py:229 — embedded password '@' must not be selected over final '@'.
        ("snowflake://u:p@TOPSECRET?x=y@acct", "TOPSECRET"),
        ("snowflake://u:p@TOPSECRET/db?x=y@acct", "TOPSECRET"),
        ("snowflake://u:p@TOPSECRET?x=y@acct/db&z=1", "TOPSECRET"),
        ("snowflake://alice@corp.com:1234?k=TOPSECRET@acct/db", "TOPSECRET"),
        # CodeRabbit architecture finding — BigQuery colon project + JSON credentials with '@' and '/'.
        (
            'bigquery://example.com:my-project?maximum_bytes_billed=invalid&credentials={"client_email":"bot@proj.iam.gserviceaccount.com"%2C"private_key":"-----BEGIN PRIVATE KEY-----\\nTOPSECRET/KEY\\n-----END PRIVATE KEY-----"%2C"token_uri":"https://oauth2.googleapis.com/token"}',
            "TOPSECRET",
        ),
        (
            'bigquery://example.com:my-project?credentials={"client_email":"bot@proj.iam.gserviceaccount.com"%2C"private_key":"TOPSECRET/KEY"}&maximum_bytes_billed=invalid',
            "TOPSECRET",
        ),
        (
            "bigquery://example.com:my-project?email=ops@example.com&credentials=TOPSECRET/PK",
            "TOPSECRET",
        ),
        (
            "bigquery://example.com:my-project#email=ops@example.com&token=TOPSECRET",
            "TOPSECRET",
        ),
        (
            "postgresql://db.example:5432?credentials=bot@example.com/TOPSECRET",
            "TOPSECRET",
        ),
        # CodeRabbit architecture finding — unencoded '#' suffix inside query secret.
        (
            "snowflake://u@acct?warehouse=WH&database=DB&private_key=PEM&private_key_passphrase=prefix#TOPSECRET_SUFFIX",
            "TOPSECRET_SUFFIX",
        ),
        (
            "snowflake://u@acct?private_key_passphrase=#TOPSECRET_SUFFIX",
            "TOPSECRET_SUFFIX",
        ),
        (
            "snowflake://u@acct?private_key_passphrase=prefix#TOPSECRET_SUFFIX&extra=LEAK",
            "TOPSECRET_SUFFIX",
        ),
        (
            "bigquery://example.com:my-project?credentials=TOPSECRET_1#bot@TOPSECRET_2",
            "TOPSECRET_2",
        ),
        # Control-char obfuscated query secret name.
        (
            "snowflake://u@acct?private_\tkey=TOPSECRET",
            "TOPSECRET",
        ),
        # CodeRabbit registry.py:396 — IPv6-looking prefix must not bypass password masking when '@' follows.
        ("//[::1]:5432/TEST_PASSWORD@db", "TEST_PASSWORD"),
        ("postgresql://[::1]:5432/TEST_PASSWORD@db", "TEST_PASSWORD"),
        ("postgresql://[::1]:5432?k=TEST_PASSWORD@db", "TEST_PASSWORD"),
        ("postgresql://[::1]:5432#TEST_PASSWORD@db", "TEST_PASSWORD"),
        ("//[2001:db8::1]:5432/TEST_PASSWORD@db", "TEST_PASSWORD"),
        ("//[::1]:5432/t?access_token@scope=TEST_TOKEN", "TEST_TOKEN"),
        # CodeRabbit registry.py:399 — '@' inside a secret-classified query or fragment key.
        ("//db.example:5432/t?access_token@scope=TEST_TOKEN", "TEST_TOKEN"),
        ("postgresql://db.example:5432/t?access_token@scope=TEST_TOKEN", "TEST_TOKEN"),
        ("postgresql://db.example:5432/t?%74oken@scope=TEST_TOKEN", "TEST_TOKEN"),
        (
            "bigquery://example.com:my-project?credentials@v1=TEST_TOKEN#frag",
            "TEST_TOKEN",
        ),
        ("postgresql://db.example:5432/t#access_token@scope=TEST_TOKEN", "TEST_TOKEN"),
        (
            "postgresql://db.example:5432/t?x=1?access_token@scope=TEST_TOKEN",
            "TEST_TOKEN",
        ),
        ("postgresql://db.example:5432/t?token?foo@bar=TEST_TOKEN", "TEST_TOKEN"),
        ("postgresql://db.example:5432/t?token@foo?bar=TEST_TOKEN", "TEST_TOKEN"),
    ],
)
def test_redact_masks_cwe532_ambiguous_and_malformed_credentials(
    connection_string: str,
    secret: str,
) -> None:
    redacted = redact_connection_string(connection_string)
    assert secret not in redacted


@pytest.mark.parametrize(
    "connection_string, secret",
    [
        ("snowflake://u:TOPSECRET?part@acct/db&x=1", "TOPSECRET"),
        ("snowflake://u:p@TOPSECRET?x=y@acct", "TOPSECRET"),
        (
            'bigquery://example.com:my-project?maximum_bytes_billed=invalid&credentials={"client_email":"bot@proj.iam.gserviceaccount.com"%2C"private_key":"TOPSECRET/KEY"%2C"token_uri":"https://oauth2.googleapis.com/token"}',
            "TOPSECRET",
        ),
        (
            "snowflake://u@acct?warehouse=WH&database=DB&private_key=PEM&private_key_passphrase=prefix#TOPSECRET_SUFFIX",
            "TOPSECRET_SUFFIX",
        ),
        ("//[::1]:5432/TEST_PASSWORD@db", "TEST_PASSWORD"),
        ("//db.example:5432/t?access_token@scope=TEST_TOKEN", "TEST_TOKEN"),
    ],
)
def test_connector_failure_logs_no_cwe532_leaks(
    connection_string: str,
    secret: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.ERROR), pytest.raises(ValueError):
        create_connector(connection_string)

    assert secret not in caplog.text


def test_redact_delimiter_heavy_fragment_and_query_runs_in_linear_time(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Delimiter-heavy fragments and nested queries must format in linear O(N) time."""
    n = 50_000
    cases = [
        ("mysql://user:TOPSECRET@host/" + "#" * n + "token=FRAG_SECRET", "FRAG_SECRET"),
        (
            "mysql://user:TOPSECRET@host/#" + "&" * n + "token=FRAG_SECRET",
            "FRAG_SECRET",
        ),
        (
            "mysql://user:TOPSECRET@host/db?" + "a=1?" * (n // 4) + "token=Q_SECRET",
            "Q_SECRET",
        ),
        (
            "mysql://host:3306/" + "#" * n + "access_token@scope=SCAN_SECRET",
            "SCAN_SECRET",
        ),
    ]
    for url, secret in cases:
        start = time.perf_counter()
        redacted = redact_connection_string(url)
        elapsed = time.perf_counter() - start
        assert "TOPSECRET" not in redacted
        assert secret not in redacted
        assert elapsed < 2.0, f"Expected linear runtime, got {elapsed:.3f}s"

    # End-to-end MySQL reject path: malformed host pushes '/db' into a delimiter-heavy fragment.
    mysql_url = build_connection_string(
        {
            "type": "mysql",
            "host": "db.example#" + "#" * n,
            "user": "alice",
            "password": "MYSQL_PASSWORD",
            "database": "analytics",
        }
    )
    start = time.perf_counter()
    with (
        caplog.at_level(logging.ERROR),
        pytest.raises(ValueError, match="missing a database"),
    ):
        create_connector(mysql_url)
    elapsed = time.perf_counter() - start
    assert "MYSQL_PASSWORD" not in caplog.text
    assert elapsed < 2.0, f"Expected linear reject-path formatting, got {elapsed:.3f}s"


def test_redact_combinatorial_fuzz_never_leaks_credentials() -> None:
    """Combinatorial sweep across scheme-relative, control-char, delimiter, and query shapes."""
    pw = "PWSECRET99"
    qs1 = "QSECRET11"
    qs2 = "QSECRET22"

    prefixes = (
        "postgresql://",
        "snowflake://",
        "bigquery://",
        "//",
        " //",
        "/\t/",
        "\x00/\t/",
        "\u00a0\x00/\t/",
        "snowflake:\t//",
        "snowflake:/\t/",
        "bad!scheme://",
        "://",
    )
    pw_templates = (
        f"u:{pw}",
        f":{pw}",
        f"u:p/{pw}",
        f"u:p?{pw}",
        f"u:p#{pw}",
        f"u:p@{pw}?x=y",
        f"u:p@{pw}/db?x=y",
        f"u:p?token={pw}",
        f"u:p\\{pw}",
        f"u:p\x00{pw}",
        f"u:p\u2100{pw}",
        f"alice@corp.com:1234?k={pw}",
        f"[user]:1234?k={pw}",
        f"[::1]:5432/{pw}",
        f"[2001:db8::1]:5432/{pw}",
    )
    hosts = (
        "acct",
        "acct/db&x=1",
        "bad&host/db",
        "bad&x=1",
        "bad=host/db",
        "[::1]:5432/db",
    )
    query_tails = (
        "",
        f"?private_key={qs1}",
        f"?private_key_passphrase=pre#{qs1}&extra={qs2}",
        f"?private_\tkey={qs1}",
        f"?email=bob@example.com&token={qs1}",
        f'?credentials={{"client_email":"bot@proj.iam.gserviceaccount.com"%2C"private_key":"{qs1}/KEY"}}',
        f"#token={qs1}",
    )

    for pref, pw_t, host, qtail in itertools.product(
        prefixes, pw_templates, hosts, query_tails
    ):
        url = f"{pref}{pw_t}@{host}{qtail}"
        out = redact_connection_string(url)
        assert pw not in out, (url, out)
        if qs1 in url:
            assert qs1 not in out, (url, out)
        if qs2 in url:
            assert qs2 not in out, (url, out)

    colon_authorities = (
        "proj",
        "example.com:my-project",
        "db.example:5432",
        "u@acct:443",
        "[::1]:5432/t",
        "[2001:db8::1]:5432/t",
    )
    secret_queries = (
        f"?%63redentials={qs1}",
        f"?private_\tkey={qs1}",
        f"?TRUSTSTORE_DATA={qs1}#{qs2}",
        f'?maximum_bytes_billed=invalid&credentials={{"client_email":"bot@proj.iam.gserviceaccount.com"%2C"private_key":"{qs1}/KEY"%2C"token_uri":"https://oauth2.googleapis.com/token"}}',
        f'?credentials={{"client_email":"bot@proj.iam.gserviceaccount.com"%2C"private_key":"{qs1}/KEY"}}&maximum_bytes_billed=invalid',
        f"?email=ops@example.com&credentials={qs1}/PK",
        f"?credentials={qs1}#bot@{qs2}",
        f"?credentials=#{qs1}",
        f"?location=US?credentials=bot@proj/{qs1}",
        f"?access_token@scope={qs1}",
        f"?%74oken@scope={qs1}",
        f"?x=1?access_token@scope={qs1}",
        f"?token?foo@bar={qs1}",
        f"?token@foo?bar={qs1}",
        f"#access_token@scope={qs1}",
        f"#credentials=bot@{qs1}",
        f"#email=ops@example.com&token={qs1}",
    )

    for pref, auth, qcase in itertools.product(
        (*prefixes, "", "///", "sqlite:///"), colon_authorities, secret_queries
    ):
        url = f"{pref}{auth}{qcase}"
        out = redact_connection_string(url)
        if qs1 in url:
            assert qs1 not in out, (url, out)
        if qs2 in url:
            assert qs2 not in out, (url, out)

        # Differential check: any secret parsed by urlparse/parse_qs must be masked.
        try:
            parsed = urlparse(url)
        except ValueError:
            continue
        for k, vals in parse_qs(parsed.query, keep_blank_values=True).items():
            if k.lower() == "truststore_data" or _SECRET_QUERY_NAME.search(k):
                for val in vals:
                    for secret in (qs1, qs2):
                        if secret in val:
                            assert secret not in out, (url, out)


def test_parse_connection_strings_accepts_commas_and_newlines() -> None:
    raw = """
        postgresql://localhost/first
        clickhouse://localhost/second,

        snowflake://account?database=third
    """

    assert parse_connection_strings(raw) == [
        "postgresql://localhost/first",
        "clickhouse://localhost/second",
        "snowflake://account?database=third",
    ]


def test_parse_connection_strings_keeps_comma_separated_schemas_inside_uri() -> None:
    raw = (
        "postgresql://user:pass@localhost:5432/pagila?schemas=public,analytics,"
        "clickhouse://localhost/second"
    )

    assert parse_connection_strings(raw) == [
        "postgresql://user:pass@localhost:5432/pagila?schemas=public,analytics",
        "clickhouse://localhost/second",
    ]


def test_get_connectors_loads_multi_schema_postgres_from_env(
    monkeypatch: MonkeyPatch,
) -> None:
    class _FakePool:
        check_connection = staticmethod(lambda conn: None)

        def __init__(self, dsn: str, **kwargs: object) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr("auto_ontology.connectors.postgres.ConnectionPool", _FakePool)
    monkeypatch.setattr(
        PostgresDatabase,
        "execute",
        lambda self, sql, parameters=None, **kw: __import__("pandas").DataFrame(
            [["pagila"]]
        ),
    )
    monkeypatch.setattr("auto_ontology.dal.connections.list_connections", lambda: [])
    monkeypatch.setenv(
        "CONNECTION_STRINGS",
        "postgresql://user:pass@localhost:5432/pagila?schemas=public,analytics",
    )
    invalidate_connectors_cache()
    try:
        connectors = get_connectors()
        assert len(connectors) == 1
        assert isinstance(connectors[0], PostgresDatabase)
        assert connectors[0]._schemas == ["public", "analytics"]
    finally:
        invalidate_connectors_cache()
