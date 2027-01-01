# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Credential masking matches secret query names the way connectors decode them."""

from __future__ import annotations

import logging

import pytest

from auto_ontology.connectors.registry import (
    create_connector,
    redact_connection_string,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("bigquery://p?credentials=KEY", "bigquery://p?credentials=***"),
        ("bigquery://p?%63redentials=KEY", "bigquery://p?%63redentials=***"),
        (
            "bigquery://p?location=US&%43REDENTIALS=KEY",
            "bigquery://p?location=US&%43REDENTIALS=***",
        ),
        ("snowflake://u@a/d?private%5Fkey=KEY", "snowflake://u@a/d?private%5Fkey=***"),
        (
            "kyuubi://h?%74ruststore_data=AAAA",
            "kyuubi://h?%74ruststore_data=<keystore>",
        ),
        ("bigquery://p?location=US", "bigquery://p?location=US"),
    ],
)
def test_secret_query_values_are_masked_by_decoded_name(
    raw: str, expected: str
) -> None:
    assert redact_connection_string(raw) == expected


def test_userinfo_password_is_still_masked() -> None:
    assert (
        redact_connection_string("postgres://u:SECRET@h/db") == "postgres://u:***@h/db"
    )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            "athena://AKIAEXAMPLE:abc/def+gh@us-east-1/AwsDataCatalog",
            "athena://AKIAEXAMPLE:***",
        ),
        # A secret that starts like a port number, or with the slash itself.
        ("athena://AKIA:12/def@us-east-1/C", "athena://AKIA:***"),
        ("athena://AKIA:/def@us-east-1/C", "athena://AKIA:***"),
        ("athena://AKIA:ab@cd/ef@us-east-1/C", "athena://AKIA:***"),
        ("postgres://u:ab?cd@h/db", "postgres://u:***"),
        ("postgres://u:ab#cd@h/db", "postgres://u:***"),
        ("postgres://u:12?part=SECRET@db/app", "postgres://u:***"),
        ("postgres://u:a@b?part=SECRET@db/app", "postgres://u:***"),
        (
            "postgres://me@example.com:12?part=SECRET@db/app",
            "postgres://me@example.com:***",
        ),
        # The password's own ``?`` hides the name of the real query parameter.
        ("postgres://u:a?x=y@h/db?token=SECRET", "postgres://u:***"),
        # The ``@`` that closes the user info looks like part of a secret value.
        ("postgres://u:12/SECRET?token=x@h/db", "postgres://u:***"),
        ("postgres://db:badport/app?password=prefix@SECRET", "postgres://db:***"),
        # The host, or the scheme, was left out.
        ("athena://AKIA:abc/def", "athena://AKIA:***"),
        ("AKIA:abc/def@us-east-1/C", "AKIA:***"),
        # No user name: what precedes the ``@`` may be a secret on its own.
        ("athena://abc/def+gh@us-east-1/AwsDataCatalog", "athena://***"),
        ("athena://abc/def@us-east-1/C?output_location=s3://b", "athena://***"),
        ("athena://abc/d:ef@us-east-1/C", "athena://***"),
        ("bigquery://p?credentials=KEY&x@y", "bigquery://***"),
        # Valid, but indistinguishable from the above.
        ("postgres://h/db?email=me@example.com", "postgres://***"),
        ("postgres://h:5432/db?email=me@example.com", "postgres://h:***"),
        ("postgres://u:pw@h/db?email=me@example.com", "postgres://u:***"),
    ],
)
def test_everything_after_the_user_is_masked_when_the_password_end_is_unclear(
    raw: str, expected: str
) -> None:
    assert redact_connection_string(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("postgres://u:a@b@h:5432/db?x=1", "postgres://u:***@h:5432/db?x=1"),
        ("postgres://u:pw@h1:1,h2:2/db", "postgres://u:***@h1:1,h2:2/db"),
        ("postgres://u:pw@[::1]:5432/db", "postgres://u:***@[::1]:5432/db"),
        # A file path has no user info, but one written by mistake is masked.
        ("sqlite://u:SECRET@h/x.db", "sqlite://u:***@h/x.db"),
        ("sqlite://u:SECRET@h/dir@x/file.db", "sqlite://u:***@h/dir@x/file.db"),
        ("duckdb://u:SECRET@h/x.db?opt=a@b", "duckdb://u:***@h/x.db?opt=a@b"),
    ],
)
def test_a_well_formed_url_keeps_its_host(raw: str, expected: str) -> None:
    assert redact_connection_string(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # Full-width ``:``, ``@`` and ``/``.
        ("postgres://u\uff1aSECRET@h/db", "postgres://***"),
        ("postgres://u\uff1aSECRET\uff20h/db", "postgres://***"),
        ("postgres://SECRET\uff0fx@h/db", "postgres://***"),
        ("sqlite://u\uff1aSECRET@h/x.db", "sqlite://***"),
        # An unclosed bracket.
        ("postgres://u:SECRET[b@h/db", "postgres://***"),
        # ``urlparse`` accepts a look-alike after the host part.
        ("postgres://u:12/SECRET\uff20h/db", "postgres://u:***"),
        (
            "athena://us-east-1/C?endpoint_url=u%3ASECRET%EF%BC%A0h",
            "athena://us-east-1/C?endpoint_url=***",
        ),
    ],
)
def test_a_url_urlparse_rejects_or_misreads_is_masked(raw: str, expected: str) -> None:
    assert redact_connection_string(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "athena://us-east-1/AwsDataCatalog?workgroup=w",
        "postgres://h:5432/db",
        "postgres://u@h:5432/db",
        "postgres://h1:5432,h2:5432/db",
        "postgres://[::1]:5432/db",
        # A file path may hold a ``:`` or an ``@`` anywhere.
        "sqlite::memory:",
        "sqlite:C:/data/x.db",
        "sqlite:relative.db",
        "sqlite:me@example.com.db",
        "sqlite:///C:/a@b/x.db",
        "sqlite:///data/a\uff1ab@c/x.db",
        "duckdb://[x].db",
        "duckdb://:memory:",
        "duckdb:///:memory:",
        "duckdb://C:/data/x.duckdb",
    ],
)
def test_a_url_without_a_password_is_unchanged(raw: str) -> None:
    assert redact_connection_string(raw) == raw


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("sqlite:\t//u:SECRET@h/x.db", "sqlite://u:***@h/x.db"),
        ("sqlite:/\n/u:SECRET@h/x.db", "sqlite://u:***@h/x.db"),
        ("ath\tena://u:SECRET@h", "athena://u:***@h"),
        (" \x00athena://u:SECRET@h", "athena://u:***@h"),
        ("postgres://u:SEC\r\nRET@h/db\n", "postgres://u:***@h/db"),
    ],
)
def test_characters_urlparse_drops_do_not_hide_a_password(
    raw: str, expected: str
) -> None:
    assert redact_connection_string(raw) == expected


@pytest.mark.parametrize(
    "endpoint",
    [
        "https%3A%2F%2Fuser%3ASECRET%40host",
        "https%3A%2F%2Fuser%3ASECRET%2540host",
        "https%253A%252F%252Fuser%253ASECRET%2540host",
        "user%3ASECRET%40host",
    ],
)
def test_a_url_with_credentials_in_a_query_value_is_masked(endpoint: str) -> None:
    raw = f"athena://us-east-1/C?endpoint_url={endpoint}&schema=s"
    assert (
        redact_connection_string(raw)
        == "athena://us-east-1/C?endpoint_url=***&schema=s"
    )


def test_a_value_encoded_a_few_times_is_kept() -> None:
    raw = "athena://us-east-1/C?schema=%252541"
    assert redact_connection_string(raw) == raw


@pytest.mark.parametrize("layers", [6, 10_000])
def test_a_value_encoded_too_many_times_is_masked(layers: int) -> None:
    """Decoding stops at a fixed number of passes, so the depth costs no time."""
    value = "%" + "25" * layers + "41"
    assert (
        redact_connection_string(f"athena://us-east-1/C?schema={value}")
        == "athena://us-east-1/C?schema=***"
    )


@pytest.mark.parametrize(
    ("raw", "logged"),
    [
        (
            "athena://AKIA:SECRET/def+gh@us-east-1/AwsDataCatalog",
            "athena://AKIA:***",
        ),
        ("athena://SECRET/def+gh@us-east-1/AwsDataCatalog", "athena://***"),
        # ``urlparse`` quotes the whole user info when it rejects this character.
        (
            "athena://AKIA:SECRET\u2100@us-east-1/AwsDataCatalog",
            "athena://***",
        ),
        ("postgres://u\uff1aSECRET@h/db", "postgres://***"),
        (
            "athena://us-east-1/C?endpoint_url=https%3A%2F%2Fuser%3ASECRET%40host",
            "athena://us-east-1/C?endpoint_url=***",
        ),
    ],
)
def test_a_rejected_url_does_not_leak_its_password(
    raw: str, logged: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.ERROR), pytest.raises(ValueError) as error:
        create_connector(raw)

    assert "SECRET" not in caplog.text
    assert "SECRET" not in str(error.value)
    assert f"connection string: {logged}\n" in caplog.text
