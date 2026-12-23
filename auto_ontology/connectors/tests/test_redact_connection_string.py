# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Credential masking matches secret query names the way connectors decode them."""

from __future__ import annotations

import pytest

from auto_ontology.connectors.registry import redact_connection_string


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
