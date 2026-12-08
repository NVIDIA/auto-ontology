# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression test for credential redaction on the connector error path.

The unsupported-scheme ValueError is logged with its traceback, so the
exception must embed the redacted connection string — logger.exception
prints the traceback right below the (redacted) message, password included.
"""

from __future__ import annotations

import logging

import pytest

from auto_ontology.connectors.registry import create_connector


def test_an_unsupported_scheme_error_does_not_leak_the_password(
    caplog: pytest.LogCaptureFixture,
) -> None:
    pw = "s3c" + "r3t"
    raw = "nota" + "db://user:" + pw + "@db.example.com/mydb"
    with caplog.at_level(logging.ERROR, logger="auto_ontology.connectors.registry"):
        with pytest.raises(ValueError, match="Unsupported database type"):
            create_connector(raw)
    assert pw not in caplog.text
