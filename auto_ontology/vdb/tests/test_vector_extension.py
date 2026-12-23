# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import Mock

import pytest
from sqlalchemy import text

from auto_ontology.vdb.postgres import _skip_installed_vector_extension


@pytest.mark.parametrize(
    ("statement", "installed", "checks_catalog", "expected"),
    [
        ("CREATE EXTENSION IF NOT EXISTS vector", True, True, "SELECT 1"),
        (
            "CREATE EXTENSION IF NOT EXISTS vector",
            False,
            True,
            "CREATE EXTENSION IF NOT EXISTS vector",
        ),
        ("CREATE EXTENSION IF NOT EXISTS pg_trgm", True, False, None),
    ],
)
def test_extension_ddl_only_runs_when_vector_is_missing(
    statement, installed, checks_catalog, expected
) -> None:
    """Keep fresh DB bootstrap but avoid extension DDL on provisioned DBs."""
    conn = Mock()
    conn.exec_driver_sql.return_value.scalar_one.return_value = installed
    clause = text(statement)
    result, _, _ = _skip_installed_vector_extension(conn, clause, [], {}, {})
    assert result.text == (expected or statement)
    assert conn.exec_driver_sql.called == checks_catalog
