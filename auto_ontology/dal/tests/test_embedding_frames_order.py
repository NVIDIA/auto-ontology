# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The column read behind a table's embedded text has a fixed order.

A table's text lists its columns in the order they arrive. Unordered, two reads
of the same catalog can differ, and the diff would take that for a changed table
and re-embed it every run.
"""

from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy.dialects import postgresql

from auto_ontology.dal import datasources


class _Store:
    def __init__(self) -> None:
        self.statements: list[Any] = []

    def query_read(self, statement: Any) -> list:
        self.statements.append(statement)
        return []


def test_columns_are_read_in_ordinal_position_with_id_as_tiebreak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _Store()
    monkeypatch.setattr(datasources, "store", lambda: store)

    datasources.fetch_tables_and_columns_by_database("db")

    columns_sql = str(
        store.statements[0].compile(dialect=postgresql.dialect())
    ).replace("\n", " ")
    assert "ORDER BY catalog_column.ordinal_position, catalog_column.id" in columns_sql
