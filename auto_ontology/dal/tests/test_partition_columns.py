# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``catalog_table.partition_columns``: the column, its migration and its read.

None of this needs a database. The statements are compiled for PostgreSQL and
read as text, the store is replaced by a recorder, and the migration is run
through Alembic's offline mode, which renders the DDL instead of executing it.
"""

from __future__ import annotations

import importlib.util
import io
import pathlib
from typing import Any

import pytest

pytest.importorskip("sqlalchemy")

from sqlalchemy import ARRAY, Text  # noqa: E402
from sqlalchemy.dialects import postgresql  # noqa: E402

from auto_ontology.dal import datasources as d  # noqa: E402
from auto_ontology.dal import schema as s  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]
VERSIONS = ROOT / "alembic" / "versions"
REVISION = "16e650fb237e"


class _Store:
    """Records what the DAL asks of the store, and answers reads with *rows*."""

    def __init__(self, rows: list[dict[str, Any]] | None = None) -> None:
        self.rows = rows or []
        self.statements: list[Any] = []

    def query_write(self, statement: Any, parameters: Any = None) -> list[dict]:
        self.statements.append(statement)
        return []

    def query_read(self, statement: Any, parameters: Any = None) -> list[dict]:
        self.statements.append(statement)
        return self.rows


@pytest.fixture
def recorder(monkeypatch: pytest.MonkeyPatch) -> _Store:
    fake = _Store()
    monkeypatch.setattr(d, "store", lambda: fake)
    return fake


def _compiled(statement: Any) -> Any:
    return statement.compile(dialect=postgresql.dialect())


# ----------------------------------------------------------------------
# Schema
# ----------------------------------------------------------------------


def test_the_column_is_a_nullable_text_array_with_no_default() -> None:
    column = s.catalog_table.c.partition_columns

    assert isinstance(column.type, ARRAY)
    assert isinstance(column.type.item_type, Text)
    assert column.nullable is True
    # NULL has a meaning of its own ("not settled"), so no default may replace it.
    assert column.default is None
    assert column.server_default is None


# ----------------------------------------------------------------------
# Read
# ----------------------------------------------------------------------


def _row(table_id: str, partition_columns: Any, column_name: str = "order_id") -> dict:
    return {
        "id": table_id,
        "name": f"table_{table_id}",
        "description": None,
        "description_certified": False,
        "pk": None,
        "partition_columns": partition_columns,
        "database_name": "lake",
        "schema_name": "shop",
        "column_id": f"{table_id}.{column_name}",
        "column_name": column_name,
        "data_type": "text",
        "own_description": None,
        "own_certified": False,
        "owned_attribute": None,
        "multiple_references": False,
        "reviewed_owner": False,
        "referenced_attribute": None,
        "attribute_certified": False,
        "format": None,
        "sample_values": None,
        "is_nullable": None,
        "is_not_useful": False,
        "semantic_fk": None,
    }


def test_fetch_tables_by_ids_selects_and_returns_the_field(
    recorder: _Store,
) -> None:
    recorder.rows = [
        _row("a", None),
        _row("b", []),
        _row("c", ["order_day", "region"]),
        _row("c", ["order_day", "region"], column_name="order_day"),
    ]

    tables = {table["id"]: table for table in d.fetch_tables_by_ids(["a", "b", "c"])}

    selected = str(_compiled(recorder.statements[0]))
    assert "catalog_table.pk, catalog_table.partition_columns, " in selected
    # NULL and the empty list stay apart on the way out.
    assert tables["a"]["partition_columns"] is None
    assert tables["b"]["partition_columns"] == []
    assert tables["c"]["partition_columns"] == ["order_day", "region"]
    assert [column["name"] for column in tables["c"]["columns"]] == [
        "order_id",
        "order_day",
    ]


# ----------------------------------------------------------------------
# Migration
# ----------------------------------------------------------------------


def _revision_path() -> pathlib.Path:
    (path,) = VERSIONS.glob(f"{REVISION}_*.py")
    return path


def _revision_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "partition_revision", _revision_path()
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _offline_sql(direction: str) -> str:
    """The DDL the revision renders for PostgreSQL, without a connection."""
    migration = pytest.importorskip("alembic.migration")
    operations = pytest.importorskip("alembic.operations")

    buffer = io.StringIO()
    context = migration.MigrationContext.configure(
        dialect_name="postgresql", opts={"as_sql": True, "output_buffer": buffer}
    )
    with operations.Operations.context(context):
        getattr(_revision_module(), direction)()
    return " ".join(buffer.getvalue().split())


def test_upgrade_renders_one_nullable_array_column() -> None:
    assert _offline_sql("upgrade") == (
        "ALTER TABLE catalog_table ADD COLUMN partition_columns TEXT[];"
    )


def test_downgrade_renders_the_drop_of_that_column() -> None:
    assert _offline_sql("downgrade") == (
        "ALTER TABLE catalog_table DROP COLUMN partition_columns;"
    )


def test_the_migration_and_the_model_agree_on_the_type() -> None:
    model_type = s.catalog_table.c.partition_columns.type.compile(
        dialect=postgresql.dialect()
    )

    assert model_type == "TEXT[]"
    assert f"partition_columns {model_type}" in _offline_sql("upgrade")
