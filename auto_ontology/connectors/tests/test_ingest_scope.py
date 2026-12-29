# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ingest-scope predicate and cancel checkpoints for probe dispatch.

A statement built from stored catalog rows must read nothing ingestion
would not: each schema-honouring connector answers
``relation_in_ingest_scope`` with the same normalisation its ingest path
applies, with no I/O. Connectors are built without ``__init__`` here —
the predicate must be a pure function of the scope state ingest set.
"""

from __future__ import annotations

import inspect
from typing import Any

import pytest

from auto_ontology.catalog.table_filter import TableFilter, compile_pattern
from auto_ontology.connectors.base import SQLDatabase, StatementCancelled
from auto_ontology.connectors.bigquery import BigQueryDatabase
from auto_ontology.connectors.databricks import DatabricksDatabase
from auto_ontology.connectors.fabric import FabricDatabase
from auto_ontology.connectors.mysql import MySQLDatabase
from auto_ontology.connectors.odbc import ODBCDatabase
from auto_ontology.connectors.postgres import PostgresDatabase
from auto_ontology.connectors.snowflake import SnowflakeDatabase
from auto_ontology.connectors.trino import TrinoDatabase


def _bare(cls: type, **attrs: Any) -> Any:
    connector = object.__new__(cls)
    connector.table_filter = None
    for name, value in attrs.items():
        setattr(connector, name, value)
    return connector


# ---------------------------------------------------------------------------
# Contract: schema-honouring probe connectors override the predicate, and
# cancel-check advertisers accept the kwarg.
# ---------------------------------------------------------------------------


def test_schema_honouring_probe_connectors_override_scope() -> None:
    for cls in (
        DatabricksDatabase,
        SnowflakeDatabase,
        TrinoDatabase,
        BigQueryDatabase,
        PostgresDatabase,
        FabricDatabase,
        ODBCDatabase,
        MySQLDatabase,
    ):
        assert cls.parameter_placeholder is not None, cls
        assert (
            cls.relation_in_ingest_scope is not SQLDatabase.relation_in_ingest_scope
        ), cls


def test_cancel_check_advertisers_accept_the_kwarg() -> None:
    for cls in (
        MySQLDatabase,
        PostgresDatabase,
        SnowflakeDatabase,
        TrinoDatabase,
        DatabricksDatabase,
        FabricDatabase,
        ODBCDatabase,
        BigQueryDatabase,
    ):
        assert cls.supports_cancel_check is True, cls
        assert "cancel_check" in inspect.signature(cls.execute).parameters, cls


def test_statement_cancelled_is_not_a_timeout() -> None:
    assert not issubclass(StatementCancelled, TimeoutError)


# ---------------------------------------------------------------------------
# Base: table filter only, same semantics as extract.
# ---------------------------------------------------------------------------


def test_base_scope_applies_table_filter() -> None:
    connector = _bare(MySQLDatabase, _database_name="any")
    assert connector.relation_in_ingest_scope("any", "orders")
    connector.table_filter = TableFilter(
        deny=compile_pattern("_stage$", field="Table denylist")
    )
    assert connector.relation_in_ingest_scope("any", "orders")
    assert not connector.relation_in_ingest_scope("any", "orders_stage")
    # Case-sensitive, like filter_frame.
    assert connector.relation_in_ingest_scope("any", "orders_STAGE")


# ---------------------------------------------------------------------------
# Per-connector schema matching, mirroring each ingest path.
# ---------------------------------------------------------------------------


def test_snowflake_scope_uppercases() -> None:
    connector = _bare(SnowflakeDatabase, _schema_filter={"SALES"})
    assert connector.relation_in_ingest_scope("SALES", "orders")
    assert connector.relation_in_ingest_scope("sales", "orders")
    assert not connector.relation_in_ingest_scope("HR", "salaries")
    assert not connector.relation_in_ingest_scope(None, "orders")


def test_trino_scope_matches_the_exact_server_predicate() -> None:
    # Ingest pushes table_schema IN ('Sales') to the server, which matches
    # exactly, so a stored "sales" row is one ingestion never selected.
    connector = _bare(TrinoDatabase, _schema_filter={"sales"}, _schema_names=["Sales"])
    assert connector.relation_in_ingest_scope("Sales", "orders")
    assert not connector.relation_in_ingest_scope("sales", "orders")
    assert not connector.relation_in_ingest_scope("hr", "salaries")


def test_databricks_scope_matches_the_ingest_path_taken() -> None:
    # One schema ingests through SHOW TABLES, which folds case, so the
    # reported spelling is in scope. Several schemas ingest through an
    # exact information_schema IN list, so a case variant is not.
    single = _bare(
        DatabricksDatabase, _schema_filter={"sales"}, _schema_names=["Sales"]
    )
    assert single.relation_in_ingest_scope("sales", "orders")
    assert single.relation_in_ingest_scope("Sales", "orders")
    assert not single.relation_in_ingest_scope("hr", "salaries")
    several = _bare(
        DatabricksDatabase,
        _schema_filter={"sales", "ops"},
        _schema_names=["Ops", "Sales"],
    )
    assert several.relation_in_ingest_scope("Sales", "orders")
    assert not several.relation_in_ingest_scope("sales", "orders")
    # The client filter is built from the unstripped entries, so an entry
    # with stray whitespace drops the rows the server predicate returned.
    padded = _bare(
        DatabricksDatabase,
        _schema_filter={" sales", "ops"},
        _schema_names=["ops", "sales"],
    )
    assert not padded.relation_in_ingest_scope("sales", "orders")
    assert padded.relation_in_ingest_scope("ops", "orders")


def test_postgres_scope_is_exact() -> None:
    connector = _bare(PostgresDatabase, _schemas=["public"])
    assert connector.relation_in_ingest_scope("public", "orders")
    # Quoted "Public" is a different schema; ingest matches exactly.
    assert not connector.relation_in_ingest_scope("Public", "orders")
    assert not connector.relation_in_ingest_scope("hr", "salaries")


def test_no_allowlist_means_every_schema() -> None:
    for cls, attrs in (
        (SnowflakeDatabase, {"_schema_filter": None}),
        (TrinoDatabase, {"_schema_filter": None}),
        (DatabricksDatabase, {"_schema_filter": None}),
        (PostgresDatabase, {"_schemas": None}),
        (FabricDatabase, {"_schema_allowlist": (), "_resolved_schemas": None}),
        (BigQueryDatabase, {"_scope": None}),
    ):
        connector = _bare(cls, **attrs)
        assert connector.relation_in_ingest_scope("anything", "orders"), cls


def test_fabric_scope_resolved_then_exact() -> None:
    resolved = _bare(
        FabricDatabase,
        _schema_allowlist=("SALES",),
        _resolved_schemas=frozenset({"Sales"}),
    )
    assert resolved.relation_in_ingest_scope("Sales", "orders")
    assert not resolved.relation_in_ingest_scope("sales", "orders")
    unresolved = _bare(
        FabricDatabase, _schema_allowlist=("Sales",), _resolved_schemas=None
    )
    assert unresolved.relation_in_ingest_scope("Sales", "orders")
    # No resolution I/O from the predicate: a case variant fails closed.
    assert not unresolved.relation_in_ingest_scope("sales", "orders")


def test_bigquery_scope_is_datasets() -> None:
    connector = _bare(BigQueryDatabase, _scope=[("proj", "sales"), ("other", "hr")])
    assert connector.relation_in_ingest_scope("sales", "orders")
    assert not connector.relation_in_ingest_scope("finance", "ledger")
    assert not connector.relation_in_ingest_scope(None, "orders")


def test_odbc_scope_casefolds_and_system_schemas_out() -> None:
    connector = _bare(ODBCDatabase, _schema_filter={"sales"}, _has_schemas=True)
    assert connector.relation_in_ingest_scope("Sales", "orders")
    assert not connector.relation_in_ingest_scope("hr", "salaries")
    no_schemas = _bare(
        ODBCDatabase,
        _schema_filter=None,
        _has_schemas=False,
        _catalog="selected",
        _catalog_case_sensitive=False,
    )
    assert no_schemas.relation_in_ingest_scope(None, "orders")
    assert no_schemas.relation_in_ingest_scope("selected", "orders")
    assert no_schemas.relation_in_ingest_scope("SELECTED", "orders")
    # The stand-in schema is the catalog name. Any other stored schema
    # would be dropped by qualify and probe the bound catalog instead.
    assert not no_schemas.relation_in_ingest_scope("other", "orders")
    case_sensitive = _bare(
        ODBCDatabase,
        _schema_filter=None,
        _has_schemas=False,
        _catalog="selected",
        _catalog_case_sensitive=True,
    )
    assert not case_sensitive.relation_in_ingest_scope("SELECTED", "orders")
    unbound = _bare(
        ODBCDatabase,
        _schema_filter=None,
        _has_schemas=False,
        _catalog="",
        _catalog_case_sensitive=False,
    )
    assert not unbound.relation_in_ingest_scope("other", "orders")
    # Schemas the driver will not write in statements are dropped by
    # qualify too, so the probe would read the default schema.
    unwritable = _bare(
        ODBCDatabase,
        _schema_filter=None,
        _has_schemas=True,
        _schema_in_names=False,
    )
    assert not unwritable.relation_in_ingest_scope("sales", "orders")


def test_odbc_standin_identity_must_be_known_before_probing() -> None:
    # A NULL-schema table is stored under the catalog name. Before the
    # table list loads, that shown schema cannot be told from a real
    # schema of the same name, and qualify would keep it, probing
    # catalog.table instead of the schemaless table ingestion read.
    fresh = _bare(
        ODBCDatabase,
        _schema_filter=None,
        _has_schemas=True,
        _schema_in_names=True,
        _catalog="Demo",
        _catalog_case_sensitive=False,
        _standin_tables=None,
    )
    assert not fresh.relation_in_ingest_scope("Demo", "Tax")
    assert not fresh.relation_in_ingest_scope("demo", "Tax")
    # A schema that does not name the catalog is unambiguous either way.
    assert fresh.relation_in_ingest_scope("sales", "Tax")
    # After listing, a stand-in is bound by its exact listed names and a
    # real same-name schema stays in scope.
    fresh._standin_tables = {("Demo", "Tax")}
    assert fresh.relation_in_ingest_scope("Demo", "Tax")
    assert fresh.relation_in_ingest_scope("Demo", "Other")
    # A case variant of the stand-in is not the listed identity: qualify
    # would keep the schema and read a like-named real schema instead.
    assert not fresh.relation_in_ingest_scope("demo", "Tax")
    assert not fresh.relation_in_ingest_scope("Demo", "tax")


def test_scope_still_applies_table_filter() -> None:
    connector = _bare(TrinoDatabase, _schema_filter={"sales"}, _schema_names=["sales"])
    connector.table_filter = TableFilter(
        deny=compile_pattern("^secret", field="Table denylist")
    )
    assert connector.relation_in_ingest_scope("sales", "orders")
    assert not connector.relation_in_ingest_scope("sales", "secret_orders")


def test_system_schemas_are_out_of_scope() -> None:
    """Ingestion never reads system schemas, allowlist or not."""
    assert not _bare(
        FabricDatabase, _schema_allowlist=(), _resolved_schemas=None
    ).relation_in_ingest_scope("sys", "tables")
    assert not _bare(DatabricksDatabase, _schema_filter=None).relation_in_ingest_scope(
        "information_schema", "tables"
    )
    assert not _bare(TrinoDatabase, _schema_filter=None).relation_in_ingest_scope(
        "information_schema", "tables"
    )
    assert not _bare(SnowflakeDatabase, _schema_filter=None).relation_in_ingest_scope(
        "INFORMATION_SCHEMA", "TABLES"
    )
    assert not _bare(PostgresDatabase, _schemas=None).relation_in_ingest_scope(
        "pg_catalog", "pg_class"
    )


def test_bound_database_connectors_scope_to_their_database() -> None:
    from auto_ontology.connectors.sqlite import SQLiteDatabase

    mysql = _bare(MySQLDatabase, _database_name="beaver")
    assert mysql.relation_in_ingest_scope("beaver", "orders")
    assert mysql.relation_in_ingest_scope(None, "orders")
    assert not mysql.relation_in_ingest_scope("other_db", "orders")
    sqlite = _bare(SQLiteDatabase)
    assert sqlite.relation_in_ingest_scope("main", "orders")
    assert not sqlite.relation_in_ingest_scope("attached", "orders")


def test_duckdb_information_schema_out_of_scope() -> None:
    from auto_ontology.connectors.duckdb import DuckDBDatabase

    connector = _bare(DuckDBDatabase)
    assert connector.relation_in_ingest_scope("main", "orders")
    assert not connector.relation_in_ingest_scope("information_schema", "tables")


def test_empty_schema_is_out_of_scope() -> None:
    """Ingest always stores a real schema; a bare name would resolve
    through the default search path (pg_catalog first on Postgres)."""
    for cls, attrs in (
        (PostgresDatabase, {"_schemas": None}),
        (DatabricksDatabase, {"_schema_filter": None}),
        (TrinoDatabase, {"_schema_filter": None}),
        (SnowflakeDatabase, {"_schema_filter": None}),
        (FabricDatabase, {"_schema_allowlist": (), "_resolved_schemas": None}),
        (BigQueryDatabase, {"_scope": None}),
    ):
        connector = _bare(cls, **attrs)
        assert not connector.relation_in_ingest_scope("", "pg_settings"), cls
        assert not connector.relation_in_ingest_scope(None, "orders"), cls


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
