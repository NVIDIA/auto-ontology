# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from urllib.parse import quote

import pandas as pd
import pytest
from pytest import MonkeyPatch

from auto_ontology.catalog.constants import TableTypes
from auto_ontology.catalog.extract import data_for_populate_tabular

from auto_ontology.connectors.connection_string_factory import build_connection_string
from auto_ontology.connectors.databricks import (
    AUTH_SSO_FEDERATION,
    AUTH_STORED_TOKEN,
    _MISSING_HINT_COLUMNS,
    DatabricksDatabase,
    _described_partitions,
    _DescribeLayoutError,
    _indexed_partitions,
    _parse_connection_string,
)

from auto_ontology.connectors.registry import create_connector
from auto_ontology.connectors.tests import (
    databricks_describe_results as describe_results,
)
from databricks.sql.exc import ServerOperationError


def _connection_string(token: str = "secret") -> str:
    return (
        f"databricks://token:{quote(token, safe='')}@example.databricks.com/main"
        "?http_path=%2Fsql%2F1.0%2Fwarehouses%2Fwarehouse-id"
    )


def test_parse_connection_string() -> None:
    kwargs, catalog, auth_mode = _parse_connection_string(
        _connection_string("secret/with@chars")
    )

    assert kwargs == {
        "server_hostname": "example.databricks.com",
        "http_path": "/sql/1.0/warehouses/warehouse-id",
        "access_token": "secret/with@chars",
        "catalog": "main",
        "enable_telemetry": False,
    }
    assert catalog == "main"
    assert auth_mode == AUTH_STORED_TOKEN


def test_build_connection_string() -> None:
    connection_string = build_connection_string(
        {
            "type": "databricks",
            "host": "https://example.databricks.com",
            "http_path": "/sql/1.0/warehouses/warehouse-id",
            "password": "token/with@reserved",
            "database": "main",
            "schemas": ["analytics"],
        }
    )

    assert connection_string == (
        "databricks://token:token%2Fwith%40reserved@example.databricks.com/main"
        "?http_path=%2Fsql%2F1.0%2Fwarehouses%2Fwarehouse-id"
    )


def test_schema_selection_filters_introspection() -> None:
    database = DatabricksDatabase(_connection_string(), schemas=["analytics"])
    tables = pd.DataFrame(
        {
            "table_schema": ["default", "Analytics", "analytics"],
            "table_name": ["customers", "orders", "line_items"],
        }
    )

    filtered = database._filter_by_schema(tables)

    assert filtered["table_name"].tolist() == ["orders", "line_items"]


def test_registry_creates_databricks_connector_with_schema_selection() -> None:
    database = create_connector(_connection_string(), schemas=["analytics"])

    assert isinstance(database, DatabricksDatabase)
    assert database._schema_filter == {"analytics"}


def test_execute_returns_dataframe_and_closes_connection(
    monkeypatch: MonkeyPatch,
) -> None:
    class Cursor:
        description = [("VALUE",)]
        executed: tuple[str, list[int] | None] | None = None

        def __enter__(self) -> "Cursor":
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def execute(self, statement: str, parameters: list[int] | None = None) -> None:
            self.executed = (statement, parameters)

        def fetchall(self) -> list[tuple[int]]:
            return [(1,)]

    class Connection:
        closed = False
        cursor_instance = Cursor()

        def cursor(self) -> Cursor:
            return self.cursor_instance

        def close(self) -> None:
            self.closed = True

    connection = Connection()
    monkeypatch.setattr(
        "auto_ontology.connectors.databricks.sql.connect",
        lambda **_kwargs: connection,
    )
    database = DatabricksDatabase(_connection_string())

    result = database.execute("SELECT ?", [1])

    assert result.to_dict(orient="records") == [{"value": 1}]
    assert connection.cursor_instance.executed == ("SELECT ?", [1])
    assert connection.closed


def _live_connection() -> dict[str, Any]:
    # Credentials in .env are for the app; opt in explicitly so pytest does not
    # hit a live workspace whenever those vars happen to be set.
    if os.environ.get("AUTO_ONTOLOGY_LIVE_DATABRICKS") != "1":
        pytest.skip(
            "Set AUTO_ONTOLOGY_LIVE_DATABRICKS=1 to run the live Databricks test"
        )

    environment_fields = {
        "host": "DATABRICKS_SERVER_HOSTNAME",
        "http_path": "DATABRICKS_HTTP_PATH",
        "password": "DATABRICKS_TOKEN",
        "database": "DATABRICKS_CATALOG",
    }
    missing = [
        environment_name
        for environment_name in environment_fields.values()
        if not os.environ.get(environment_name)
    ]
    if missing:
        pytest.skip(
            "Live Databricks credentials are not configured: " + ", ".join(missing)
        )

    connection: dict[str, Any] = {
        "type": "databricks",
        **{
            field: os.environ[environment_name]
            for field, environment_name in environment_fields.items()
        },
    }
    schema = os.environ.get("DATABRICKS_SCHEMA")
    if schema:
        connection["schemas"] = [schema]
    return connection


def test_live_databricks_connector_end_to_end() -> None:
    connection = _live_connection()
    connection_string = build_connection_string(connection)
    database = DatabricksDatabase(
        connection_string,
        schemas=connection.get("schemas"),
    )

    try:
        database.ping()
        assert database.execute("SELECT 1 AS value").iloc[0]["value"] == 1
        ids = database.execute(
            "SELECT CAST(9007199254740993 AS BIGINT) AS id "
            "UNION ALL SELECT CAST(NULL AS BIGINT) AS id"
        )["id"].tolist()
        assert 9007199254740993 in ids and None in ids
        assert isinstance(database.get_schemas(), list)

        metadata_frames = [
            database.get_tables(),
            database.get_columns(),
            database.get_views(),
            database.get_pks(),
            database.get_fks(),
            database.get_queries(),
        ]
        assert all(isinstance(frame, pd.DataFrame) for frame in metadata_frames)
    finally:
        database.close()


def test_parse_connection_string_marks_sso_federation() -> None:
    _kwargs, _catalog, auth_mode = _parse_connection_string(
        _connection_string() + "&auth=sso"
    )

    assert auth_mode == AUTH_SSO_FEDERATION


def test_build_connection_string_flags_exchanged_token() -> None:
    """An exchanged token is marked so the connector can log which one it used."""
    federated = build_connection_string(
        {
            "type": "databricks",
            "host": "example.databricks.com",
            "http_path": "/sql/1.0/warehouses/w",
            "password": "stored-pat",
            "database": "main",
            "access_token_override": "exchanged",
        }
    )
    stored = build_connection_string(
        {
            "type": "databricks",
            "host": "example.databricks.com",
            "http_path": "/sql/1.0/warehouses/w",
            "password": "stored-pat",
            "database": "main",
        }
    )

    assert federated.endswith("&auth=sso")
    assert "auth=sso" not in stored
    assert _parse_connection_string(federated)[2] == AUTH_SSO_FEDERATION
    assert _parse_connection_string(stored)[2] == AUTH_STORED_TOKEN


def test_auth_mode_property_reports_credential() -> None:
    assert DatabricksDatabase(_connection_string()).auth_mode == AUTH_STORED_TOKEN
    assert (
        DatabricksDatabase(_connection_string() + "&auth=sso").auth_mode
        == AUTH_SSO_FEDERATION
    )


def test_schema_condition_uses_equals_for_one_schema_and_in_for_many() -> None:
    """One schema is the common case and gets the simplest, most prunable form."""
    one = DatabricksDatabase(_connection_string(), schemas=["nbu_dmt_explorer"])
    assert one._schema_condition() == "table_schema = 'nbu_dmt_explorer'"

    many = DatabricksDatabase(_connection_string(), schemas=["b_two", "a_one"])
    assert many._schema_condition() == "table_schema IN ('a_one', 'b_two')"


def test_schema_condition_drops_information_schema_exclusion_when_filtered() -> None:
    """An allowlist can never name information_schema, so excluding it too is dead
    weight — and a second predicate only gives the planner more to reason about."""
    filtered = DatabricksDatabase(_connection_string(), schemas=["nbu_dmt_explorer"])
    assert "information_schema" not in filtered._schema_condition()

    # Catalog-wide scans still exclude Databricks' own metadata schema.
    assert (
        DatabricksDatabase(_connection_string())._schema_condition()
        == "table_schema != 'information_schema'"
    )


def test_schema_match_never_wraps_the_column_in_a_function() -> None:
    """lower() would make the comparison non-sargable and defeat metadata pruning."""
    for schemas in (["nbu_dmt_explorer"], ["b_two", "a_one"], None):
        db = DatabricksDatabase(_connection_string(), schemas=schemas)
        assert "lower(" not in db._schema_condition()
        assert "lower(" not in db._schema_predicate()


def test_schema_predicate_is_and_prefixed_for_constraint_queries() -> None:
    """get_pks/get_fks already have a WHERE, so the match arrives as an AND clause."""
    db = DatabricksDatabase(_connection_string(), schemas=["nbu_dmt_explorer"])
    assert db._schema_predicate("keys.table_schema") == (
        "AND keys.table_schema = 'nbu_dmt_explorer'"
    )
    assert DatabricksDatabase(_connection_string())._schema_predicate() == ""


def test_schema_condition_escapes_quotes() -> None:
    db = DatabricksDatabase(_connection_string(), schemas=["a'b"])
    assert db._schema_condition() == "table_schema = 'a''b'"


def test_single_schema_lists_tables_with_show_tables() -> None:
    """SHOW TABLES is scoped to one schema; information_schema spans the catalog.

    SHOW TABLES lists views alongside tables and carries no type column, so a
    second SHOW VIEWS supplies the names to classify — otherwise a view would be
    ingested as a base table.
    """
    db = DatabricksDatabase(_connection_string(), schemas=["nbu_dmt_explorer"])
    issued: list[str] = []

    def fake_execute(sql_text: str, *args: Any, **kwargs: Any) -> pd.DataFrame:
        normalised = " ".join(sql_text.split())
        issued.append(normalised)
        if normalised.startswith("SHOW VIEWS"):
            return pd.DataFrame(
                {
                    "namespace": ["nbu_dmt_explorer"],
                    "viewname": ["customers"],
                    "istemporary": [False],
                }
            )
        return pd.DataFrame(
            {
                "database": ["nbu_dmt_explorer", "nbu_dmt_explorer"],
                "tablename": ["orders", "customers"],
                "istemporary": [False, False],
            }
        )

    @contextmanager
    def fake_connect(*_args: Any, **_kwargs: Any) -> Any:
        yield object()

    def fake_run(_conn: Any, sql_text: str, *args: Any, **kwargs: Any) -> pd.DataFrame:
        issued.append(" ".join(sql_text.split()))
        return pd.DataFrame({"col_name": ["id"], "data_type": ["bigint"]})

    db.execute = fake_execute  # type: ignore[method-assign]
    db._connect = fake_connect  # type: ignore[method-assign]
    db._run = fake_run  # type: ignore[method-assign]
    tables = db.get_tables()

    # get_tables() describes as well as lists: a relation it cannot describe has to
    # be withheld from the frame it is about to hand back.
    assert issued == [
        "SHOW TABLES IN `main`.`nbu_dmt_explorer`",
        "SHOW VIEWS IN `main`.`nbu_dmt_explorer`",
        "DESCRIBE TABLE EXTENDED `main`.`nbu_dmt_explorer`.`orders`",
        "DESCRIBE TABLE EXTENDED `main`.`nbu_dmt_explorer`.`customers`",
    ]
    assert not any("information_schema" in q for q in issued)
    assert list(tables["table_name"]) == ["orders", "customers"]
    assert list(tables["table_schema"]) == ["nbu_dmt_explorer"] * 2
    # `customers` is in the SHOW VIEWS result, so only `orders` is a base table.
    assert list(tables["table_type"]) == [TableTypes.BASE_TABLE, TableTypes.VIEW]


def test_single_schema_describes_each_table_on_one_connection() -> None:
    """All statements share ONE connection: opening one costs ~0.9s and can stall for
    minutes, so a connect per table would dominate the run."""
    db = DatabricksDatabase(_connection_string(), schemas=["nbu_dmt_explorer"])
    issued: list[str] = []
    connects = 0

    @contextmanager
    def fake_connect(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal connects
        connects += 1
        yield object()

    def fake_run(_conn: Any, sql_text: str, *args: Any, **kwargs: Any) -> pd.DataFrame:
        issued.append(" ".join(sql_text.split()))
        if sql_text.startswith("SHOW TABLES"):
            return pd.DataFrame(
                {"database": ["nbu_dmt_explorer"], "tablename": ["orders"]}
            )
        return pd.DataFrame(
            {
                "col_name": ["order_id", "placed_at", "", "# Partition Information"],
                "data_type": ["bigint", "timestamp", "", ""],
                "comment": ["the order id", None, "", ""],
            }
        )

    db._connect = fake_connect  # type: ignore[method-assign]
    db._run = fake_run  # type: ignore[method-assign]
    columns = db.get_columns()

    assert connects == 1
    assert issued[0].startswith("SHOW TABLES IN")
    assert issued[1] == "DESCRIBE TABLE EXTENDED `main`.`nbu_dmt_explorer`.`orders`"
    assert not any("information_schema" in q for q in issued)

    # Trailing metadata sections are not columns.
    assert list(columns["column_name"]) == ["order_id", "placed_at"]
    assert list(columns["ordinal_position"]) == [1, 2]
    # DESCRIBE carries the type, which SHOW COLUMNS omits entirely.
    assert list(columns["data_type"]) == ["bigint", "timestamp"]
    # ...and the comment, which normalize_columns types as the description.
    assert list(columns["description"])[0] == "the order id"
    # Nullability is reported by neither, so it is left for normalize_columns to fill.
    assert "is_nullable" not in columns.columns


def test_multiple_schemas_still_use_information_schema() -> None:
    """SHOW is per-schema, so more than one falls back to the catalog-wide query."""
    db = DatabricksDatabase(_connection_string(), schemas=["a_one", "b_two"])
    issued: list[str] = []

    def fake_execute(sql_text: str, *args: Any, **kwargs: Any) -> pd.DataFrame:
        issued.append(" ".join(sql_text.split()))
        return pd.DataFrame(columns=["table_schema", "table_name"])

    db.execute = fake_execute  # type: ignore[method-assign]
    db.get_tables()
    db.get_columns()

    assert all("information_schema" in q for q in issued)
    assert all("ORDER BY" in q for q in issued)
    assert not any("LIMIT" in q for q in issued)


def test_show_columns_skips_a_table_it_cannot_read() -> None:
    """A dropped table or a missing grant must not abandon the rest of the schema.

    The skipped table has to leave the tables frame too. Reporting it as a table
    with no columns is precisely what the extraction coverage gate rejects, and it
    rejects the entire ingest — so a narrower skip that only removed the columns
    would take the readable tables down with it.
    """
    from databricks.sql.exc import Error as DatabricksError

    db = DatabricksDatabase(_connection_string(), schemas=["s"])

    @contextmanager
    def fake_connect(*_args: Any, **_kwargs: Any) -> Any:
        yield object()

    def fake_run(_conn: Any, sql_text: str, *args: Any, **kwargs: Any) -> pd.DataFrame:
        if sql_text.startswith("SHOW TABLES"):
            return pd.DataFrame({"database": ["s", "s"], "tablename": ["ok", "denied"]})
        if "`denied`" in sql_text:
            raise DatabricksError("permission denied")
        return pd.DataFrame({"col_name": ["id"], "data_type": ["bigint"]})

    db._connect = fake_connect  # type: ignore[method-assign]
    db._run = fake_run  # type: ignore[method-assign]
    db.execute = lambda sql_text, *a, **k: fake_run(None, sql_text)  # type: ignore[method-assign]

    tables = db.get_tables()
    columns = db.get_columns()

    assert list(columns["table_name"]) == ["ok"]
    assert list(tables["table_name"]) == ["ok"]


def test_described_columns_use_the_schema_name_the_warehouse_reports() -> None:
    """Unity Catalog folds identifiers, so the allowlist spelling cannot be trusted.

    A connection configured for ``Sales`` gets ``sales`` back from SHOW TABLES.
    Labelling columns with the configured spelling leaves a tables frame and a
    columns frame that share no (schema, table) key, which reads to the coverage
    gate as every table having failed to describe.
    """
    db = DatabricksDatabase(_connection_string(), schemas=["Sales"])

    @contextmanager
    def fake_connect(*_args: Any, **_kwargs: Any) -> Any:
        yield object()

    def fake_run(_conn: Any, sql_text: str, *args: Any, **kwargs: Any) -> pd.DataFrame:
        if sql_text.startswith("SHOW TABLES"):
            return pd.DataFrame({"database": ["sales"], "tablename": ["orders"]})
        if sql_text.startswith("SHOW VIEWS"):
            return pd.DataFrame(columns=["namespace", "viewname"])
        return pd.DataFrame({"col_name": ["id"], "data_type": ["bigint"]})

    db._connect = fake_connect  # type: ignore[method-assign]
    db._run = fake_run  # type: ignore[method-assign]
    db.execute = lambda sql_text, *a, **k: fake_run(None, sql_text)  # type: ignore[method-assign]

    tables = db.get_tables()
    columns = db.get_columns()

    assert set(zip(tables["table_schema"], tables["table_name"])) == {
        ("sales", "orders")
    }
    assert set(zip(columns["table_schema"], columns["table_name"])) == {
        ("sales", "orders")
    }


def test_schema_scope_permission_denial_aborts_after_first_table() -> None:
    """A USE CATALOG/SCHEMA denial applies to every table and must fail fast."""
    from databricks.sql.exc import Error as DatabricksError

    db = DatabricksDatabase(_connection_string(), schemas=["s"])
    issued: list[str] = []

    @contextmanager
    def fake_connect(*_args: Any, **_kwargs: Any) -> Any:
        yield object()

    def fake_run(_conn: Any, sql_text: str, *args: Any, **kwargs: Any) -> pd.DataFrame:
        issued.append(" ".join(sql_text.split()))
        if sql_text.startswith("SHOW TABLES"):
            return pd.DataFrame(
                {"database": ["s", "s"], "tablename": ["first", "second"]}
            )
        raise DatabricksError(
            "PERMISSION_DENIED: User does not have USE CATALOG on Catalog 'main'."
        )

    db._connect = fake_connect  # type: ignore[method-assign]
    db._run = fake_run  # type: ignore[method-assign]

    with pytest.raises(DatabricksError, match="USE CATALOG"):
        db.get_columns()

    assert issued == [
        "SHOW TABLES IN `main`.`s`",
        "DESCRIBE TABLE EXTENDED `main`.`s`.`first`",
    ]


def _describe_rows(constraints: list[tuple[str, str]]) -> pd.DataFrame:
    """DESCRIBE TABLE EXTENDED output: columns, then metadata sections."""
    rows = [
        ("order_id", "bigint", "the order id"),
        ("customer_id", "bigint", None),
        ("", "", ""),
        ("# Detailed Table Information", "", ""),
        ("Catalog", "main", ""),
    ]
    if constraints:
        rows.append(("# Constraints", "", ""))
        rows.extend((name, definition, "") for name, definition in constraints)
    return pd.DataFrame(rows, columns=["col_name", "data_type", "comment"])


def _describing_db(constraints: list[tuple[str, str]]) -> tuple[Any, list[str]]:
    db = DatabricksDatabase(_connection_string(), schemas=["s"])
    issued: list[str] = []

    @contextmanager
    def fake_connect(*_args: Any, **_kwargs: Any) -> Any:
        yield object()

    def fake_run(_conn: Any, sql_text: str, *args: Any, **kwargs: Any) -> pd.DataFrame:
        issued.append(" ".join(sql_text.split()))
        if sql_text.startswith("SHOW TABLES"):
            return pd.DataFrame({"database": ["s"], "tablename": ["orders"]})
        return _describe_rows(constraints)

    db._connect = fake_connect  # type: ignore[method-assign]
    db._run = fake_run  # type: ignore[method-assign]
    return db, issued


def test_primary_key_is_read_from_the_describe_constraints_section() -> None:
    """Replaces the information_schema join that was the slowest statement left."""
    db, issued = _describing_db([("pk_orders", "PRIMARY KEY (`order_id`)")])

    pks = db.get_pks()

    assert not any("information_schema" in q for q in issued)
    assert pks.to_dict("records") == [
        {
            "table_schema": "s",
            "table_name": "orders",
            "column_name": "order_id",
            "ordinal_position": 1,
        }
    ]


def test_foreign_key_is_read_from_the_describe_constraints_section() -> None:
    db, _issued = _describing_db(
        [
            (
                "fk_customer",
                "FOREIGN KEY (`customer_id`) REFERENCES `main`.`s`.`customers` (`id`)",
            )
        ]
    )

    fks = db.get_fks()

    assert fks.to_dict("records") == [
        {
            "table_schema": "s",
            "table_name": "orders",
            "column_name": "customer_id",
            "referenced_schema": "s",
            "referenced_table": "customers",
            "referenced_column": "id",
            "constraint_name": "fk_customer",
        }
    ]


def test_composite_keys_pair_columns_positionally() -> None:
    db, _issued = _describing_db(
        [
            ("pk_x", "PRIMARY KEY (`a`, `b`)"),
            ("fk_y", "FOREIGN KEY (`a`, `b`) REFERENCES `c`.`s`.`t` (`x`, `y`)"),
        ]
    )

    assert list(db.get_pks()["ordinal_position"]) == [1, 2]
    fks = db.get_fks()
    assert list(fks["column_name"]) == ["a", "b"]
    assert list(fks["referenced_column"]) == ["x", "y"]


def test_a_table_without_constraints_yields_empty_key_frames() -> None:
    """Unity Catalog constraints are informational and often simply absent."""
    db, _issued = _describing_db([])

    assert db.get_pks().empty
    assert db.get_fks().empty
    # The contract's columns still exist so downstream normalization is unaffected.
    assert list(db.get_pks().columns) == DatabricksDatabase._PK_FIELDS


def test_describe_pass_runs_once_for_columns_pks_and_fks() -> None:
    """The extract operator asks for all three separately; describing every table
    three times would triple the cost."""
    db, issued = _describing_db([("pk_orders", "PRIMARY KEY (`order_id`)")])

    db.get_columns()
    db.get_pks()
    db.get_fks()

    # One SHOW TABLES + one DESCRIBE, not three of each.
    assert issued == [
        "SHOW TABLES IN `main`.`s`",
        "DESCRIBE TABLE EXTENDED `main`.`s`.`orders`",
    ]


def test_get_tables_resets_the_describe_cache() -> None:
    """Each ingest starts with get_tables, so that is where staleness is cleared."""
    db, _issued = _describing_db([])
    db.get_columns()
    assert db._describe_cache is not None

    db._single_schema = lambda: None  # type: ignore[method-assign]
    db.execute = lambda *a, **k: pd.DataFrame(  # type: ignore[method-assign]
        columns=["table_schema", "table_name"]
    )
    db.get_tables()

    assert db._describe_cache is None


def test_get_queries_returns_empty_without_querying() -> None:
    """system.query.history is a whole-workspace scan and only enriches ingestion."""
    db = DatabricksDatabase(_connection_string(), schemas=["s"])

    def fail(*_args: Any, **_kwargs: Any) -> pd.DataFrame:
        raise AssertionError("get_queries must not run a statement")

    db.execute = fail  # type: ignore[method-assign]

    assert db.get_queries().empty
    assert list(db.get_queries().columns) == ["end_time", "query_text"]


def test_single_schema_lists_views_with_show_views() -> None:
    """information_schema.views is a catalog-wide read; SHOW VIEWS is scoped."""
    db = DatabricksDatabase(_connection_string(), schemas=["nbu_dmt_explorer"])
    issued: list[str] = []

    def fake_execute(sql_text: str, *args: Any, **kwargs: Any) -> pd.DataFrame:
        issued.append(" ".join(sql_text.split()))
        return pd.DataFrame(
            {
                "namespace": ["nbu_dmt_explorer"],
                "viewname": ["v_orders"],
                "istemporary": [False],
            }
        )

    db.execute = fake_execute  # type: ignore[method-assign]
    views = db.get_views()

    assert issued == ["SHOW VIEWS IN `main`.`nbu_dmt_explorer`"]
    assert not any("information_schema" in q for q in issued)
    assert list(views["table_name"]) == ["v_orders"]
    assert list(views["table_schema"]) == ["nbu_dmt_explorer"]
    # SHOW VIEWS reports no definition; nothing consumes it today.
    assert views["view_definition"].isna().all()


def test_multiple_schemas_still_read_views_from_information_schema() -> None:
    db = DatabricksDatabase(_connection_string(), schemas=["a_one", "b_two"])
    issued: list[str] = []

    def fake_execute(sql_text: str, *args: Any, **kwargs: Any) -> pd.DataFrame:
        issued.append(" ".join(sql_text.split()))
        return pd.DataFrame(columns=["table_schema", "table_name", "view_definition"])

    db.execute = fake_execute  # type: ignore[method-assign]
    db.get_views()

    assert "information_schema.views" in issued[0]


def test_reuse_connection_opens_once_for_every_statement(
    monkeypatch: MonkeyPatch,
) -> None:
    """Connecting is the slowest and least reliable step, so a run pays for it once."""
    opened = []

    class FakeConnection:
        def __init__(self) -> None:
            self.closed = False

        def cursor(self) -> Any:
            raise AssertionError("not exercised here")

        def close(self) -> None:
            self.closed = True

    def fake_connect(**_kwargs: Any) -> FakeConnection:
        connection = FakeConnection()
        opened.append(connection)
        return connection

    monkeypatch.setattr("auto_ontology.connectors.databricks.sql.connect", fake_connect)
    db = DatabricksDatabase(_connection_string())

    with db.reuse_connection():
        with db._connect() as first:
            pass
        with db._connect() as second:
            pass
        assert first is second
        assert not first.closed  # statements must not close the shared connection

    assert len(opened) == 1
    assert opened[0].closed  # ...and the block closes it on exit


def test_a_discarded_shared_session_is_reopened_mid_batch(
    monkeypatch: MonkeyPatch,
) -> None:
    """Ingestion holds one session for the whole scan, so it can be retired under it.

    Without this the first table to meet a dropped session fails the entire
    ingest run, even though reconnecting costs one connect.
    """
    opened: list[Any] = []
    executed: list[str] = []

    class FakeCursor:
        def __init__(self, connection: "FakeConnection") -> None:
            self._connection = connection
            self.description = [("n",)]

        def __enter__(self) -> "FakeCursor":
            return self

        def __exit__(self, *_exc: Any) -> None:
            return None

        def execute(self, sql_text: str, _parameters: Any = None) -> None:
            executed.append(sql_text)
            if self._connection is opened[0]:
                raise RuntimeError("Invalid SessionHandle: 5f0c9e2a")

        def fetchall(self) -> list[tuple[int, ...]]:
            return [(1,)]

    class FakeConnection:
        def __init__(self) -> None:
            self.closed = False

        def cursor(self) -> FakeCursor:
            return FakeCursor(self)

        def close(self) -> None:
            self.closed = True

    def fake_connect(**_kwargs: Any) -> FakeConnection:
        connection = FakeConnection()
        opened.append(connection)
        return connection

    monkeypatch.setattr("auto_ontology.connectors.databricks.sql.connect", fake_connect)
    db = DatabricksDatabase(_connection_string())

    with db.reuse_connection():
        frame = db.execute("SELECT 1")
        assert frame.to_dict("records") == [{"n": 1}]
        assert len(opened) == 2, "the dead session should have been reopened"
        assert opened[0].closed, "the dead session should be closed"
        # Later statements in the batch have to reach the replacement.
        assert db.execute("SELECT 2").to_dict("records") == [{"n": 1}]
        assert len(opened) == 2, "one reopen, not one per statement"

    assert executed == ["SELECT 1", "SELECT 1", "SELECT 2"]
    assert opened[1].closed, "the block must close the replacement it now holds"


def test_a_rejected_statement_is_not_retried_on_the_shared_session(
    monkeypatch: MonkeyPatch,
) -> None:
    """A SQL error is the warehouse answering, so reopening would change nothing."""
    executed: list[str] = []

    class FakeCursor:
        description = None

        def __enter__(self) -> "FakeCursor":
            return self

        def __exit__(self, *_exc: Any) -> None:
            return None

        def execute(self, sql_text: str, _parameters: Any = None) -> None:
            executed.append(sql_text)
            raise RuntimeError("TABLE_OR_VIEW_NOT_FOUND: nope")

    class FakeConnection:
        def cursor(self) -> FakeCursor:
            return FakeCursor()

        def close(self) -> None:
            return None

    monkeypatch.setattr(
        "auto_ontology.connectors.databricks.sql.connect",
        lambda **_kwargs: FakeConnection(),
    )
    db = DatabricksDatabase(_connection_string())

    with db.reuse_connection():
        with pytest.raises(RuntimeError, match="TABLE_OR_VIEW_NOT_FOUND"):
            db.execute("SELECT * FROM nope")

    assert len(executed) == 1, "a SQL error must surface, not trigger a reconnect"


def test_reuse_connection_nests_without_reopening(monkeypatch: MonkeyPatch) -> None:
    opened = []

    class FakeConnection:
        def close(self) -> None:
            return None

    monkeypatch.setattr(
        "auto_ontology.connectors.databricks.sql.connect",
        lambda **_kwargs: opened.append(FakeConnection()) or opened[-1],
    )
    db = DatabricksDatabase(_connection_string())

    with db.reuse_connection():
        with db.reuse_connection():
            pass
        # The inner block must not have closed the outer block's connection.
        with db._connect() as connection:
            assert connection is opened[0]

    assert len(opened) == 1


def test_a_statement_timeout_still_gets_its_own_session(
    monkeypatch: MonkeyPatch,
) -> None:
    """The cap is fixed per session, so a capped statement cannot share the pool."""
    kwargs_seen: list[dict[str, Any]] = []

    class FakeConnection:
        def close(self) -> None:
            return None

    def fake_connect(**kwargs: Any) -> FakeConnection:
        kwargs_seen.append(kwargs)
        return FakeConnection()

    monkeypatch.setattr("auto_ontology.connectors.databricks.sql.connect", fake_connect)
    db = DatabricksDatabase(_connection_string())

    with db.reuse_connection():
        with db._connect(timeout_s=30):
            pass

    # One for the shared connection, one dedicated to the capped statement.
    assert len(kwargs_seen) == 2
    assert kwargs_seen[1]["session_configuration"] == {"statement_timeout": 30}


def test_a_subsecond_statement_timeout_does_not_disable_the_cap(
    monkeypatch: MonkeyPatch,
) -> None:
    kwargs_seen: list[dict[str, Any]] = []

    class FakeConnection:
        def close(self) -> None:
            return None

    monkeypatch.setattr(
        "auto_ontology.connectors.databricks.sql.connect",
        lambda **kwargs: kwargs_seen.append(kwargs) or FakeConnection(),
    )

    with DatabricksDatabase(_connection_string())._connect(timeout_s=0.4):
        pass

    assert kwargs_seen[0]["session_configuration"] == {"statement_timeout": 1}


def test_qualify_prepends_the_bound_catalog() -> None:
    # Unity Catalog is three-level and ``database_name`` is the catalog here,
    # so the two-level base default would drop it.
    database = DatabricksDatabase(_connection_string())
    assert database.qualify("analytics", "events") == "`main`.`analytics`.`events`"


def test_qualify_rejects_a_missing_schema() -> None:
    # `main`.`e` would be read as schema.table, not catalog.table.
    with pytest.raises(ValueError, match="requires a schema"):
        DatabricksDatabase(_connection_string()).qualify(None, "e")


# ----------------------------------------------------------------------
# Partition columns, read during catalog extraction
# ----------------------------------------------------------------------

_TABLE_DETAILS = [
    ("Catalog", "main"),
    ("Database", "shop"),
    ("Table", "orders"),
    ("Type", "MANAGED"),
    ("Provider", "delta"),
]


def _extended(
    columns: list[str],
    *,
    partitions: list[str] | None = None,
    details: list[tuple[str, Any]] | None = None,
    after: list[tuple[str, Any, Any]] | None = None,
) -> pd.DataFrame:
    """``DESCRIBE TABLE EXTENDED`` output: columns, partitions, table details."""
    rows: list[tuple[Any, Any, Any]] = [(name, "string", None) for name in columns]
    if partitions is not None:
        rows.append(("# Partition Information", "", ""))
        rows.append(("# col_name", "data_type", "comment"))
        rows.extend((name, "string", None) for name in partitions)
    rows.append(("", "", ""))
    rows.append(("# Detailed Table Information", "", ""))
    rows.extend(
        (name, value, "")
        for name, value in (_TABLE_DETAILS if details is None else details)
    )
    rows.extend(after or [])
    return pd.DataFrame(rows, columns=["col_name", "data_type", "comment"])


def _extended_view(columns: list[str], text: Any) -> pd.DataFrame:
    return _extended(
        columns,
        details=[
            ("Catalog", "main"),
            ("Database", "shop"),
            ("Type", "VIEW"),
            ("View Text", text),
        ],
    )


def test_partition_section_is_read_from_a_describe_result() -> None:
    described = _extended(
        ["order_id", "amount", "order_day", "region"],
        partitions=["order_day", "region"],
    )

    assert _described_partitions(described) == ["order_day", "region"]


def test_a_table_without_a_partition_section_is_not_partitioned() -> None:
    assert _described_partitions(_extended(["order_id", "amount"])) == []


def test_partition_columns_take_the_spelling_of_the_column_rows() -> None:
    described = _extended(["order_id", "Order_Day"], partitions=["ORDER_DAY"])

    assert _described_partitions(described) == ["Order_Day"]


def test_spaces_at_either_end_of_a_column_name_are_kept() -> None:
    """Delta column mapping allows them; the catalog keeps the name as given."""
    described = _extended(["order_id", " order day "], partitions=[" order day "])

    assert _described_partitions(described) == [" order day "]


def test_constraints_after_the_details_do_not_disturb_the_reading() -> None:
    described = _extended(
        ["order_id", "order_day"],
        partitions=["order_day"],
        after=[
            ("# Constraints", "", ""),
            ("pk_orders", "PRIMARY KEY (`order_id`)", ""),
        ],
    )

    assert _described_partitions(described) == ["order_day"]


def test_a_view_is_left_unsettled() -> None:
    """What a view passes through of its table's partitions is not read here."""
    described = _extended_view(
        ["order_id", "order_day"], "SELECT order_id, order_day FROM main.shop.orders"
    )

    assert _described_partitions(described) is None


def _rows(rows: list[tuple[Any, Any, Any]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["col_name", "data_type", "comment"])


def test_the_whole_layout_of_a_partitioned_table_is_read() -> None:
    """Every row the statement returns for a partitioned Delta table, in order."""
    described = _rows(
        [
            ("order_id", "bigint", "the order id"),
            ("amount", "decimal(18,2)", None),
            ("order_day", "date", None),
            ("region", "string", None),
            ("# Partition Information", "", ""),
            ("# col_name", "data_type", "comment"),
            ("order_day", "date", None),
            ("region", "string", None),
            ("", "", ""),
            ("# Detailed Table Information", "", ""),
            ("Catalog", "main", ""),
            ("Database", "shop", ""),
            ("Table", "orders", ""),
            ("Created Time", "Mon Jan 05 10:00:00 UTC 2026", ""),
            ("Last Access", "UNKNOWN", ""),
            ("Created By", "Spark 4.0.0", ""),
            ("Type", "EXTERNAL", ""),
            ("Location", "s3://bucket/shop/orders", ""),
            ("Provider", "delta", ""),
            ("Owner", "owners", ""),
            (
                "Table Properties",
                "[delta.minReaderVersion=1,delta.minWriterVersion=2]",
                "",
            ),
        ]
    )

    assert _described_partitions(described) == ["order_day", "region"]


def test_the_whole_layout_of_a_view_is_read() -> None:
    """Every row the statement returns for a view, in order: no partition section."""
    described = _rows(
        [
            ("order_id", "bigint", None),
            ("order_day", "date", None),
            ("", "", ""),
            ("# Detailed Table Information", "", ""),
            ("Catalog", "main", ""),
            ("Database", "shop", ""),
            ("Table", "orders_view", ""),
            ("Owner", "owners", ""),
            ("Created Time", "Mon Jan 05 10:00:00 UTC 2026", ""),
            ("Last Access", "UNKNOWN", ""),
            ("Created By", "Spark 4.0.0", ""),
            ("Type", "VIEW", ""),
            ("View Text", "SELECT order_id, order_day FROM main.shop.orders", ""),
            ("View Schema Mode", "COMPENSATION", ""),
            ("View Catalog and Namespace", "main.shop", ""),
            ("SQL Path", "SYSTEM.BUILTIN, main.shop", ""),
            ("View Query Output Columns", "[`order_id`, `order_day`]", ""),
        ]
    )

    assert _described_partitions(described) is None


def _without(details: list[tuple[str, Any]], name: str) -> list[tuple[str, Any]]:
    return [row for row in details if row[0] != name]


_UNEXPECTED_LAYOUTS: dict[str, pd.DataFrame] = {
    "no rows": pd.DataFrame(columns=["col_name", "data_type", "comment"]),
    "no col_name": pd.DataFrame({"name": ["order_id"], "data_type": ["bigint"]}),
    "no data_type": pd.DataFrame({"col_name": ["order_id"]}),
    "no column rows": _extended([]),
    "columns that differ only by case": _extended(["Code", "CODE"]),
    "no detailed information": pd.DataFrame(
        {"col_name": ["order_id"], "data_type": ["bigint"], "comment": [None]}
    ),
    "no Type row": _extended(["order_id"], details=_without(_TABLE_DETAILS, "Type")),
    "two Type rows": _extended(
        ["order_id"], details=[*_TABLE_DETAILS, ("Type", "EXTERNAL")]
    ),
    "an empty Type": _extended(
        ["order_id"], details=[*_without(_TABLE_DETAILS, "Type"), ("Type", None)]
    ),
    "another relation type": _extended(
        ["order_id"],
        details=[*_without(_TABLE_DETAILS, "Type"), ("Type", "MATERIALIZED_VIEW")],
    ),
    "no Provider row": _extended(
        ["order_id"], details=_without(_TABLE_DETAILS, "Provider")
    ),
    "another table format": _extended(
        ["order_id"],
        details=[*_without(_TABLE_DETAILS, "Provider"), ("Provider", "parquet")],
    ),
    # Where a warehouse puts it for a table with liquid clustering.
    "clustering information": _rows(
        [
            ("order_id", "bigint", None),
            ("order_day", "string", None),
            ("# Clustering Information", "", ""),
            ("# col_name", "data_type", "comment"),
            ("order_day", "string", None),
            ("", "", ""),
            ("# Detailed Table Information", "", ""),
            *[(name, value, "") for name, value in _TABLE_DETAILS],
        ]
    ),
    "another partition layout": _rows(
        [
            ("order_id", "bigint", None),
            ("order_day", "date", None),
            ("", "", ""),
            ("# Partitioning", "", ""),
            ("Part 0", "order_day", ""),
            ("", "", ""),
            ("# Detailed Table Information", "", ""),
            *[(name, value, "") for name, value in _TABLE_DETAILS],
        ]
    ),
    "a partition heading with trailing text": _rows(
        [
            ("order_id", "bigint", None),
            ("order_day", "date", None),
            ("# Partition Information (2)", "", ""),
            ("# col_name", "data_type", "comment"),
            ("order_day", "date", None),
            ("", "", ""),
            ("# Detailed Table Information", "", ""),
            *[(name, value, "") for name, value in _TABLE_DETAILS],
        ]
    ),
    "an unknown section before the details": _rows(
        [
            ("order_id", "bigint", None),
            ("order_day", "date", None),
            ("# Bucketing Information", "", ""),
            ("Num Buckets", "8", ""),
            ("", "", ""),
            ("# Detailed Table Information", "", ""),
            *[(name, value, "") for name, value in _TABLE_DETAILS],
        ]
    ),
    "a partition section after the details": _extended(
        ["order_id", "order_day"],
        after=[
            ("# Partition Information", "", ""),
            ("# col_name", "data_type", "comment"),
            ("order_day", "date", None),
        ],
    ),
    "a '# col_name' row outside the partition section": _rows(
        [
            ("order_id", "bigint", None),
            ("order_day", "date", None),
            ("# col_name", "data_type", "comment"),
            ("order_day", "date", None),
            ("", "", ""),
            ("# Detailed Table Information", "", ""),
            *[(name, value, "") for name, value in _TABLE_DETAILS],
        ]
    ),
    "a '# col_name' row two rows after the partition heading": _rows(
        [
            ("order_id", "bigint", None),
            ("order_day", "date", None),
            ("# Partition Information", "", ""),
            ("", "", ""),
            ("# col_name", "data_type", "comment"),
            ("order_day", "date", None),
            ("", "", ""),
            ("# Detailed Table Information", "", ""),
            *[(name, value, "") for name, value in _TABLE_DETAILS],
        ]
    ),
    # Without the sub-heading the first partition row would be taken for it,
    # and the relation read as partitioned by ``region`` alone.
    "two partition rows without the sub-heading": _rows(
        [
            ("order_id", "bigint", None),
            ("order_day", "date", None),
            ("region", "string", None),
            ("# Partition Information", "", ""),
            ("order_day", "date", None),
            ("region", "string", None),
            ("", "", ""),
            ("# Detailed Table Information", "", ""),
            *[(name, value, "") for name, value in _TABLE_DETAILS],
        ]
    ),
    "a partition section with no rows": _extended(["order_id"], partitions=[]),
    "a partition column that is not a column": _extended(
        ["order_id"], partitions=["order_day"]
    ),
    "a partition column listed twice": _extended(
        ["order_id", "order_day"], partitions=["order_day", "ORDER_DAY"]
    ),
    "a partition section without its sub-heading": pd.DataFrame(
        [
            ("order_id", "bigint", None),
            ("order_day", "string", None),
            ("# Partition Information", "", ""),
            ("order_day", "string", None),
            ("", "", ""),
            ("# Detailed Table Information", "", ""),
            *[(name, value, "") for name, value in _TABLE_DETAILS],
        ],
        columns=["col_name", "data_type", "comment"],
    ),
    "two partition sections": pd.DataFrame(
        [
            ("order_id", "bigint", None),
            ("order_day", "string", None),
            ("# Partition Information", "", ""),
            ("# col_name", "data_type", "comment"),
            ("order_day", "string", None),
            ("# Partition Information", "", ""),
            ("# col_name", "data_type", "comment"),
            ("order_id", "bigint", None),
            ("# Detailed Table Information", "", ""),
            *[(name, value, "") for name, value in _TABLE_DETAILS],
        ],
        columns=["col_name", "data_type", "comment"],
    ),
    "a view with a partition section": _extended(
        ["order_id", "order_day"],
        partitions=["order_day"],
        details=[("Type", "VIEW"), ("View Text", "SELECT 1")],
    ),
}


@pytest.mark.parametrize(
    "described", list(_UNEXPECTED_LAYOUTS.values()), ids=list(_UNEXPECTED_LAYOUTS)
)
def test_an_unexpected_describe_layout_is_refused(described: pd.DataFrame) -> None:
    with pytest.raises(_DescribeLayoutError):
        _described_partitions(described)


def test_an_unknown_heading_is_named_in_the_refusal() -> None:
    with pytest.raises(
        _DescribeLayoutError, match="'# Partitioning' is not interpreted"
    ):
        _described_partitions(_UNEXPECTED_LAYOUTS["another partition layout"])


@pytest.mark.parametrize(
    "after",
    [
        [("# Delta Statistics Columns", "", ""), ("Column Names", "order_id", "")],
        [("# Storage Information", "", ""), ("Compressed", "No", "")],
        [
            ("# Another Section", "", ""),
            ("# col_name", "data_type", "comment"),
            ("order_id", "bigint", None),
        ],
    ],
    ids=["statistics columns", "storage information", "a section with columns"],
)
def test_sections_after_the_details_are_not_read(
    after: list[tuple[str, str, Any]],
) -> None:
    """The partition section stands before the details; what follows is not read."""
    described = _extended(
        ["order_id", "order_day"], partitions=["order_day"], after=after
    )

    assert _described_partitions(described) == ["order_day"]


def test_a_partition_section_after_the_details_is_named_in_the_refusal() -> None:
    with pytest.raises(
        _DescribeLayoutError, match="a partition section after the table details"
    ):
        _described_partitions(
            _UNEXPECTED_LAYOUTS["a partition section after the details"]
        )


def test_a_whole_result_for_a_partitioned_table() -> None:
    """A whole result laid out as a Unity Catalog warehouse returns it."""
    described = describe_results.frame(describe_results.PARTITIONED_TABLE_ROWS)

    assert _described_partitions(described) == ["order_date"]


def test_a_whole_result_for_an_unpartitioned_table() -> None:
    described = describe_results.frame(describe_results.UNPARTITIONED_TABLE_ROWS)

    assert _described_partitions(described) == []


def test_the_sub_heading_must_follow_the_partition_heading_directly() -> None:
    with pytest.raises(
        _DescribeLayoutError, match="'# col_name' row outside the partition section"
    ):
        _described_partitions(
            _UNEXPECTED_LAYOUTS[
                "a '# col_name' row two rows after the partition heading"
            ]
        )


def test_the_partition_sub_heading_is_required() -> None:
    with pytest.raises(_DescribeLayoutError, match="no '# col_name' sub-heading"):
        _described_partitions(
            _UNEXPECTED_LAYOUTS["two partition rows without the sub-heading"]
        )


def test_a_row_after_a_blank_inside_the_partition_section_is_refused() -> None:
    """``day``, a blank, ``region``: a layout not understood, not a one-column spec."""
    described = _rows(
        [
            ("order_id", "bigint", None),
            ("day", "date", None),
            ("region", "string", None),
            ("# Partition Information", "", ""),
            ("# col_name", "data_type", "comment"),
            ("day", "date", None),
            ("", "", ""),
            ("region", "string", None),
            ("", "", ""),
            ("# Detailed Table Information", "", ""),
            ("Type", "MANAGED", ""),
            ("Provider", "delta", ""),
        ]
    )

    with pytest.raises(_DescribeLayoutError, match="after a blank row"):
        _described_partitions(described)


def test_blank_rows_alone_may_close_the_partition_section() -> None:
    described = _rows(
        [
            ("order_id", "bigint", None),
            ("day", "date", None),
            ("# Partition Information", "", ""),
            ("# col_name", "data_type", "comment"),
            ("day", "date", None),
            ("", "", ""),
            ("", "", ""),
            ("# Detailed Table Information", "", ""),
            ("Type", "MANAGED", ""),
            ("Provider", "delta", ""),
        ]
    )

    assert _described_partitions(described) == ["day"]


#: A ``day`` column, a blank, then a partition row with no heading over it.
_UNHEADED_PARTITION_ROW = _rows(
    [
        ("day", "date", None),
        ("", "", ""),
        ("Partition Columns", "[day]", ""),
        ("", "", ""),
        ("# Detailed Table Information", "", ""),
        *[(name, value, "") for name, value in _TABLE_DETAILS],
    ]
)


def test_a_row_outside_any_section_before_the_details_is_refused() -> None:
    """Read as unpartitioned, it could replace a stored ``["day"]`` with ``[]``."""
    with pytest.raises(
        _DescribeLayoutError,
        match="'Partition Columns' after the column rows belongs to no section",
    ):
        _described_partitions(_UNHEADED_PARTITION_ROW)


def test_blank_rows_alone_may_stand_before_the_details() -> None:
    described = _rows(
        [
            ("order_id", "bigint", None),
            ("", "", ""),
            ("", "", ""),
            ("# Detailed Table Information", "", ""),
            *[(name, value, "") for name, value in _TABLE_DETAILS],
        ]
    )

    assert _described_partitions(described) == []


def test_a_row_outside_any_section_leaves_the_table_without_a_row() -> None:
    """No row for the table, so the store keeps what it holds for it."""
    db, _issued = _describing_schema(
        {
            "events": _UNHEADED_PARTITION_ROW,
            "orders": _extended(["order_id", "order_day"], partitions=["order_day"]),
            "customers": _extended(["customer_id"]),
        }
    )

    columns = db.get_columns()
    partitions = db.get_partition_columns()

    assert "day" in set(columns[columns["table_name"] == "events"]["column_name"])
    assert partitions is not None
    assert partitions.to_dict("records") == [
        {
            "table_schema": "shop",
            "table_name": "orders",
            "partition_columns": ["order_day"],
        },
        {"table_schema": "shop", "table_name": "customers", "partition_columns": []},
    ]


def _describing_schema(
    described: dict[str, pd.DataFrame],
) -> tuple[DatabricksDatabase, list[str]]:
    """One schema, ``shop``, whose relations DESCRIBE as *described*."""
    db = DatabricksDatabase(_connection_string(), schemas=["shop"])
    issued: list[str] = []

    @contextmanager
    def fake_connect(*_args: Any, **_kwargs: Any) -> Any:
        yield object()

    def fake_run(_conn: Any, sql_text: str, *args: Any, **kwargs: Any) -> pd.DataFrame:
        issued.append(" ".join(sql_text.split()))
        if sql_text.startswith("SHOW TABLES"):
            return pd.DataFrame(
                {"database": ["shop"] * len(described), "tablename": list(described)}
            )
        return described[sql_text.rsplit(".", 1)[-1].strip("`")]

    db._connect = fake_connect  # type: ignore[method-assign]
    db._run = fake_run  # type: ignore[method-assign]
    return db, issued


def test_one_schema_takes_partitions_from_the_describe_it_already_runs() -> None:
    db, issued = _describing_schema(
        {
            "orders": _extended(["order_id", "order_day"], partitions=["order_day"]),
            "customers": _extended(["customer_id"]),
            "orders_view": _extended_view(["order_id"], "SELECT order_id FROM o"),
            "clustered": _UNEXPECTED_LAYOUTS["clustering information"],
        }
    )
    db.get_columns()
    statements = list(issued)

    partitions = db.get_partition_columns()

    assert issued == statements  # no statement of its own
    assert partitions is not None
    assert partitions.to_dict("records") == [
        {
            "table_schema": "shop",
            "table_name": "orders",
            "partition_columns": ["order_day"],
        },
        {"table_schema": "shop", "table_name": "customers", "partition_columns": []},
    ]
    # The view and the result not understood have no row, so nothing is claimed.
    assert "orders_view" not in set(partitions["table_name"])
    assert "clustered" not in set(partitions["table_name"])


def test_a_partition_column_keeps_the_name_the_columns_carry() -> None:
    db, _issued = _describing_schema(
        {"orders": _extended(["order_id", " order day "], partitions=[" order day "])}
    )

    columns = db.get_columns()
    partitions = db.get_partition_columns()

    assert partitions is not None
    assert partitions["partition_columns"].tolist() == [[" order day "]]
    assert " order day " in set(columns["column_name"])


def test_a_describe_not_understood_is_named_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    db, _issued = _describing_schema(
        {"clustered": _UNEXPECTED_LAYOUTS["clustering information"]}
    )

    with caplog.at_level(logging.INFO, logger="auto_ontology.connectors.databricks"):
        db.get_columns()
        db.get_partition_columns()

    lines = [
        r.getMessage() for r in caplog.records if "partition columns" in r.getMessage()
    ]
    assert lines == [
        "databricks: partition columns of shop.clustered not recorded: "
        "the heading '# Clustering Information' is not interpreted"
    ]


def test_one_schema_reads_the_partitions_of_whole_results() -> None:
    """The whole results, through the DESCRIBE pass ingestion runs."""
    partitioned = describe_results.frame(describe_results.PARTITIONED_TABLE_ROWS)
    db, issued = _describing_schema(
        {
            "orders": partitioned,
            "customers": describe_results.frame(
                describe_results.UNPARTITIONED_TABLE_ROWS
            ),
        }
    )

    columns = db.get_columns()
    statements = list(issued)
    partitions = db.get_partition_columns()

    assert issued == statements
    orders = columns[columns["table_name"] == "orders"]
    first_heading = partitioned["col_name"].tolist().index("# Partition Information")
    assert len(orders) == first_heading
    assert partitions is not None
    assert partitions.to_dict("records") == [
        {
            "table_schema": "shop",
            "table_name": "orders",
            "partition_columns": ["order_date"],
        },
        {"table_schema": "shop", "table_name": "customers", "partition_columns": []},
    ]


def _catalog_wide(
    rows: list[tuple[Any, ...]],
    kinds: dict[tuple[str, str], tuple[str, Any]] | None = None,
) -> tuple[DatabricksDatabase, list[str]]:
    """Several schemas; *kinds* gives ``table_type`` and ``data_source_format``
    of a relation in ``information_schema.tables``, a managed Delta table if
    not named."""
    db = DatabricksDatabase(_connection_string(), schemas=["shop", "sales"])
    issued: list[str] = []
    relations = list(dict.fromkeys((row[0], row[1]) for row in rows))
    kinds = kinds or {}

    def fake_execute(sql_text: str, *args: Any, **kwargs: Any) -> pd.DataFrame:
        issued.append(" ".join(sql_text.split()))
        if "information_schema.columns" in sql_text:
            return pd.DataFrame(
                rows,
                columns=[
                    "table_schema",
                    "table_name",
                    "column_name",
                    "data_type",
                    "is_nullable",
                    "ordinal_position",
                    "partition_index",
                ],
            )
        return pd.DataFrame(
            [
                (
                    schema,
                    table,
                    "TABLE",
                    *kinds.get((schema, table), ("MANAGED", "DELTA")),
                )
                for schema, table in relations
            ],
            columns=[
                "table_schema",
                "table_name",
                "table_type",
                "source_type",
                "data_source_format",
            ],
        )

    db.execute = fake_execute  # type: ignore[method-assign]
    return db, issued


def test_several_schemas_take_partitions_from_the_column_query() -> None:
    """``partition_index`` gives the order, not the column's place in the table."""
    db, issued = _catalog_wide(
        [
            ("shop", "orders", "order_id", "bigint", False, 1, None),
            ("shop", "orders", "region", "string", True, 2, 1),
            ("shop", "orders", "order_day", "date", True, 3, 0),
            ("sales", "customers", "customer_id", "bigint", False, 1, None),
        ]
    )

    tables = db.get_tables()
    columns = db.get_columns()
    partitions = db.get_partition_columns()

    listing, query = issued
    assert "data_source_format" in listing
    assert {"source_type", "data_source_format"}.isdisjoint(tables.columns)
    assert "partition_index" in query
    assert "partition_index" not in columns.columns
    assert list(columns["column_name"]) == [
        "order_id",
        "region",
        "order_day",
        "customer_id",
    ]
    assert partitions is not None
    assert partitions.to_dict("records") == [
        {
            "table_schema": "shop",
            "table_name": "orders",
            "partition_columns": ["order_day", "region"],
        },
        {"table_schema": "sales", "table_name": "customers", "partition_columns": []},
    ]
    assert len(issued) == 2  # nothing asked for the partitions alone


def _details(relation_type: str, provider: str | None) -> list[tuple[str, Any]]:
    details = [("Catalog", "main"), ("Database", "shop"), ("Type", relation_type)]
    return details + ([("Provider", provider)] if provider is not None else [])


def test_both_paths_settle_only_managed_or_external_delta_tables() -> None:
    """A table of another format or kind is left unsettled on either path."""
    kinds: dict[str, tuple[str, str | None]] = {
        "orders": ("MANAGED", "delta"),
        "customers": ("EXTERNAL", "DELTA"),
        "lake": ("MANAGED", "iceberg"),
        "files": ("EXTERNAL", "parquet"),
        "federated": ("FOREIGN", "MYSQL_FORMAT"),
        "unknown": ("MANAGED", None),
    }
    one_schema, _issued = _describing_schema(
        {
            name: _extended(
                ["id", "day"],
                partitions=["day"] if name == "orders" else None,
                details=_details(relation_type, provider),
            )
            for name, (relation_type, provider) in kinds.items()
        }
    )
    one_schema.get_columns()
    catalog_wide, _issued = _catalog_wide(
        [
            row
            for name in kinds
            for row in (
                ("shop", name, "id", "bigint", False, 1, None),
                ("shop", name, "day", "date", True, 2, 0 if name == "orders" else None),
            )
        ],
        {("shop", name): kind for name, kind in kinds.items()},
    )
    catalog_wide.get_tables()
    catalog_wide.get_columns()

    for db in (one_schema, catalog_wide):
        partitions = db.get_partition_columns()
        assert partitions is not None
        assert partitions.to_dict("records") == [
            {
                "table_schema": "shop",
                "table_name": "orders",
                "partition_columns": ["day"],
            },
            {
                "table_schema": "shop",
                "table_name": "customers",
                "partition_columns": [],
            },
        ]


#: Failures of the query that adds a hint column. The plain query runs after
#: any of them: the first two say the column is missing, the others do not.
_HINT_QUERY_FAILURES = {
    "missing, current": "[UNRESOLVED_COLUMN.WITH_SUGGESTION] A column, variable, "
    "or function parameter with name `{column}` cannot be resolved. Did you mean "
    "one of the following? [`table_name`, `column_name`]. SQLSTATE: 42703",
    "missing, older": "cannot resolve '{column}' given input columns: "
    "[table_schema, table_name, column_name]",
    "a denial": "[INSUFFICIENT_PERMISSIONS] User does not have SELECT on "
    "Column '{column}'.",
    "unforeseen wording": "[INTERNAL_ERROR] The column {column} is not available "
    "on this endpoint.",
}


def _refusing(
    db: DatabricksDatabase, issued: list[str], refused: str, message: str
) -> None:
    """Make *db* raise *message* for every statement naming *refused*.

    The plain query's answer then lacks *refused*, and ``source_type`` with
    ``data_source_format``, which the listing selects together.
    """
    answer = db.execute
    dropped = [refused, "source_type"] if refused == "data_source_format" else [refused]

    def refusing(sql_text: str, *args: Any, **kwargs: Any) -> pd.DataFrame:
        if refused in sql_text:
            issued.append(" ".join(sql_text.split()))
            raise ServerOperationError(message)
        frame = answer(sql_text, *args, **kwargs)
        return frame.drop(columns=dropped, errors="ignore")

    db.execute = refusing  # type: ignore[method-assign]


#: The failures of :data:`_HINT_QUERY_FAILURES` that say the column is missing.
_MISSING_COLUMN_FAILURES = {"missing, current", "missing, older"}


@pytest.fixture(autouse=True)
def _no_remembered_hint_columns() -> Iterator[None]:
    """Each test starts with no catalog known to lack a hint column."""
    _MISSING_HINT_COLUMNS.clear()
    yield
    _MISSING_HINT_COLUMNS.clear()


def _hint_log_levels(caplog: pytest.LogCaptureFixture, column: str) -> set[str]:
    return {r.levelname for r in caplog.records if column in r.getMessage()}


@pytest.mark.parametrize(
    "kind", list(_HINT_QUERY_FAILURES), ids=list(_HINT_QUERY_FAILURES)
)
def test_any_failure_of_the_listing_with_formats_falls_back_to_the_plain_listing(
    kind: str, caplog: pytest.LogCaptureFixture
) -> None:
    """The catalog-wide path then settles no relation, so nothing is replaced.

    A missing column, which a Hive metastore catalog gives on every read, is
    logged at INFO; any other failure as a warning.
    """
    message = _HINT_QUERY_FAILURES[kind]
    db, issued = _catalog_wide([("shop", "orders", "order_day", "date", True, 1, 0)])
    _refusing(
        db, issued, "data_source_format", message.format(column="data_source_format")
    )

    with caplog.at_level(logging.INFO, logger="auto_ontology.connectors.databricks"):
        tables = db.get_tables()
    db.get_columns()
    partitions = db.get_partition_columns()

    assert list(tables["table_name"]) == ["orders"]
    assert "data_source_format" in issued[0]
    assert "data_source_format" not in issued[1]
    assert partitions is not None and partitions.empty
    expected = "INFO" if kind in _MISSING_COLUMN_FAILURES else "WARNING"
    assert _hint_log_levels(caplog, "data_source_format") == {expected}


def test_a_failure_of_the_plain_listing_too_fails_the_listing() -> None:
    db = DatabricksDatabase(_connection_string(), schemas=["shop", "sales"])
    issued: list[str] = []

    def failing(sql_text: str, *args: Any, **kwargs: Any) -> pd.DataFrame:
        issued.append(" ".join(sql_text.split()))
        raise ServerOperationError(f"[INSUFFICIENT_PERMISSIONS] call {len(issued)}")

    db.execute = failing  # type: ignore[method-assign]

    with pytest.raises(ServerOperationError, match="call 2"):
        db.get_tables()

    assert len(issued) == 2
    assert "data_source_format" in issued[0]
    assert "data_source_format" not in issued[1]


@pytest.mark.parametrize(
    "kind", list(_HINT_QUERY_FAILURES), ids=list(_HINT_QUERY_FAILURES)
)
def test_any_failure_of_the_column_query_with_partition_index_falls_back(
    kind: str, caplog: pytest.LogCaptureFixture
) -> None:
    message = _HINT_QUERY_FAILURES[kind]
    db, issued = _catalog_wide([("shop", "orders", "order_day", "date", True, 1, 0)])
    _refusing(db, issued, "partition_index", message.format(column="partition_index"))

    with caplog.at_level(logging.INFO, logger="auto_ontology.connectors.databricks"):
        columns = db.get_columns()

    assert len(issued) == 2
    assert "partition_index" in issued[0]
    assert "partition_index" not in issued[1]
    assert list(columns["column_name"]) == ["order_day"]
    assert "partition_index" not in columns.columns
    assert db.get_partition_columns() is None
    expected = "INFO" if kind in _MISSING_COLUMN_FAILURES else "WARNING"
    assert _hint_log_levels(caplog, "partition_index") == {expected}


@pytest.mark.parametrize("column", ["data_source_format", "partition_index"])
@pytest.mark.parametrize(
    "kind", sorted(_MISSING_COLUMN_FAILURES), ids=sorted(_MISSING_COLUMN_FAILURES)
)
def test_a_catalog_found_to_lack_a_hint_column_gets_the_plain_query_from_then_on(
    column: str, kind: str
) -> None:
    """Remembered past the connector: the scheduler builds a new one each pass."""
    message = _HINT_QUERY_FAILURES[kind].format(column=column)
    rows = [("shop", "orders", "order_day", "date", True, 1, 0)]
    first, issued = _catalog_wide(rows)
    _refusing(first, issued, column, message)
    first.get_tables()
    first.get_columns()
    assert sum(column in statement for statement in issued) == 1

    second, second_issued = _catalog_wide(rows)
    _refusing(second, second_issued, column, message)
    issued.clear()
    for db, statements in ((first, issued), (second, second_issued)):
        tables = db.get_tables()
        columns = db.get_columns()

        assert not any(column in statement for statement in statements)
        assert len(statements) == 2
        assert list(tables["table_name"]) == ["orders"]
        assert list(columns["column_name"]) == ["order_day"]


def test_a_failure_that_is_not_a_missing_column_is_tried_again() -> None:
    """A denial or a transient error may pass, so the next read asks again."""
    rows = [("shop", "orders", "order_day", "date", True, 1, 0)]
    message = _HINT_QUERY_FAILURES["a denial"]
    for _read in range(2):
        db, issued = _catalog_wide(rows)
        _refusing(
            db, issued, "partition_index", message.format(column="partition_index")
        )
        db.get_columns()
        assert "partition_index" in issued[0]
        assert "partition_index" not in issued[1]


def test_a_missing_column_is_remembered_per_catalog() -> None:
    rows = [("shop", "orders", "order_day", "date", True, 1, 0)]
    db, issued = _catalog_wide(rows)
    _refusing(
        db,
        issued,
        "partition_index",
        _HINT_QUERY_FAILURES["missing, current"].format(column="partition_index"),
    )
    db.get_columns()

    other = DatabricksDatabase(
        _connection_string().replace("/main?", "/other?"), schemas=["shop", "sales"]
    )
    other_issued: list[str] = []
    other.execute = _catalog_wide(rows)[0].execute  # type: ignore[method-assign]
    answer = other.execute

    def recording(sql_text: str, *args: Any, **kwargs: Any) -> pd.DataFrame:
        other_issued.append(" ".join(sql_text.split()))
        return answer(sql_text, *args, **kwargs)

    other.execute = recording  # type: ignore[method-assign]
    other.get_columns()

    assert "partition_index" in other_issued[0]
    assert other.get_partition_columns() is not None


def test_a_failure_of_the_plain_column_query_too_fails_the_column_read() -> None:
    db = DatabricksDatabase(_connection_string(), schemas=["shop", "sales"])
    issued: list[str] = []

    def failing(sql_text: str, *args: Any, **kwargs: Any) -> pd.DataFrame:
        issued.append(" ".join(sql_text.split()))
        raise ServerOperationError(f"[INSUFFICIENT_PERMISSIONS] call {len(issued)}")

    db.execute = failing  # type: ignore[method-assign]

    with pytest.raises(ServerOperationError, match="call 2"):
        db.get_columns()

    assert len(issued) == 2
    assert "partition_index" in issued[0]
    assert "partition_index" not in issued[1]


def test_an_ingest_where_both_hint_queries_are_denied_still_succeeds() -> None:
    """The extraction the catalog write consumes, end to end on the connector."""
    db, issued = _catalog_wide(
        [
            ("shop", "orders", "order_id", "bigint", False, 1, None),
            ("shop", "orders", "order_day", "date", True, 2, 0),
        ]
    )
    _refusing(db, issued, "data_source_format", "[INSUFFICIENT_PERMISSIONS] denied")
    _refusing(db, issued, "partition_index", "[INSUFFICIENT_PERMISSIONS] denied")

    data = data_for_populate_tabular(db)

    assert list(data["tables"]["table_name"]) == ["orders"]
    assert list(data["columns"]["column_name"]) == ["order_id", "order_day"]
    assert "partitions" not in data


def test_partitions_are_not_reported_before_the_column_query_runs() -> None:
    db, _issued = _catalog_wide([("shop", "orders", "order_day", "date", True, 1, 0)])

    assert db.get_partition_columns() is None


def test_a_new_extraction_forgets_the_partitions_of_the_last() -> None:
    db, _issued = _catalog_wide([("shop", "orders", "order_day", "date", True, 1, 0)])
    db.get_columns()
    assert db.get_partition_columns() is not None

    db.get_tables()

    assert db.get_partition_columns() is None


def test_a_describe_result_that_cannot_be_read_leaves_only_its_partitions_out(
    monkeypatch: MonkeyPatch,
) -> None:
    """A partition hint must not cost the table its columns, nor fail the ingest."""

    def unreadable(_described: pd.DataFrame) -> list[str]:
        raise TypeError("an unexpected cell")

    monkeypatch.setattr(
        "auto_ontology.connectors.databricks._described_partitions", unreadable
    )
    db, _issued = _describing_schema(
        {"orders": _extended(["order_id", "order_day"], partitions=["order_day"])}
    )

    columns = db.get_columns()
    partitions = db.get_partition_columns()

    assert list(columns["column_name"]) == ["order_id", "order_day"]
    assert partitions is not None and partitions.empty


def test_a_missing_column_error_about_another_column_is_not_this_column() -> None:
    from auto_ontology.connectors.databricks import _says_column_missing

    error = Exception(
        "[UNRESOLVED_COLUMN.WITH_SUGGESTION] A column with name `other` cannot be "
        "resolved. Did you mean one of: [`partition_index`]. SQLSTATE: 42703"
    )

    assert not _says_column_missing(error, "partition_index")
    assert _says_column_missing(error, "other")


def _execute_with(
    monkeypatch: MonkeyPatch,
    description: list[tuple[Any, ...]],
    rows: list[tuple[Any, ...]],
) -> pd.DataFrame:
    """Run one statement on a fake cursor that reports *description* and *rows*."""

    class FakeCursor:
        def __init__(self) -> None:
            self.description = description

        def __enter__(self) -> "FakeCursor":
            return self

        def __exit__(self, *_exc: Any) -> None:
            return None

        def execute(self, _sql_text: str, _parameters: Any = None) -> None:
            return None

        def fetchall(self) -> list[tuple[Any, ...]]:
            return rows

    class FakeConnection:
        def cursor(self) -> FakeCursor:
            return FakeCursor()

        def close(self) -> None:
            return None

    monkeypatch.setattr(
        "auto_ontology.connectors.databricks.sql.connect",
        lambda **_kwargs: FakeConnection(),
    )
    return DatabricksDatabase(_connection_string()).execute("SELECT id FROM t")


def _column(name: str, type_code: str) -> tuple[Any, ...]:
    # databricks-sql-connector: (name, type_code, display_size, internal_size,
    # precision, scale, null_ok), with type_code a lowercase type name.
    return (name, type_code, None, None, None, None, None)


@pytest.mark.parametrize(
    ("type_code", "value"),
    [
        ("bigint", 2**53 + 1),
        ("bigint", 2**63 - 1),
        ("int", 2**31 - 1),
        ("smallint", 32767),
        ("tinyint", 127),
    ],
)
def test_an_integer_column_with_a_null_keeps_exact_values(
    monkeypatch: MonkeyPatch, type_code: str, value: int
) -> None:
    """pandas would read the column as float64, rounding ids above 2**53."""
    frame = _execute_with(monkeypatch, [_column("id", type_code)], [(value,), (None,)])

    assert frame["id"].dtype == "object"
    assert frame["id"].tolist() == [value, None]
    assert type(frame["id"].iloc[0]) is int


@pytest.mark.parametrize(
    ("rows", "dtype", "values"),
    [
        ([(1,), (2,)], "int64", [1, 2]),
        ([(None,), (None,)], "object", [None, None]),
        ([], "object", []),
    ],
    ids=["no-null", "all-null", "no-rows"],
)
def test_an_integer_column_without_a_mixed_null_keeps_its_dtype(
    monkeypatch: MonkeyPatch,
    rows: list[tuple[Any, ...]],
    dtype: str,
    values: list[Any],
) -> None:
    frame = _execute_with(monkeypatch, [_column("id", "bigint")], rows)

    assert frame["id"].dtype == dtype
    assert frame["id"].tolist() == values


def test_only_the_integer_columns_are_rebuilt(monkeypatch: MonkeyPatch) -> None:
    big = 2**53 + 1
    description = [
        _column("ratio", "double"),
        _column("id", "bigint"),
        _column("id", "int"),
    ]
    rows = [(0.5, big, 5), (None, None, None)]

    frame = _execute_with(monkeypatch, description, rows)

    assert frame.dtypes.tolist() == ["float64", "object", "object"]
    assert frame.iloc[:, 1].tolist() == [big, None]
    assert frame.iloc[:, 2].tolist() == [5, None]


def test_partition_order_reads_an_object_partition_index() -> None:
    """With a NULL in it, ``partition_index`` now arrives as Python ints and None."""
    columns = pd.DataFrame(
        {
            "table_schema": ["s", "s", "s"],
            "table_name": ["t", "t", "t"],
            "column_name": ["a", "b", "c"],
            "partition_index": pd.Series([None, 1, 0], dtype=object),
        }
    )

    partitions = _indexed_partitions(columns)

    assert partitions["partition_columns"].tolist() == [["c", "b"]]
