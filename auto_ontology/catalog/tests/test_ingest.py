# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for :func:`auto_ontology.catalog.ingest.ingest_catalog`.

``ingest_catalog`` replaces the library's ``TabularSchemaExtractOp``. These
cover the parts that were the operator's contract rather than its plumbing: the
empty paths, and the ``(tables_df, columns_df)`` concat across schemas that
``CatalogEmbeddingRowsOp`` consumes downstream.
"""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest

from auto_ontology.catalog import ingest
from auto_ontology.catalog.ingest import ingest_catalog


@pytest.fixture(autouse=True)
def _isolate_catalog_store(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ingest, "lock_refresh", lambda _name: nullcontext())
    monkeypatch.setattr(ingest, "lock_catalog_publication", lambda *_: nullcontext())
    monkeypatch.setattr(ingest, "ensure_lock_held", lambda *_: None)
    monkeypatch.setattr(
        ingest,
        "catalog_snapshot",
        lambda _name: {"tables": [], "columns": [], "foreign_keys": []},
    )
    monkeypatch.setattr(ingest, "key_checkpoint", lambda _name: None)
    monkeypatch.setattr(ingest, "save_key_checkpoint", lambda *_: None)
    monkeypatch.setattr(ingest, "_record_review_baselines", lambda _name: [])
    monkeypatch.setattr(
        ingest, "_backfill_sql_reviews", lambda *a, **kw: {"flagged": []}
    )
    monkeypatch.setattr(ingest, "mark_incompatible_column_reviews", lambda _name: [])
    monkeypatch.setattr(
        ingest,
        "_follow_source_descriptions",
        lambda _name, _data, _before: {"tables": [], "columns": []},
    )
    monkeypatch.setattr(ingest, "record_refresh", lambda *args: 1)


def _schema(
    tables: pd.DataFrame | None, columns: pd.DataFrame | None
) -> SimpleNamespace:
    return SimpleNamespace(tables_df=tables, columns_df=columns)


def _assert_empty_pair(pair: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    tables_df, columns_df = pair
    assert tables_df.empty and columns_df.empty


def test_returns_empty_pair_for_no_connector() -> None:
    tables_df, columns_df = ingest_catalog(None)
    assert tables_df.empty and columns_df.empty


def test_returns_empty_pair_when_extraction_yields_nothing() -> None:
    """A connector with no tables must not reach the writer at all."""
    connector = SimpleNamespace(dialect="sqlite", database_name="empty")
    with (
        patch(
            "auto_ontology.catalog.ingest.extract_tabular_db_data", return_value={}
        ) as extract,
        patch("auto_ontology.catalog.ingest.populate_tabular_data") as write,
    ):
        _assert_empty_pair(ingest_catalog(connector))

    extract.assert_called_once_with(connector)
    write.assert_not_called()


def test_returns_empty_pair_when_writer_reports_no_schemas() -> None:
    connector = SimpleNamespace(dialect="sqlite", database_name="empty")
    with (
        patch(
            "auto_ontology.catalog.ingest.extract_tabular_db_data",
            return_value={"tables": 1, "database_name": "empty"},
        ),
        patch("auto_ontology.catalog.ingest.populate_tabular_data", return_value={}),
        patch("auto_ontology.catalog.ingest.mark_incompatible_reviews") as reconcile,
    ):
        _assert_empty_pair(ingest_catalog(connector))
    reconcile.assert_not_called()


def test_concatenates_every_schema_and_keeps_them_distinguishable() -> None:
    """The per-row ``table_schema`` is what keeps two schemas apart downstream."""
    schemas = {
        "public": _schema(
            pd.DataFrame(
                [{"id": "t1", "table_name": "film", "table_schema": "public"}]
            ),
            pd.DataFrame(
                [{"id": "c1", "table_name": "film", "table_schema": "public"}]
            ),
        ),
        "analytics": _schema(
            pd.DataFrame(
                [{"id": "t2", "table_name": "film", "table_schema": "analytics"}]
            ),
            pd.DataFrame(
                [{"id": "c2", "table_name": "film", "table_schema": "analytics"}]
            ),
        ),
    }
    connector = SimpleNamespace(dialect="postgres", database_name="pagila")
    with (
        patch(
            "auto_ontology.catalog.ingest.extract_tabular_db_data",
            return_value={"tables": 1, "database_name": "pagila"},
        ),
        patch(
            "auto_ontology.catalog.ingest.populate_tabular_data", return_value=schemas
        ) as write,
        patch(
            "auto_ontology.catalog.ingest.mark_incompatible_reviews", return_value=[]
        ) as reconcile,
    ):
        tables_df, columns_df = ingest_catalog(connector)

    assert write.call_args.kwargs == {"num_workers": 4, "dialect": "postgres"}
    reconcile.assert_called_once_with("pagila")
    assert list(tables_df["id"]) == ["t1", "t2"]
    assert list(columns_df["id"]) == ["c1", "c2"]
    assert sorted(tables_df["table_schema"]) == ["analytics", "public"]


def test_skips_schemas_that_produced_no_frames() -> None:
    """``Schema.tables_df`` is None until the schema is written; drop those."""
    schemas = {
        "public": _schema(
            pd.DataFrame([{"id": "t1", "table_schema": "public"}]),
            None,
        ),
        "empty": _schema(None, None),
    }
    connector = SimpleNamespace(dialect="postgres", database_name="pagila")
    with (
        patch(
            "auto_ontology.catalog.ingest.extract_tabular_db_data",
            return_value={"tables": 1, "database_name": "pagila"},
        ),
        patch(
            "auto_ontology.catalog.ingest.populate_tabular_data", return_value=schemas
        ),
        patch(
            "auto_ontology.catalog.ingest.mark_incompatible_reviews", return_value=[]
        ),
    ):
        tables_df, columns_df = ingest_catalog(connector)

    assert list(tables_df["id"]) == ["t1"]
    assert columns_df.empty


def test_a_failed_review_scan_does_not_fail_the_written_ingest() -> None:
    schemas = {"public": _schema(pd.DataFrame([{"id": "t1"}]), None)}
    connector = SimpleNamespace(dialect="postgres", database_name="pagila")
    with (
        patch(
            "auto_ontology.catalog.ingest.extract_tabular_db_data",
            return_value={"tables": 1, "database_name": "pagila"},
        ),
        patch(
            "auto_ontology.catalog.ingest.populate_tabular_data", return_value=schemas
        ),
        patch(
            "auto_ontology.catalog.ingest.mark_incompatible_reviews",
            side_effect=RuntimeError("store is down"),
        ),
    ):
        tables_df, _ = ingest_catalog(connector)

    assert list(tables_df["id"]) == ["t1"]


def test_nothing_readable_fails_after_the_write(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology.catalog.extract import IncompleteCatalogExtractionError

    refreshed = []
    unreadable = frozenset({("shop", "orders"), ("shop", "customer")})

    def refresh(connector: object) -> ingest.CatalogIngestResult:
        refreshed.append(connector)
        return ingest.CatalogIngestResult(pd.DataFrame(), pd.DataFrame(), unreadable)

    monkeypatch.setattr(ingest, "refresh_catalog", refresh)
    connector = SimpleNamespace(dialect="postgres", database_name="shop")

    with pytest.raises(
        IncompleteCatalogExtractionError,
        match="None of the 2 relation.*database shop.*shop.customer, shop.orders",
    ):
        ingest_catalog(connector)
    assert refreshed == [connector]


def test_partially_readable_refresh_returns_what_was_written(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tables = pd.DataFrame([{"id": "t1", "table_name": "customer"}])
    monkeypatch.setattr(
        ingest,
        "refresh_catalog",
        lambda _: ingest.CatalogIngestResult(
            tables, pd.DataFrame(), frozenset({("shop", "orders")})
        ),
    )

    tables_df, _ = ingest_catalog(SimpleNamespace(database_name="shop"))

    assert list(tables_df["id"]) == ["t1"]


def test_retired_sql_without_a_table_job_refuses_to_orphan_its_vectors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    column = {"schema": "main", "table": "orders", "column": "amount", "id": "c1"}
    before = {
        "tables": [],
        "columns": [{**column, "table_id": "t1", "data_type": "INTEGER"}],
        "foreign_keys": [],
        "generated_sql": [
            {
                "id": "sql-1",
                "expression": "SUM(amount)",
                "table_ids": [],
                "column_ids": ["c1"],
                "owner_tables": ["t1"],
            }
        ],
    }
    after = {"tables": [], "columns": [], "foreign_keys": []}
    monkeypatch.setattr(ingest, "retire_generated_sql", lambda rows: ["sql-1"])
    monkeypatch.setattr(ingest, "retire_inferred_edges", lambda keys: [])

    def unexpected(*_args: object) -> None:
        pytest.fail("Nothing may be queued without the vector cleanup")

    monkeypatch.setattr(ingest, "enqueue_semantic_refreshes", unexpected)

    with pytest.raises(RuntimeError, match="vector cleanup"):
        ingest._reconcile_generated("shop", before, after)
