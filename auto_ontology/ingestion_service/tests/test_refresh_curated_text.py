# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A catalog refresh must embed curated descriptions, not source text.

``run_ingest`` used to build embedding rows from the *source* extraction
frames returned by ``ingest_catalog``. On a re-ingest the store preserves
curated descriptions and manual sample values, but those frames do not carry
the overrides — so the VDB was rebuilt from source text and curation
disappeared from search even though it survived in the catalog.

The fix re-fetches effective catalog rows (curated description, stored sample
values) from the store via ``fetch_tables_and_columns_by_node_ids`` and builds
embedding text from those. These tests verify the handoff and the fallback.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import pytest


class _Connector:
    database_name = "testdb"


def _source_tables_df() -> pd.DataFrame:
    """Extraction frames: source descriptions, no curated overrides."""
    return pd.DataFrame(
        [
            {
                "id": "tbl-1",
                "table_name": "orders",
                "table_schema": "public",
                "description": "source table desc",
            }
        ]
    )


def _source_columns_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "id": "col-1",
                "table_name": "orders",
                "table_schema": "public",
                "column_name": "status",
                "data_type": "text",
                "description": "source column desc",
                "sample_values": '["pending", "shipped"]',
            }
        ]
    )


def _curated_tables_df() -> pd.DataFrame:
    """Store frames: curated descriptions preserved across re-ingest."""
    return pd.DataFrame(
        [
            {
                "id": "tbl-1",
                "table_name": "orders",
                "table_schema": "public",
                "description": "CURATED table desc",
                "database_name": "testdb",
            }
        ]
    )


def _curated_columns_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "id": "col-1",
                "table_name": "orders",
                "table_schema": "public",
                "column_name": "status",
                "data_type": "text",
                "description": "CURATED column desc",
                "sample_values": ["pending", "shipped"],
                "database_name": "testdb",
            }
        ]
    )


@pytest.fixture
def _ingest_deps(monkeypatch: pytest.MonkeyPatch):
    """Patch run_ingest dependencies, capture the frames passed to embedding."""
    import auto_ontology.ingestion_service.ingest as mod

    monkeypatch.setattr(mod, "get_embed_params", lambda: {})
    monkeypatch.setattr(mod, "is_pii_detection_enabled", lambda: False)

    # Return source frames from ingest_catalog
    monkeypatch.setattr(
        mod,
        "ingest_catalog",
        lambda c: (_source_tables_df(), _source_columns_df()),
    )

    # Capture what frames CatalogEmbeddingRowsOp receives
    captured: dict[str, Any] = {}

    class _CaptureEmbedOp:
        def __init__(self, *, database_name: str) -> None:
            self._database_name = database_name

        def __call__(self, data: Any) -> pd.DataFrame:
            captured["tables_df"] = data[0]
            captured["columns_df"] = data[1]
            return pd.DataFrame()

    monkeypatch.setattr(mod, "CatalogEmbeddingRowsOp", _CaptureEmbedOp)

    # No embed chunks → no VDB write
    monkeypatch.setattr(
        mod,
        "batch_embed_chunks",
        lambda rows, params, label="": iter([]),
    )

    return captured


def test_refresh_uses_curated_descriptions_from_store(
    _ingest_deps: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The embedding op must receive curated frames, not source frames."""
    import auto_ontology.ingestion_service.ingest as mod

    def _fetch(node_ids: list[str]):
        return _curated_tables_df(), _curated_columns_df(), "testdb"

    monkeypatch.setattr(mod, "fetch_tables_and_columns_by_node_ids", _fetch)

    from auto_ontology.ingestion_service.ingest import run_ingest

    run_ingest(_Connector())

    tables_df = _ingest_deps["tables_df"]
    columns_df = _ingest_deps["columns_df"]

    assert tables_df.iloc[0]["description"] == "CURATED table desc"
    assert columns_df.iloc[0]["description"] == "CURATED column desc"


def test_refresh_passes_node_ids_to_fetch(
    _ingest_deps: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All table and column ids from the extraction are passed to the fetch."""
    import auto_ontology.ingestion_service.ingest as mod

    fetched_ids: list[str] = []

    def _fetch(node_ids: list[str]):
        fetched_ids.extend(node_ids)
        return _curated_tables_df(), _curated_columns_df(), "testdb"

    monkeypatch.setattr(mod, "fetch_tables_and_columns_by_node_ids", _fetch)

    from auto_ontology.ingestion_service.ingest import run_ingest

    run_ingest(_Connector())

    assert "tbl-1" in fetched_ids
    assert "col-1" in fetched_ids


def test_refresh_falls_back_to_source_frames_when_fetch_returns_empty(
    _ingest_deps: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the store returns nothing, embed from the extraction frames."""
    import auto_ontology.ingestion_service.ingest as mod

    monkeypatch.setattr(
        mod,
        "fetch_tables_and_columns_by_node_ids",
        lambda ids: (pd.DataFrame(), pd.DataFrame(), ""),
    )

    from auto_ontology.ingestion_service.ingest import run_ingest

    run_ingest(_Connector())

    tables_df = _ingest_deps["tables_df"]
    columns_df = _ingest_deps["columns_df"]

    # Source descriptions, not curated
    assert tables_df.iloc[0]["description"] == "source table desc"
    assert columns_df.iloc[0]["description"] == "source column desc"


def test_refresh_falls_back_on_fetch_exception(
    _ingest_deps: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fetch failure must not block ingest; fall back to source frames."""
    import auto_ontology.ingestion_service.ingest as mod

    def _boom(_ids: list[str]):
        raise RuntimeError("store is down")

    monkeypatch.setattr(mod, "fetch_tables_and_columns_by_node_ids", _boom)

    from auto_ontology.ingestion_service.ingest import run_ingest

    run_ingest(_Connector())

    tables_df = _ingest_deps["tables_df"]
    assert tables_df.iloc[0]["description"] == "source table desc"


def test_empty_catalog_skips_fetch(
    _ingest_deps: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty extraction must not attempt a store round trip."""
    import auto_ontology.ingestion_service.ingest as mod

    fetch_called = False

    def _fetch(node_ids: list[str]):
        nonlocal fetch_called
        fetch_called = True
        return pd.DataFrame(), pd.DataFrame(), ""

    monkeypatch.setattr(mod, "fetch_tables_and_columns_by_node_ids", _fetch)
    monkeypatch.setattr(
        mod, "ingest_catalog", lambda c: (pd.DataFrame(), pd.DataFrame())
    )

    from auto_ontology.ingestion_service.ingest import run_ingest

    run_ingest(_Connector())

    assert not fetch_called
