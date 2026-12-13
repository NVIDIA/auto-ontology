# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for :func:`dev_tools.local_ingest.run_ingest`."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from auto_ontology.catalog.extract import IncompleteCatalogExtractionError
from auto_ontology.catalog.ingest import CatalogIngestResult
from dev_tools import local_ingest


def test_nothing_readable_still_syncs_vectors_before_failing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector = SimpleNamespace(database_name="shop")
    monkeypatch.setattr(local_ingest, "create_connector", lambda _: connector)
    monkeypatch.setattr(
        local_ingest,
        "refresh_catalog",
        lambda _: CatalogIngestResult(
            pd.DataFrame(), pd.DataFrame(), frozenset({("shop", "orders")})
        ),
    )
    monkeypatch.setattr(local_ingest, "get_embed_params", lambda: {})
    synced: list[str] = []
    monkeypatch.setattr(
        local_ingest,
        "sync_catalog_embeddings",
        lambda name, _params: synced.append(name) or 0,
    )

    with pytest.raises(IncompleteCatalogExtractionError, match="shop.orders"):
        local_ingest.run_ingest("kyuubi://unused")

    assert synced == ["shop"]
