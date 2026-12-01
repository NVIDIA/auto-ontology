# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A failed embed must never touch the live catalog.

``run_ingest`` builds the replacement index in a staging collection and
publishes it only once every expected row has embedded. The live collection
keeps the previous run's rows the whole time, so a refresh that comes up
short -- one batch embedded, the rest timed out -- discards its staging rows
and reports failure instead of swapping in a partial index and logging
success. That is the regression from #788; the all-batches-fail case below
is the older #375 guard, now with the failure reported as well.

A chunk whose every request failed still comes back as rows, each without
an embedding -- or, from older code paths, with an empty one -- and those
must count as "nothing to write": a refresh with nothing staged must not
publish either.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Iterator

import pandas as pd
import pytest


class _Connector:
    database_name = "pagila"


class _StagingVdb:
    """The staging collection: rows land here first, where nothing searches."""

    def __init__(self) -> None:
        self.written: list[Any] = []

    def run(self, records: list) -> int:
        self.written.extend(records)
        return sum(len(batch) for batch in records)

    def delete_by_database(self, database_name: str) -> list[str]:
        self.written.clear()
        return []


class _LiveVdb:
    """The live collection: only a publish may change what it holds."""

    def __init__(self) -> None:
        self.published: list[Any] = []
        self.publish_calls = 0

    def publish_from(self, staging: _StagingVdb) -> int:
        self.publish_calls += 1
        self.published = list(staging.written)
        return sum(len(batch) for batch in staging.written)


def _row(node_id: str, embedding: list[float] | None) -> dict:
    metadata: dict[str, Any] = {
        "id": node_id,
        "label": "Table",
        "name": node_id,
        "source_path": f"auto_ontology:{node_id}",
        "database_name": "pagila",
        "content_metadata": {"id": node_id},
    }
    if embedding is not None:
        metadata["embedding"] = embedding
    return {
        "text": f"table {node_id}",
        "path": f"auto_ontology:{node_id}",
        "page_number": -1,
        "metadata": metadata,
    }


@pytest.fixture
def stores(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    import auto_ontology.ingestion_service.ingest as mod
    from auto_ontology.vdb import DATA_VDB_STAGING_COLLECTION

    monkeypatch.setattr(mod, "get_embed_params", lambda: {})
    monkeypatch.setattr(mod, "ingest_catalog", lambda c: ([1], [1]))
    monkeypatch.setattr(mod, "is_flag_enabled", lambda key: False)
    monkeypatch.setattr(mod, "CatalogEmbeddingRowsOp", lambda **kw: lambda pair: pair)

    live = _LiveVdb()
    monkeypatch.setattr(mod, "get_data_vdb", lambda **kwargs: live)

    stagings: list[_StagingVdb] = []

    def _get_vdb(**kwargs: Any) -> _StagingVdb:
        assert kwargs.get("collection_name") == DATA_VDB_STAGING_COLLECTION
        assert kwargs.get("reset") is True
        staging = _StagingVdb()
        stagings.append(staging)
        return staging

    monkeypatch.setattr(mod, "get_vdb", _get_vdb)
    return SimpleNamespace(live=live, stagings=stagings)


def _embed_yielding(monkeypatch: pytest.MonkeyPatch, *chunks: list[dict]) -> None:
    import auto_ontology.ingestion_service.ingest as mod

    rows = [row for chunk in chunks for row in chunk]
    monkeypatch.setattr(
        mod,
        "CatalogEmbeddingRowsOp",
        lambda **kw: lambda pair: pd.DataFrame(rows),
    )

    def _chunks(rows_arg: Any, params: Any, label: str = "") -> Iterator[pd.DataFrame]:
        for chunk in chunks:
            yield pd.DataFrame(chunk)

    monkeypatch.setattr(mod, "batch_embed_chunks", _chunks)


def _published_ids(stores: SimpleNamespace) -> list[str]:
    return [
        record["metadata"]["id"] for batch in stores.live.published for record in batch
    ]


def test_a_chunk_that_failed_to_embed_does_not_touch_the_catalog(
    stores: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    from auto_ontology.ingestion_service.ingest import run_ingest

    _embed_yielding(
        monkeypatch,
        [_row("a", None), _row("b", [])],
    )

    with pytest.raises(RuntimeError, match="0 of 2"):
        run_ingest(_Connector())

    assert stores.stagings == []
    assert stores.live.publish_calls == 0
    assert stores.live.published == []


def test_a_later_chunk_failing_keeps_the_previous_index(
    stores: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The #788 regression: first batch in, every later batch timed out."""
    from auto_ontology.ingestion_service.ingest import run_ingest

    _embed_yielding(
        monkeypatch,
        [_row("a", [0.1, 0.2]), _row("b", [0.3, 0.4])],
        [_row("c", None), _row("d", [])],
    )

    with pytest.raises(RuntimeError, match="2 of 4"):
        run_ingest(_Connector())

    assert stores.live.publish_calls == 0
    assert stores.live.published == []
    # The staged rows went nowhere: discarded, not published.
    assert len(stores.stagings) == 1
    assert stores.stagings[0].written == []


def test_a_complete_refresh_publishes_the_replacement(
    stores: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    from auto_ontology.ingestion_service.ingest import run_ingest

    _embed_yielding(
        monkeypatch,
        [_row("a", [0.1, 0.2])],
        [_row("b", [0.3, 0.4]), _row("c", [0.5, 0.6])],
    )

    run_ingest(_Connector())

    assert stores.live.publish_calls == 1
    assert _published_ids(stores) == ["a", "b", "c"]
