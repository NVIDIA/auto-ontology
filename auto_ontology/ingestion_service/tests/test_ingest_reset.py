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

The staging collection is also shared: two runs on the same database stage
into it at once, so at publish time it can hold more than this run wrote
(the other run's rows landed meanwhile) or less (the other run published
and cleared it mid-run). This run's own count cannot see either, so the
publish itself must check the staged count against the count this run
wrote and refuse a set that is not exactly its own complete index.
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

    def publish_from(self, staging: _StagingVdb, expected: int | None = None) -> int:
        self.publish_calls += 1
        staged = sum(len(batch) for batch in staging.written)
        if expected is not None and staged != expected:
            # The real publish raises inside its transaction, so the swap
            # rolls back and the live rows stay exactly as they were.
            raise RuntimeError(f"staged row count is {staged}, expected {expected}")
        self.published = list(staging.written)
        return staged


class _SharedStagingVdb(_StagingVdb):
    """Staging a second run on the same database is writing into at once.

    The other run's rows land after this run staged its own -- the
    ``foreign`` batches are appended on the first write -- so at publish
    time the collection holds more than this run wrote.
    """

    def __init__(self, foreign: list) -> None:
        super().__init__()
        self._foreign = foreign
        self._landed = False

    def run(self, records: list) -> int:
        written = super().run(records)
        if not self._landed:
            self._landed = True
            self.written.extend(self._foreign)
        return written


class _ClearedStagingVdb(_StagingVdb):
    """Staging a concurrent run's publish empties in the middle of this run.

    The other run publishes -- clearing the collection for this database --
    after this run's first chunk landed, so only the later chunks are left
    when this run comes to publish.
    """

    def __init__(self) -> None:
        super().__init__()
        self._writes = 0

    def run(self, records: list) -> int:
        self._writes += 1
        if self._writes > 1:
            self.written.clear()
        return super().run(records)


def _share_staging(monkeypatch: pytest.MonkeyPatch, staging: _StagingVdb) -> None:
    """Point ``run_ingest``'s staging store at a collection shared with
    another run, replacing the per-test store the fixture installs."""
    import auto_ontology.ingestion_service.ingest as mod

    monkeypatch.setattr(mod, "get_vdb", lambda **kwargs: staging)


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


def test_a_concurrent_runs_rows_in_staging_are_not_published(
    stores: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another run's rows sit in the shared staging collection at publish
    time. This run wrote exactly its expected count, so its own check
    passes -- but the staged set is not its complete index, and publishing
    it would swap in the other run's partial rows."""
    from auto_ontology.ingestion_service.ingest import run_ingest

    _share_staging(monkeypatch, _SharedStagingVdb([[_row("x", [0.9, 0.9])]]))
    _embed_yielding(
        monkeypatch,
        [_row("a", [0.1, 0.2]), _row("b", [0.3, 0.4])],
    )

    with pytest.raises(RuntimeError):
        run_ingest(_Connector())

    assert stores.live.published == []


def test_a_concurrent_publish_clearing_staging_is_not_published(
    stores: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The other run published first and cleared staging for the database,
    taking this run's first chunk with it. This run still wrote its
    expected count, but only the later chunk is staged at publish time --
    publishing it would replace the index with a partial one and log
    success."""
    from auto_ontology.ingestion_service.ingest import run_ingest

    _share_staging(monkeypatch, _ClearedStagingVdb())
    _embed_yielding(
        monkeypatch,
        [_row("a", [0.1, 0.2])],
        [_row("b", [0.3, 0.4])],
    )

    with pytest.raises(RuntimeError):
        run_ingest(_Connector())

    assert stores.live.published == []
