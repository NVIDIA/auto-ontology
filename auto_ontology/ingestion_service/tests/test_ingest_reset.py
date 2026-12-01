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
(the other run's rows landed meanwhile) or less (rows this run staged are
gone). A count cannot tell the runs' rows apart -- two runs staging the
same number of rows are indistinguishable to one -- so each run stamps
its rows with its own attempt id, and the publish moves exactly the rows
carrying that id, checking their count against the count this run wrote.
The other run's rows are left staged for its own publish, and a discard
drops only the discarding run's rows.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Iterator

import pandas as pd
import pytest


class _Connector:
    database_name = "pagila"


def _attempt_of(record: Any) -> Any:
    return (record.get("metadata") or {}).get("ingest_attempt")


class _StagingVdb:
    """The staging collection: rows land here first, where nothing searches."""

    def __init__(self) -> None:
        self.written: list[Any] = []

    def run(self, records: list) -> int:
        self.written.extend(records)
        return sum(len(batch) for batch in records)

    def delete_by_database(
        self, database_name: str, *, attempt: str | None = None
    ) -> list[str]:
        if attempt is None:
            self.written.clear()
        else:
            self.written = [
                [r for r in batch if _attempt_of(r) != attempt]
                for batch in self.written
            ]
            self.written = [batch for batch in self.written if batch]
        return []


class _LiveVdb:
    """The live collection: only a publish may change what it holds."""

    def __init__(self) -> None:
        self.published: list[Any] = []
        self.publish_calls = 0

    def publish_from(
        self,
        staging: _StagingVdb,
        expected: int | None = None,
        *,
        attempt: str | None = None,
    ) -> int:
        self.publish_calls += 1
        own = [
            record
            for batch in staging.written
            for record in batch
            if attempt is None or _attempt_of(record) == attempt
        ]
        if expected is not None and len(own) != expected:
            # The real publish raises inside its transaction, so the swap
            # rolls back and the live rows stay exactly as they were.
            raise RuntimeError(f"staged row count is {len(own)}, expected {expected}")
        self.published = [own]
        # The real publish clears the published attempt's rows from
        # staging; every other run's rows stay where they were.
        staging.delete_by_database("pagila", attempt=attempt)
        return len(own)


class _FailingLiveVdb(_LiveVdb):
    """A live store whose publish always raises -- the staged-count check
    inside the real publish refusing the swap, for one."""

    def publish_from(
        self,
        staging: _StagingVdb,
        expected: int | None = None,
        *,
        attempt: str | None = None,
    ) -> int:
        self.publish_calls += 1
        raise RuntimeError("publish failed")


class _FailingStagingVdb(_StagingVdb):
    """A staging store whose second chunk write raises, partway through
    the run."""

    def __init__(self) -> None:
        super().__init__()
        self._writes = 0

    def run(self, records: list) -> int:
        self._writes += 1
        if self._writes > 1:
            raise RuntimeError("staging write failed")
        return super().run(records)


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
        # No reset: it would delete a concurrent run's staged rows along
        # with everything else staged for the database.
        assert kwargs.get("reset") is not True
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


def test_a_concurrent_runs_rows_in_staging_are_left_for_their_owner(
    stores: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another run's rows sit in the shared staging collection at publish
    time, and they number exactly what this run wrote -- a count cannot
    tell the two sets apart. This run must publish its own rows, by the
    attempt id stamped on them, and leave the other run's rows staged
    for its own publish."""
    from auto_ontology.ingestion_service.ingest import run_ingest

    foreign = _row("x", [0.9, 0.9])
    foreign["metadata"]["ingest_attempt"] = "another-runs-attempt"
    staging = _SharedStagingVdb([[foreign]])
    _share_staging(monkeypatch, staging)
    _embed_yielding(
        monkeypatch,
        [_row("a", [0.1, 0.2]), _row("b", [0.3, 0.4])],
    )

    run_ingest(_Connector())

    assert stores.live.publish_calls == 1
    assert _published_ids(stores) == ["a", "b"]
    # The other run's row is still staged, untouched by this publish.
    assert [r["metadata"]["id"] for b in staging.written for r in b] == ["x"]


def test_a_failed_publish_discards_only_this_runs_staged_rows(
    stores: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The publish raises -- its count check refused the swap. The run
    fails, and its staged rows are discarded: there is no later reset of
    the shared collection to clean them up, and leaving them would park
    a dead attempt's rows in staging for good. A concurrent run's rows
    staged alongside are not this run's to discard."""
    import auto_ontology.ingestion_service.ingest as mod
    from auto_ontology.ingestion_service.ingest import run_ingest

    foreign = _row("x", [0.9, 0.9])
    foreign["metadata"]["ingest_attempt"] = "another-runs-attempt"
    staging = _SharedStagingVdb([[foreign]])
    _share_staging(monkeypatch, staging)
    failing = _FailingLiveVdb()
    monkeypatch.setattr(mod, "get_data_vdb", lambda **kwargs: failing)
    _embed_yielding(
        monkeypatch,
        [_row("a", [0.1, 0.2]), _row("b", [0.3, 0.4])],
    )

    with pytest.raises(RuntimeError, match="publish failed"):
        run_ingest(_Connector())

    assert failing.publish_calls == 1
    assert failing.published == []
    # This run's rows are gone; the other run's row is still staged.
    assert [r["metadata"]["id"] for b in staging.written for r in b] == ["x"]


def test_a_failed_staging_write_discards_the_rows_already_staged(
    stores: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A chunk write raises partway through the run. The chunks already
    staged belong to this run and no publish is coming for them, so the
    run discards them on its way out rather than leaving them behind."""
    from auto_ontology.ingestion_service.ingest import run_ingest

    staging = _FailingStagingVdb()
    _share_staging(monkeypatch, staging)
    _embed_yielding(
        monkeypatch,
        [_row("a", [0.1, 0.2])],
        [_row("b", [0.3, 0.4])],
    )

    with pytest.raises(RuntimeError, match="staging write failed"):
        run_ingest(_Connector())

    assert stores.live.publish_calls == 0
    assert staging.written == []


def test_a_concurrent_publish_clearing_staging_is_not_published(
    stores: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """This run's first chunk is gone from staging at publish time. This
    run still wrote its expected count, but only the later chunk is
    staged -- publishing it would replace the index with a partial one
    and log success."""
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
