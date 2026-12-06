# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A failed embed must never replace the live catalog.

``run_ingest`` writes each chunk under a pending name and publishes only when
every row that could be written was. A chunk whose every request failed still
comes back as rows, each without an embedding -- or, from older code paths, with
an empty one -- and those count as not written: the refresh then fails and the
previous run's rows stay in place.
"""

from __future__ import annotations

from typing import Any, Iterator

import pandas as pd
import pytest


class _Connector:
    database_name = "pagila"


class _RecordingVdb:
    def __init__(self) -> None:
        self.written: list[Any] = []
        self.published: tuple[str, str, int] | None = None
        self.discarded: list[str] = []

    def purge_stale_pending(self, older_than_s: float) -> int:
        return 0

    def run(self, records: list, *, database_name: str | None = None) -> int:
        assert database_name and database_name.startswith("~pending~")
        self.written.extend(records)
        return sum(len(batch) for batch in records)

    def begin_attempt(self, database: str) -> int:
        return 1

    def publish_pending(
        self, pending: str, database: str, expected_rows: int, attempt: int
    ) -> int:
        self.published = (pending, database, expected_rows)
        return expected_rows

    def discard_pending(self, pending: str) -> int:
        self.discarded.append(pending)
        return 0

    def close(self) -> None:
        pass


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
def opened(monkeypatch: pytest.MonkeyPatch) -> list[_RecordingVdb]:
    import auto_ontology.ingestion_service.ingest as mod

    monkeypatch.setattr(mod, "get_embed_params", lambda: {})
    monkeypatch.setattr(mod, "ingest_catalog", lambda c: ([1], [1]))
    monkeypatch.setattr(mod, "is_flag_enabled", lambda key: False)

    created: list[_RecordingVdb] = []

    def _get_data_vdb(**kwargs: Any) -> _RecordingVdb:
        vdb = _RecordingVdb()
        created.append(vdb)
        return vdb

    monkeypatch.setattr(mod, "get_data_vdb", _get_data_vdb)
    return created


def _embed_yielding(
    monkeypatch: pytest.MonkeyPatch, expected: list[dict], *chunks: list[dict]
) -> None:
    """The catalog yields *expected* rows; the embed step yields *chunks*."""
    import auto_ontology.ingestion_service.ingest as mod

    monkeypatch.setattr(
        mod, "CatalogEmbeddingRowsOp", lambda **kw: lambda pair: pd.DataFrame(expected)
    )

    def _chunks(rows: Any, params: Any, label: str = "") -> Iterator[pd.DataFrame]:
        for chunk in chunks:
            yield pd.DataFrame(chunk)

    monkeypatch.setattr(mod, "batch_embed_chunks", _chunks)


def test_a_chunk_that_failed_to_embed_leaves_the_catalog_alone(
    opened: list[_RecordingVdb], monkeypatch: pytest.MonkeyPatch
) -> None:
    from auto_ontology.ingestion_service.ingest import run_ingest

    rows = [_row("a", None), _row("b", [])]
    _embed_yielding(monkeypatch, rows, rows)

    with pytest.raises(RuntimeError, match="incomplete"):
        run_ingest(_Connector())

    # Nothing was embedded, so nothing was written, published or left pending.
    assert len(opened) == 1
    assert opened[0].written == [] and opened[0].published is None
    assert len(opened[0].discarded) == 1


def test_a_partly_embedded_refresh_is_not_published(
    opened: list[_RecordingVdb], monkeypatch: pytest.MonkeyPatch
) -> None:
    from auto_ontology.ingestion_service.ingest import run_ingest

    _embed_yielding(
        monkeypatch,
        [_row("a", None), _row("b", None), _row("c", None)],
        [_row("a", None)],
        [_row("b", [0.1, 0.2]), _row("c", [])],
    )

    with pytest.raises(RuntimeError, match="2 of 3"):
        run_ingest(_Connector())

    assert len(opened) == 1
    assert opened[0].published is None
    assert len(opened[0].discarded) == 1


def test_a_complete_refresh_is_published(
    opened: list[_RecordingVdb], monkeypatch: pytest.MonkeyPatch
) -> None:
    from auto_ontology.ingestion_service.ingest import run_ingest

    _embed_yielding(
        monkeypatch,
        [_row("a", None), _row("b", None)],
        [_row("a", [0.1, 0.2])],
        [_row("b", [0.3, 0.4])],
    )

    run_ingest(_Connector())

    assert len(opened) == 1
    written = [
        record["metadata"]["id"] for batch in opened[0].written for record in batch
    ]
    assert written == ["a", "b"]
    assert opened[0].published is not None
    assert opened[0].published[1:] == ("pagila", 2)
