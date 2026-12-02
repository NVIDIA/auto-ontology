# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A failed embed must never reset the live catalog.

``run_ingest`` buffers every embedded record and only resets the data VDB
when the full expected row set is present. A dead endpoint, a bad key, or a
mid-run failure that leaves some rows un-embedded all keep the previous
run's rows in place.

See also ``test_partial_index_guard.py`` for the partial-embed scenario
(first batch succeeds, later batch fails) that motivated the buffering.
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

    def run(self, records: list) -> int:
        self.written.extend(records)
        return sum(len(batch) for batch in records)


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
def resets(monkeypatch: pytest.MonkeyPatch) -> list[_RecordingVdb]:
    import auto_ontology.ingestion_service.ingest as mod

    monkeypatch.setattr(mod, "get_embed_params", lambda: {})
    # Return a 2-row frame so expected_rows is 2 and a single embedded row
    # counts as partial.
    monkeypatch.setattr(
        mod,
        "ingest_catalog",
        lambda c: (pd.DataFrame([{"id": "t1"}]), pd.DataFrame([{"id": "c1"}])),
    )
    monkeypatch.setattr(mod, "is_pii_detection_enabled", lambda: False)
    # CatalogEmbeddingRowsOp returns a 2-row DataFrame so _row_count gives 2.
    _embed_frame = pd.DataFrame([_row("a", None), _row("b", None)])
    monkeypatch.setattr(
        mod, "CatalogEmbeddingRowsOp", lambda **kw: lambda pair: _embed_frame
    )

    created: list[_RecordingVdb] = []

    def _get_data_vdb(**kwargs: Any) -> _RecordingVdb:
        assert kwargs.get("reset") is True
        vdb = _RecordingVdb()
        created.append(vdb)
        return vdb

    monkeypatch.setattr(mod, "get_data_vdb", _get_data_vdb)
    return created


def _embed_yielding(monkeypatch: pytest.MonkeyPatch, *chunks: list[dict]) -> None:
    import auto_ontology.ingestion_service.ingest as mod

    def _chunks(rows: Any, params: Any, label: str = "") -> Iterator[pd.DataFrame]:
        for chunk in chunks:
            yield pd.DataFrame(chunk)

    monkeypatch.setattr(mod, "batch_embed_chunks", _chunks)


def test_a_chunk_that_failed_to_embed_does_not_reset_the_catalog(
    resets: list[_RecordingVdb], monkeypatch: pytest.MonkeyPatch
) -> None:
    from auto_ontology.ingestion_service.ingest import run_ingest

    _embed_yielding(
        monkeypatch,
        [_row("a", None), _row("b", [])],
    )

    run_ingest(_Connector())

    assert resets == []


def test_a_partial_embed_keeps_the_previous_index(
    resets: list[_RecordingVdb], monkeypatch: pytest.MonkeyPatch
) -> None:
    """First chunk embeds, later chunk fails — live index must survive."""
    from auto_ontology.ingestion_service.ingest import run_ingest

    _embed_yielding(
        monkeypatch,
        [_row("a", [0.1, 0.2])],
        [_row("b", None)],
    )

    run_ingest(_Connector())

    # Only 1 of 2 expected rows embedded → incomplete → no reset
    assert resets == []


def test_a_complete_embed_resets_and_writes_all_rows(
    resets: list[_RecordingVdb], monkeypatch: pytest.MonkeyPatch
) -> None:
    """When every expected row embeds, reset once and write them all."""
    from auto_ontology.ingestion_service.ingest import run_ingest

    _embed_yielding(
        monkeypatch,
        [_row("a", [0.1, 0.2])],
        [_row("b", [0.3, 0.4])],
    )

    run_ingest(_Connector())

    assert len(resets) == 1
    written = [
        record["metadata"]["id"] for batch in resets[0].written for record in batch
    ]
    assert sorted(written) == ["a", "b"]
