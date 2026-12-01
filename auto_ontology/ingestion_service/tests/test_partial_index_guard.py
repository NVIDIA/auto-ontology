# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A mid-run embedding failure must not publish a partial search index.

The repro from #788: first batch succeeds, later batches time out. The old
streaming-write design reset the VDB on the first usable batch, so the live
collection was replaced with whatever had embedded so far — a partial index
that still logged "finished successfully".

``run_ingest`` now buffers every embedded record and only resets when the
full expected row count is present. These tests verify the guard and the
successful path.
"""

from __future__ import annotations

from typing import Any, Iterator

import pandas as pd
import pytest


class _Connector:
    database_name = "testdb"


class _RecordingVdb:
    def __init__(self) -> None:
        self.written: list[Any] = []
        self.reset_called = False

    def run(self, records: list) -> int:
        self.written.extend(records)
        return sum(len(batch) for batch in records)


def _row(node_id: str, embedding: list[float] | None) -> dict:
    metadata: dict[str, Any] = {
        "id": node_id,
        "label": "Table",
        "name": node_id,
        "source_path": f"auto_ontology:{node_id}",
        "database_name": "testdb",
        "content_metadata": {"id": node_id},
    }
    if embedding is not None:
        metadata["embedding"] = embedding
    return {
        "text": f"row {node_id}",
        "path": f"auto_ontology:{node_id}",
        "page_number": -1,
        "metadata": metadata,
    }


def _setup(
    monkeypatch: pytest.MonkeyPatch, expected: int
) -> tuple[list[_RecordingVdb], pd.DataFrame]:
    """Patch run_ingest deps; return (vdb_list, embed_frame)."""
    import auto_ontology.ingestion_service.ingest as mod

    rows = [_row(f"r{i}", None) for i in range(expected)]
    embed_frame = pd.DataFrame(rows)

    monkeypatch.setattr(mod, "get_embed_params", lambda: {})
    monkeypatch.setattr(
        mod,
        "ingest_catalog",
        lambda c: (pd.DataFrame([{"id": "t"}]), pd.DataFrame([{"id": "c"}])),
    )
    monkeypatch.setattr(mod, "is_pii_detection_enabled", lambda: False)
    monkeypatch.setattr(
        mod, "CatalogEmbeddingRowsOp", lambda **kw: lambda pair: embed_frame
    )

    created: list[_RecordingVdb] = []

    def _get_data_vdb(**kwargs: Any) -> _RecordingVdb:
        vdb = _RecordingVdb()
        vdb.reset_called = kwargs.get("reset", False)
        created.append(vdb)
        return vdb

    monkeypatch.setattr(mod, "get_data_vdb", _get_data_vdb)
    return created, embed_frame


def _embed_chunks(monkeypatch: pytest.MonkeyPatch, *chunks: list[dict]) -> None:
    import auto_ontology.ingestion_service.ingest as mod

    def _gen(rows: Any, params: Any, label: str = "") -> Iterator[pd.DataFrame]:
        for chunk in chunks:
            yield pd.DataFrame(chunk)

    monkeypatch.setattr(mod, "batch_embed_chunks", _gen)


def test_first_batch_success_then_failure_keeps_previous_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The #788 repro: 8 rows, first batch embeds 1, rest fail."""
    resets, _ = _setup(monkeypatch, expected=8)
    _embed_chunks(
        monkeypatch,
        [_row("r0", [0.1, 0.2])],  # first batch: 1 embedded
        *([[_row(f"r{i}", None)]] for i in range(1, 8)),  # 7 failed batches
    )

    from auto_ontology.ingestion_service.ingest import run_ingest

    run_ingest(_Connector())

    assert resets == []  # no reset — previous index retained


def test_all_rows_embedded_resets_and_writes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Complete embed: reset once, write all records."""
    resets, _ = _setup(monkeypatch, expected=4)
    _embed_chunks(
        monkeypatch,
        [_row("r0", [0.1]), _row("r1", [0.2])],
        [_row("r2", [0.3]), _row("r3", [0.4])],
    )

    from auto_ontology.ingestion_service.ingest import run_ingest

    run_ingest(_Connector())

    assert len(resets) == 1
    assert resets[0].reset_called is True
    written = sorted(r["metadata"]["id"] for batch in resets[0].written for r in batch)
    assert written == ["r0", "r1", "r2", "r3"]


def test_zero_expected_rows_does_not_reset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty catalog → no embed rows → no reset."""
    import auto_ontology.ingestion_service.ingest as mod

    monkeypatch.setattr(mod, "get_embed_params", lambda: {})
    monkeypatch.setattr(
        mod, "ingest_catalog", lambda c: (pd.DataFrame(), pd.DataFrame())
    )
    monkeypatch.setattr(mod, "is_pii_detection_enabled", lambda: False)
    monkeypatch.setattr(
        mod, "CatalogEmbeddingRowsOp", lambda **kw: lambda pair: pd.DataFrame()
    )
    monkeypatch.setattr(
        mod, "batch_embed_chunks", lambda rows, params, label="": iter([])
    )
    created: list[_RecordingVdb] = []
    monkeypatch.setattr(
        mod, "get_data_vdb", lambda **kw: created.append(_RecordingVdb()) or created[-1]
    )

    from auto_ontology.ingestion_service.ingest import run_ingest

    run_ingest(_Connector())

    assert created == []


def test_all_batches_fail_keeps_previous_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every batch fails → no embedded rows → no reset (existing guard)."""
    resets, _ = _setup(monkeypatch, expected=4)
    _embed_chunks(
        monkeypatch,
        [_row("r0", None), _row("r1", None)],
        [_row("r2", None), _row("r3", [])],
    )

    from auto_ontology.ingestion_service.ingest import run_ingest

    run_ingest(_Connector())

    assert resets == []
