# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A failed embed must leave the live vectors in place.

Catalog ingestion upserts successful chunks by catalog id. A chunk whose every
request failed comes back without an embedding and is skipped, so the previous
vector survives. Once the new catalog ids are known, vectors for removed
tables or columns are deleted individually; the whole database collection is
never cleared.
"""

from __future__ import annotations

from typing import Any, Iterator

import pandas as pd
import pytest


class _Connector:
    database_name = "pagila"


class _RecordingVdb:
    def __init__(self, existing_ids: set[str] | None = None) -> None:
        self.written: list[Any] = []
        self.existing_ids = existing_ids or set()
        self.deleted_ids: set[str] = set()

    def run(self, records: list, *, upsert: bool = False) -> int:
        self.upsert = upsert
        self.written.extend(records)
        return sum(len(batch) for batch in records)

    def ids_by_database(self, database_name: str) -> set[str]:
        return set(self.existing_ids)

    def delete_by_ids(self, node_ids: list[str]) -> int:
        self.deleted_ids.update(node_ids)
        return len(node_ids)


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
def opened_vdbs(monkeypatch: pytest.MonkeyPatch) -> list[_RecordingVdb]:
    import auto_ontology.ingestion_service.ingest as mod

    monkeypatch.setattr(mod, "get_embed_params", lambda: {})
    monkeypatch.setattr(
        mod,
        "ingest_catalog",
        lambda c: (
            pd.DataFrame([{"id": "a"}], columns=["id"]),
            pd.DataFrame(columns=["id"]),
        ),
    )
    monkeypatch.setattr(mod, "is_flag_enabled", lambda key: False)
    monkeypatch.setattr(mod, "enrich_low_cardinality_values", lambda c, db: 0)
    monkeypatch.setattr(mod, "CatalogEmbeddingRowsOp", lambda **kw: lambda pair: pair)

    created: list[_RecordingVdb] = []

    def _get_data_vdb(**kwargs: Any) -> _RecordingVdb:
        assert not kwargs.get("reset")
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
    opened_vdbs: list[_RecordingVdb], monkeypatch: pytest.MonkeyPatch
) -> None:
    from auto_ontology.ingestion_service.ingest import run_ingest

    _embed_yielding(
        monkeypatch,
        [_row("a", None), _row("b", [])],
    )

    run_ingest(_Connector())

    assert opened_vdbs[0].written == []


def test_removed_catalog_ids_are_deleted_without_resetting_the_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import auto_ontology.ingestion_service.ingest as mod

    monkeypatch.setattr(mod, "get_embed_params", lambda: {})
    monkeypatch.setattr(
        mod,
        "ingest_catalog",
        lambda c: (
            pd.DataFrame([{"id": "t1"}]),
            pd.DataFrame([{"id": "c1"}]),
        ),
    )
    monkeypatch.setattr(mod, "is_flag_enabled", lambda key: False)
    monkeypatch.setattr(mod, "enrich_low_cardinality_values", lambda c, db: 0)
    monkeypatch.setattr(
        mod,
        "CatalogEmbeddingRowsOp",
        lambda **kw: lambda pair: pair,
    )
    _embed_yielding(monkeypatch, [_row("t1", [0.1]), _row("c1", [0.2])])
    vdb = _RecordingVdb({"t1", "c1", "removed"})
    monkeypatch.setattr(mod, "get_data_vdb", lambda **kwargs: vdb)

    mod.run_ingest(_Connector())

    assert vdb.upsert is True
    assert vdb.deleted_ids == {"removed"}


def test_stale_vectors_are_removed_even_when_the_embed_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import auto_ontology.ingestion_service.ingest as mod

    monkeypatch.setattr(mod, "get_embed_params", lambda: {})
    monkeypatch.setattr(
        mod,
        "ingest_catalog",
        lambda c: (pd.DataFrame([{"id": "t1"}]), pd.DataFrame([{"id": "c1"}])),
    )
    monkeypatch.setattr(mod, "is_flag_enabled", lambda key: False)
    monkeypatch.setattr(mod, "enrich_low_cardinality_values", lambda c, db: 0)
    monkeypatch.setattr(mod, "CatalogEmbeddingRowsOp", lambda **kw: lambda pair: pair)
    _embed_yielding(monkeypatch, [_row("t1", None)])
    vdb = _RecordingVdb({"t1", "c1", "removed"})
    monkeypatch.setattr(mod, "get_data_vdb", lambda **kwargs: vdb)

    mod.run_ingest(_Connector())

    assert vdb.deleted_ids == {"removed"}


def test_the_first_embedded_chunk_is_upserted(
    opened_vdbs: list[_RecordingVdb], monkeypatch: pytest.MonkeyPatch
) -> None:
    from auto_ontology.ingestion_service.ingest import run_ingest

    _embed_yielding(
        monkeypatch,
        [_row("a", None)],
        [_row("b", [0.1, 0.2]), _row("c", [])],
    )

    run_ingest(_Connector())

    assert len(opened_vdbs) == 1
    written = [
        record["metadata"]["id"] for batch in opened_vdbs[0].written for record in batch
    ]
    assert written == ["b"]
    assert opened_vdbs[0].upsert is True
