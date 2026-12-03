# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A failed embed must never reset the live catalog.

``run_ingest`` resets the data VDB lazily, on the first chunk with something
to write, so that a dead endpoint or a bad key leaves the previous run's rows
in place. A chunk whose every request failed still comes back as rows, each
without an embedding -- or, from older code paths, with an empty one -- and
those must count as "nothing to write" -- otherwise the reset fires and every row it was meant to
replace is then skipped on write.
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
    monkeypatch.setattr(mod, "ingest_catalog", lambda c: ([1], [1]))
    monkeypatch.setattr(mod, "is_pii_detection_enabled", lambda: False)
    monkeypatch.setattr(mod, "CatalogEmbeddingRowsOp", lambda **kw: lambda pair: pair)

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


def test_the_reset_waits_for_the_first_chunk_that_embedded(
    resets: list[_RecordingVdb], monkeypatch: pytest.MonkeyPatch
) -> None:
    from auto_ontology.ingestion_service.ingest import run_ingest

    _embed_yielding(
        monkeypatch,
        [_row("a", None)],
        [_row("b", [0.1, 0.2]), _row("c", [])],
    )

    run_ingest(_Connector())

    assert len(resets) == 1
    written = [
        record["metadata"]["id"] for batch in resets[0].written for record in batch
    ]
    assert written == ["b"]


# ----------------------------------------------------------------------------
# Ingests and deletes of one database run one at a time, in request order.
# ----------------------------------------------------------------------------


class _Named:
    def __init__(self, database_name: str) -> None:
        self.database_name = database_name


@pytest.fixture
def ordering(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Replace the ingest and the delete with steps that record their order."""
    import threading

    import auto_ontology.ingestion_service.ingest as mod

    state: dict[str, Any] = {
        "events": [],
        "release_ingest": threading.Event(),
        "ingest_started": threading.Event(),
        "deleted": threading.Event(),
        "ingested": threading.Event(),
    }

    def _ingest(connector: Any) -> None:
        state["events"].append(f"ingest {connector.database_name} start")
        state["ingest_started"].set()
        assert state["release_ingest"].wait(5)
        state["events"].append(f"ingest {connector.database_name} end")
        state["ingested"].set()

    def _delete(database_name: str | None = None) -> None:
        state["events"].append(f"delete {database_name}")
        state["deleted"].set()

    monkeypatch.setattr(mod, "_ingest", _ingest)
    monkeypatch.setattr(mod, "delete_all_data", _delete)
    return state


def test_a_delete_waits_for_an_ingest_already_running(ordering: dict) -> None:
    """Deleting a connection mid-ingest used to commit first; the ingest then
    wrote the rest of its vectors for a database that no longer existed."""
    import threading

    from auto_ontology.ingestion_service.ingest import (
        run_ingest,
        trigger_delete_ingest,
    )

    ingest = threading.Thread(target=run_ingest, args=(_Named("order_a"),))
    ingest.start()
    assert ordering["ingest_started"].wait(5)

    trigger_delete_ingest("order_a")
    assert not ordering["deleted"].wait(0.2)

    ordering["release_ingest"].set()
    ingest.join(5)
    assert ordering["deleted"].wait(5)
    assert ordering["events"] == [
        "ingest order_a start",
        "ingest order_a end",
        "delete order_a",
    ]


def test_an_ingest_requested_after_a_delete_does_not_write_it_back(
    ordering: dict,
) -> None:
    """A scheduled pass that loaded its connectors before the delete."""
    from auto_ontology.ingestion_service.ingest import (
        run_ingest,
        trigger_delete_ingest,
    )

    trigger_delete_ingest("order_b")
    assert ordering["deleted"].wait(5)

    run_ingest(_Named("order_b"))

    assert ordering["events"] == ["delete order_b"]


def test_a_connection_recreated_after_a_delete_is_ingested_after_it(
    ordering: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    import auto_ontology.ingestion_service.ingest as mod

    monkeypatch.setattr(mod, "invalidate_connectors_cache", lambda: None)
    monkeypatch.setattr(mod, "get_connectors", lambda: [_Named("order_c")])
    monkeypatch.setattr(mod, "replay_rules", lambda _source: None)
    ordering["release_ingest"].set()

    mod.trigger_delete_ingest("order_c")
    mod.trigger_ingest({"database": "order_c"})

    assert ordering["ingested"].wait(5)
    assert ordering["events"] == [
        "delete order_c",
        "ingest order_c start",
        "ingest order_c end",
    ]


def test_a_recreation_does_not_authorise_an_ingest_requested_while_deleted(
    ordering: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The order from review: an ingest runs; the connection is deleted; a
    scheduled pass asks to ingest it from a stale connector list; then the
    connection is re-created. The stale request must still be skipped."""
    import threading

    import auto_ontology.ingestion_service.ingest as mod

    monkeypatch.setattr(mod, "invalidate_connectors_cache", lambda: None)
    monkeypatch.setattr(mod, "get_connectors", lambda: [_Named("order_d")])
    monkeypatch.setattr(mod, "replay_rules", lambda _source: None)

    first = threading.Thread(target=mod.run_ingest, args=(_Named("order_d"),))
    first.start()
    assert ordering["ingest_started"].wait(5)
    mod.trigger_delete_ingest("order_d")
    stale = threading.Thread(target=mod.run_ingest, args=(_Named("order_d"),))
    stale.start()
    # Let the stale request take its ticket before the re-creation does.
    for _ in range(100):
        if mod._turns._next.get("order_d") == 3:
            break
        threading.Event().wait(0.01)
    mod.trigger_ingest({"database": "order_d"})

    ordering["release_ingest"].set()
    first.join(5)
    stale.join(5)
    for _ in range(100):
        if ordering["events"].count("ingest order_d end") == 2:
            break
        threading.Event().wait(0.05)
    assert ordering["events"] == [
        "ingest order_d start",
        "ingest order_d end",
        "delete order_d",
        "ingest order_d start",
        "ingest order_d end",
    ]


def test_a_request_whose_thread_does_not_start_does_not_block_the_queue(
    ordering: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    import auto_ontology.ingestion_service.ingest as mod

    def refuse(self: threading.Thread) -> None:
        raise RuntimeError("can't start new thread")

    with monkeypatch.context() as patched:
        patched.setattr(threading.Thread, "start", refuse)
        with pytest.raises(RuntimeError):
            mod.trigger_delete_ingest("order_e")

    ordering["release_ingest"].set()
    done = threading.Thread(target=mod.run_ingest, args=(_Named("order_e"),))
    done.start()
    done.join(5)
    assert not done.is_alive()
