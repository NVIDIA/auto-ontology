# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ingests and deletes of one database run one at a time, in request order."""

from __future__ import annotations

import threading
from typing import Any

import pytest

from auto_ontology.ingestion_service import ingest as mod


class _Named:
    def __init__(self, database_name: str) -> None:
        self.database_name = database_name


@pytest.fixture
def ordering(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Replace the ingest and the delete with steps that record their order."""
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
    ingest = threading.Thread(target=mod.run_ingest, args=(_Named("order_a"),))
    ingest.start()
    assert ordering["ingest_started"].wait(5)

    mod.trigger_delete_ingest("order_a")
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
    mod.trigger_delete_ingest("order_b")
    assert ordering["deleted"].wait(5)

    mod.run_ingest(_Named("order_b"))

    assert ordering["events"] == ["delete order_b"]


def test_a_connection_recreated_after_a_delete_is_ingested_after_it(
    ordering: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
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
