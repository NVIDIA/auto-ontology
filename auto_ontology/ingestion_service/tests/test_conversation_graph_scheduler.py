# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The conversation graph worker: a few builds at a time, each recorded.

The queue is replaced by a list and the build by a function, so what is
pinned is the worker's part -- that a pass drains what is waiting in order,
that builds overlap up to the limit under one bound on model calls, that a
failed build is recorded and does not stop the rest, and that a long build
keeps its claim alive. The queue's own rules are in
``dal/tests/test_conversation_uploads.py``.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auto_ontology.ingestion_service import conversation_graph_scheduler as mod
from auto_ontology.ingestion_service.router import router


class _Queue:
    """The DAL calls the worker makes, against a list of waiting uploads."""

    def __init__(self, *conversations: str) -> None:
        self.waiting = [
            {"id": f"u{i}", "database_name": "scope", "conversation_id": c}
            for i, c in enumerate(conversations)
        ]
        self.events: list[tuple[str, str]] = []
        self.errors: dict[str, str] = {}

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        dal = mod.uploads_dal
        monkeypatch.setattr(dal, "claim_next_build", self.claim)
        monkeypatch.setattr(dal, "heartbeat_build", self.beat)
        monkeypatch.setattr(dal, "finish_build", self.finish)
        monkeypatch.setattr(dal, "fail_build", self.fail)

    def claim(self) -> dict[str, Any] | None:
        if not self.waiting:
            return None
        upload = self.waiting.pop(0)
        self.events.append(("claim", upload["conversation_id"]))
        return upload

    def beat(self, upload: Mapping[str, Any]) -> bool:
        self.events.append(("beat", upload["conversation_id"]))
        return True

    def finish(self, upload: Mapping[str, Any]) -> dict[str, Any]:
        self.events.append(("ready", upload["conversation_id"]))
        return {**upload, "status": "ready"}

    def fail(self, upload: Mapping[str, Any], *, error: str) -> dict[str, Any]:
        self.events.append(("failed", upload["conversation_id"]))
        self.errors[upload["conversation_id"]] = error
        return {**upload, "status": "failed", "error": error}


def _run(scheduler: mod.ConversationGraphScheduler) -> None:
    asyncio.run(scheduler._run_once())


def test_a_pass_builds_everything_waiting_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queue = _Queue("c1", "c2")
    queue.install(monkeypatch)
    built: list[str] = []

    _run(
        mod.ConversationGraphScheduler(
            build=lambda u: built.append(u["conversation_id"]), builds=1
        )
    )

    assert built == ["c1", "c2"]
    assert queue.events == [
        ("claim", "c1"),
        ("ready", "c1"),
        ("claim", "c2"),
        ("ready", "c2"),
    ]


@pytest.mark.parametrize("builds", [1, 2, 3])
def test_builds_overlap_up_to_the_limit(
    monkeypatch: pytest.MonkeyPatch, builds: int
) -> None:
    _Queue("c1", "c2", "c3", "c4", "c5").install(monkeypatch)
    running = 0
    most = 0
    lock = threading.Lock()

    def build(_upload: Mapping[str, Any]) -> None:
        nonlocal running, most
        with lock:
            running += 1
            most = max(most, running)
        time.sleep(0.05)
        with lock:
            running -= 1

    _run(mod.ConversationGraphScheduler(build=build, builds=builds))

    assert most == builds


def test_every_upload_is_built_once_across_lanes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queue = _Queue("c1", "c2", "c3", "c4", "c5")
    queue.install(monkeypatch)

    _run(mod.ConversationGraphScheduler(build=lambda _u: time.sleep(0.01), builds=3))

    ready = sorted(c for event, c in queue.events if event == "ready")
    assert ready == ["c1", "c2", "c3", "c4", "c5"]


def test_builds_share_one_bound_on_model_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology.utils import llm_invoke

    _Queue("c1", "c2").install(monkeypatch)
    seen: list[object] = []

    def build(_upload: Mapping[str, Any]) -> None:
        seen.append(llm_invoke._INFLIGHT)

    before = llm_invoke._INFLIGHT
    _run(mod.ConversationGraphScheduler(build=build, builds=2, max_inflight=4))

    assert len(seen) == 2
    # One semaphore for the whole pass, not one per build.
    assert seen[0] is seen[1] is not None
    assert seen[0]._initial_value == 4  # type: ignore[attr-defined]
    assert llm_invoke._INFLIGHT is before


def test_a_failed_build_is_recorded_and_the_rest_still_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queue = _Queue("bad", "good")
    queue.install(monkeypatch)

    def build(upload: Mapping[str, Any]) -> None:
        if upload["conversation_id"] == "bad":
            raise RuntimeError("429 Too Many Requests " + "x" * 1000)

    _run(mod.ConversationGraphScheduler(build=build))

    assert ("failed", "bad") in queue.events
    assert ("ready", "good") in queue.events
    assert queue.errors["bad"].startswith("429 Too Many Requests")
    assert len(queue.errors["bad"]) == 500


def test_a_long_build_keeps_its_claim_alive(monkeypatch: pytest.MonkeyPatch) -> None:
    queue = _Queue("c1")
    queue.install(monkeypatch)

    _run(
        mod.ConversationGraphScheduler(
            heartbeat=timedelta(milliseconds=5), build=lambda _u: time.sleep(0.05)
        )
    )

    beats = [event for event in queue.events if event[0] == "beat"]
    assert len(beats) >= 2
    assert queue.events[-1] == ("ready", "c1")


def test_a_full_default_thread_pool_does_not_hold_up_a_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The other schedulers' ``to_thread`` work cannot starve a heartbeat."""
    queue = _Queue("c1")
    queue.install(monkeypatch)
    scheduler = mod.ConversationGraphScheduler(
        heartbeat=timedelta(milliseconds=5), build=lambda _u: time.sleep(0.05)
    )

    async def with_the_default_pool_full() -> None:
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        release = threading.Event()
        occupied = loop.run_in_executor(None, release.wait)
        try:
            await asyncio.wait_for(scheduler._run_once(), timeout=5)
        finally:
            release.set()
            await occupied

    asyncio.run(with_the_default_pool_full())

    assert len([event for event in queue.events if event[0] == "beat"]) >= 2
    assert queue.events[-1] == ("ready", "c1")


def test_heartbeats_are_not_held_up_by_outcomes_waiting_on_a_reset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two outcome writes blocked on a scope reset leave the third build its beats."""
    queue = _Queue("c3", "c1", "c2")
    queue.install(monkeypatch)
    release = threading.Event()
    waiting = threading.Semaphore(0)
    finish = queue.finish

    def finish_after_the_reset(upload: Mapping[str, Any]) -> dict[str, Any]:
        if upload["conversation_id"] != "c3":
            waiting.release()
            assert release.wait(5)
        return finish(upload)

    monkeypatch.setattr(mod.uploads_dal, "finish_build", finish_after_the_reset)

    def build(upload: Mapping[str, Any]) -> None:
        if upload["conversation_id"] != "c3":
            return
        # Both outcome writes hold a store thread before any beat is counted,
        # so a beat sharing their pool could not run.
        for _ in range(2):
            assert waiting.acquire(timeout=5), "an outcome write never blocked"
        beats = queue.events.count(("beat", "c3"))
        deadline = time.monotonic() + 5
        while queue.events.count(("beat", "c3")) < beats + 2:
            assert time.monotonic() < deadline, "c3's heartbeat waited behind them"
            time.sleep(0.005)
        release.set()

    _run(
        mod.ConversationGraphScheduler(
            heartbeat=timedelta(milliseconds=5), build=build, builds=3
        )
    )

    assert sorted(c for event, c in queue.events if event == "ready") == [
        "c1",
        "c2",
        "c3",
    ]


def test_a_build_whose_outcome_was_refused_is_not_counted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queue = _Queue("c1")
    queue.install(monkeypatch)
    monkeypatch.setattr(mod.uploads_dal, "finish_build", lambda _upload: None)
    scheduler = mod.ConversationGraphScheduler(build=lambda _u: None)

    assert asyncio.run(scheduler._build_one(queue.claim())) is False


def test_a_build_that_lost_its_claim_records_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queue = _Queue("c1")
    queue.install(monkeypatch)

    def build(_upload: Mapping[str, Any]) -> None:
        raise mod.uploads_dal.BuildSupersededError("taken over")

    _run(mod.ConversationGraphScheduler(build=build))

    assert queue.events == [("claim", "c1")]


@pytest.mark.parametrize(("raw", "builds"), [("5", 5), ("three", 3), ("", 3)])
def test_the_number_of_builds_is_read_without_failing(
    monkeypatch: pytest.MonkeyPatch, raw: str, builds: int
) -> None:
    monkeypatch.setenv("CONVERSATION_GRAPH_BUILDS", raw)

    assert mod._graph_builds() == builds


def test_a_missed_heartbeat_does_not_fail_the_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queue = _Queue("c1")
    queue.install(monkeypatch)

    def flaky(_upload: Mapping[str, Any]) -> bool:
        raise ConnectionError("store blip")

    monkeypatch.setattr(mod.uploads_dal, "heartbeat_build", flaky)

    _run(
        mod.ConversationGraphScheduler(
            heartbeat=timedelta(milliseconds=5), build=lambda _u: time.sleep(0.03)
        )
    )

    assert queue.events[-1] == ("ready", "c1")


def test_a_build_taken_over_stops_its_heartbeat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queue = _Queue("c1")
    queue.install(monkeypatch)
    beats: list[None] = []

    def lost(_upload: Mapping[str, Any]) -> bool:
        beats.append(None)
        return False

    monkeypatch.setattr(mod.uploads_dal, "heartbeat_build", lost)

    _run(
        mod.ConversationGraphScheduler(
            heartbeat=timedelta(milliseconds=5), build=lambda _u: time.sleep(0.05)
        )
    )

    assert len(beats) == 1
    # Finished, but not its outcome to record: the row is another attempt's.
    assert queue.events == [("claim", "c1")]


def test_an_outcome_the_store_refuses_once_is_written_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queue = _Queue("c1")
    queue.install(monkeypatch)
    calls: list[str] = []

    def flaky(upload: Mapping[str, Any]) -> dict[str, Any]:
        calls.append(upload["conversation_id"])
        if len(calls) == 1:
            raise ConnectionError("store blip")
        return queue.finish(upload)

    monkeypatch.setattr(mod.uploads_dal, "finish_build", flaky)

    _run(mod.ConversationGraphScheduler(build=lambda _u: None))

    assert calls == ["c1", "c1"]
    assert queue.events[-1] == ("ready", "c1")


def test_an_outcome_that_cannot_be_written_does_not_end_the_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queue = _Queue("c1", "c2")
    queue.install(monkeypatch)

    def down(upload: Mapping[str, Any]) -> dict[str, Any]:
        if upload["conversation_id"] == "c1":
            raise ConnectionError("store down")
        return queue.finish(upload)

    monkeypatch.setattr(mod.uploads_dal, "finish_build", down)

    _run(mod.ConversationGraphScheduler(build=lambda _u: None, builds=1))

    assert queue.events[-1] == ("ready", "c2")


def test_a_failed_claim_ends_only_its_lane(monkeypatch: pytest.MonkeyPatch) -> None:
    queue = _Queue("c1", "c2")
    queue.install(monkeypatch)
    claim = queue.claim
    failed: list[None] = []

    def flaky() -> dict[str, Any] | None:
        if not failed and queue.events:
            failed.append(None)
            raise ConnectionError("store blip")
        return claim()

    monkeypatch.setattr(mod.uploads_dal, "claim_next_build", flaky)

    _run(mod.ConversationGraphScheduler(build=lambda _u: time.sleep(0.02), builds=2))

    assert failed
    assert sorted(c for event, c in queue.events if event == "ready") == ["c1", "c2"]


def test_an_upload_queued_during_a_build_starts_in_an_idle_lane(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queue = _Queue("c1")
    queue.install(monkeypatch)
    second_started = threading.Event()

    def build(upload: Mapping[str, Any]) -> None:
        if upload["conversation_id"] == "c1":
            assert second_started.wait(5), "c2 waited for c1 to end"
        else:
            second_started.set()

    async def scenario() -> None:
        scheduler = mod.ConversationGraphScheduler(build=build, builds=2)
        run = asyncio.create_task(scheduler._run_once())
        while ("claim", "c1") not in queue.events:
            await asyncio.sleep(0.01)
        queue.waiting.append(
            {"id": "u1", "database_name": "scope", "conversation_id": "c2"}
        )
        scheduler.trigger()
        await asyncio.wait_for(run, 10)

    asyncio.run(scenario())

    # c1 ends as soon as c2 has started, so which outcome is written first is
    # a race; that c2 did not wait for c1 is asserted inside the build.
    assert sorted(e for e in queue.events if e[0] != "claim") == [
        ("ready", "c1"),
        ("ready", "c2"),
    ]


def test_an_empty_queue_builds_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    queue = _Queue()
    queue.install(monkeypatch)

    _run(mod.ConversationGraphScheduler(build=lambda _u: pytest.fail("built")))

    assert queue.events == []


def test_stopping_does_not_wait_for_a_build_in_flight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _Queue("c1").install(monkeypatch)
    building = threading.Event()
    release = threading.Event()
    done = threading.Event()

    def build(_upload: Any) -> None:
        building.set()
        release.wait(5)
        done.set()

    scheduler = mod.ConversationGraphScheduler(
        heartbeat=timedelta(seconds=30), build=build
    )

    async def scenario() -> tuple[float, int]:
        scheduler.start()
        assert await asyncio.to_thread(building.wait, 5)
        started = time.monotonic()
        try:
            await scheduler.stop()
            return time.monotonic() - started, scheduler.builds_running
        finally:
            # The loop's executor is joined on exit; let the build end first.
            release.set()

    elapsed, abandoned = asyncio.run(scenario())
    assert elapsed < 1
    assert abandoned == 1
    assert done.wait(5)
    assert scheduler.builds_running == 0


class _FakeScheduler:
    def __init__(self, *, started: bool) -> None:
        self._started = started
        self.events: list[str] = []

    def start(self) -> bool:
        self.events.append("start")
        return not self._started

    def trigger(self) -> None:
        self.events.append("trigger")


@pytest.mark.parametrize(
    ("started", "events"), [(False, ["start"]), (True, ["start", "trigger"])]
)
def test_the_build_route_starts_or_nudges_the_worker(
    started: bool, events: list[str]
) -> None:
    app = FastAPI()
    app.include_router(router)
    app.state.conversation_graph_scheduler = scheduler = _FakeScheduler(started=started)

    response = TestClient(app).post("/conversations/graph/build")

    assert response.status_code == 202
    assert scheduler.events == events


@pytest.mark.parametrize(
    ("graph_built_at", "reuse"),
    [(None, True), (datetime(2026, 12, 1, tzinfo=timezone.utc), False)],
)
def test_only_a_graph_not_built_since_its_upload_reuses_notes(
    monkeypatch: pytest.MonkeyPatch, graph_built_at: datetime | None, reuse: bool
) -> None:
    """One that was is being built again because someone asked for it."""
    from auto_ontology.conversations.semantic import pipeline

    asked: dict[str, Any] = {}

    def populate(**kwargs: Any) -> pipeline.GraphResult:
        asked.update(kwargs)
        return pipeline.GraphResult("c1", 0, 0, 0, 0, 0, 0, 0, 0, 0.0)

    monkeypatch.setattr(pipeline, "populate_conversation_graph", populate)

    mod.build_graph(
        {
            "database_name": "scope",
            "conversation_id": "c1",
            "graph_built_at": graph_built_at,
        }
    )

    assert asked["reuse_notes"] is reuse


@pytest.mark.parametrize(
    ("index_failed", "raises"), [((), False), (("path vectors",), True)]
)
def test_a_graph_whose_vectors_were_not_written_is_a_failed_build(
    monkeypatch: pytest.MonkeyPatch, index_failed: tuple[str, ...], raises: bool
) -> None:
    from auto_ontology.conversations.semantic import pipeline

    result = pipeline.GraphResult(
        conversation_id="c1",
        nodes=3,
        things=1,
        statements=2,
        knowledge_edges=1,
        derived_edges=0,
        semantic_edges=0,
        vectors=3,
        paths=0,
        seconds=1.0,
        index_failed=index_failed,
    )
    monkeypatch.setattr(pipeline, "populate_conversation_graph", lambda **_: result)
    upload = {"database_name": "scope", "conversation_id": "c1"}

    if raises:
        with pytest.raises(mod.GraphNotIndexedError, match="path vectors"):
            mod.build_graph(upload)
    else:
        mod.build_graph(upload)
