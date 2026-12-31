# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The document worker: drains the queue, stays alive, and tidies the files.

The queue is a list and the ingest a function. The queue's own rules are in
``dal/tests/test_documents.py``.
"""

from __future__ import annotations

import asyncio
import functools
import threading
import time
import uuid
from collections.abc import Callable, Collection, Mapping
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from auto_ontology.documents.model import FileType
from auto_ontology.ingestion_service import document_worker as mod
from auto_ontology.ingestion_service.document_files import document_path


class _Queue:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.waiting: list[dict[str, Any]] = []
        self.beats = 0
        self.held = True
        #: How often a worker found nothing left, and so went to sleep.
        self.found_empty = 0

    def add(self, file_type: str = "txt") -> dict[str, Any]:
        document = {"id": str(uuid.uuid4()), "file_type": file_type}
        self.directory.mkdir(exist_ok=True)
        document_path(document).write_bytes(b"x")
        self.waiting.append(document)
        return document

    def claim(
        self, *, stale_after_seconds: float, file_types: Collection[str] | None
    ) -> dict[str, Any] | None:
        assert stale_after_seconds > mod.HEARTBEAT_INTERVAL.total_seconds()
        for document in self.waiting:
            if file_types is None or document["file_type"] in file_types:
                self.waiting.remove(document)
                return document
        self.found_empty += 1
        return None

    def beat(self, _document: Mapping[str, Any]) -> bool:
        self.beats += 1
        return self.held


@pytest.fixture
def queue(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Queue:
    monkeypatch.setenv("DOCUMENTS_PROCESSING_DIR", str(tmp_path / "uploads"))
    fake = _Queue(tmp_path / "uploads")
    monkeypatch.setattr(mod.dal, "claim_next_document", fake.claim)
    monkeypatch.setattr(mod.dal, "heartbeat_document", fake.beat)
    monkeypatch.setattr(
        mod.dal,
        "processing_document_ids",
        lambda: {document["id"] for document in fake.waiting},
    )
    return fake


def _run(ingest: mod.Ingest, **kw: Any) -> None:
    async def once() -> None:
        worker = mod.DocumentWorker(ingest=ingest, **kw)
        await worker._drain()
        await worker.stop()

    asyncio.run(once())


@pytest.mark.parametrize("status", ["ready", "failed"])
def test_a_pass_ends_everything_waiting_and_deletes_the_files(
    queue: _Queue, status: str
) -> None:
    documents = [queue.add(), queue.add()]
    seen: list[tuple[str, bool]] = []

    def ingest(document: dict[str, Any], path: Path) -> dict[str, Any]:
        seen.append((document["id"], path.exists()))
        return {**document, "status": status}

    _run(ingest)

    assert seen == [(document["id"], True) for document in documents]
    assert list(queue.directory.iterdir()) == []


def test_an_attempt_that_lost_the_document_leaves_the_file(queue: _Queue) -> None:
    document = queue.add()

    _run(lambda _document, _path: None)

    assert document_path(document).exists()


def test_an_outcome_that_was_not_stored_keeps_the_file_and_the_pass(
    queue: _Queue,
) -> None:
    lost, fine = queue.add(), queue.add()

    def ingest(document: dict[str, Any], _path: Path) -> dict[str, Any]:
        if document is lost:
            raise ConnectionError("no database")
        return document

    _run(ingest)

    assert document_path(lost).exists()
    assert not document_path(fine).exists()


def test_a_missing_file_is_left_to_the_ingest_to_report(queue: _Queue) -> None:
    document_path(queue.add()).unlink()
    seen: list[bool] = []

    def ingest(document: dict[str, Any], path: Path) -> dict[str, Any]:
        seen.append(path.exists())
        return document

    _run(ingest)

    assert seen == [False]


def test_a_long_document_keeps_its_claim(queue: _Queue) -> None:
    queue.add()

    def ingest(document: dict[str, Any], _path: Path) -> dict[str, Any]:
        while queue.beats < 3:
            time.sleep(0.005)
        return document

    _run(ingest, heartbeat=timedelta(milliseconds=5))

    assert queue.beats >= 3


def test_a_document_taken_away_gets_no_more_heartbeats(queue: _Queue) -> None:
    queue.add()
    queue.held = False

    def ingest(_document: dict[str, Any], _path: Path) -> None:
        time.sleep(0.1)

    _run(ingest, heartbeat=timedelta(milliseconds=5))

    assert queue.beats == 1


def test_a_missed_heartbeat_does_not_end_the_document(
    queue: _Queue, monkeypatch: pytest.MonkeyPatch
) -> None:
    document = queue.add()
    beats: list[int] = []

    def beat(_document: Mapping[str, Any]) -> bool:
        beats.append(1)
        raise ConnectionError("no database")

    monkeypatch.setattr(mod.dal, "heartbeat_document", beat)

    def ingest(row: dict[str, Any], _path: Path) -> dict[str, Any]:
        while len(beats) < 2:
            time.sleep(0.005)
        return row

    _run(ingest, heartbeat=timedelta(milliseconds=5))

    assert not document_path(document).exists()


def test_a_pass_starts_by_removing_strays(queue: _Queue) -> None:
    waiting = queue.add()
    stray = queue.directory / f"{uuid.uuid4()}.pdf"
    stray.write_bytes(b"x")
    seen: list[bool] = []

    def ingest(document: dict[str, Any], path: Path) -> dict[str, Any]:
        seen.extend((path == document_path(waiting), path.exists(), stray.exists()))
        return document

    _run(ingest)

    assert seen == [True, True, False]


def test_a_sweep_that_fails_does_not_stop_the_documents(
    queue: _Queue, monkeypatch: pytest.MonkeyPatch
) -> None:
    document = queue.add()

    def broken() -> int:
        raise PermissionError("not our directory")

    monkeypatch.setattr(mod, "remove_stray_files", broken)

    _run(lambda row, _path: row)

    assert not document_path(document).exists()


def test_stopping_does_not_wait_for_the_document(queue: _Queue) -> None:
    queue.add()
    started, release = threading.Event(), threading.Event()

    def ingest(document: dict[str, Any], _path: Path) -> dict[str, Any]:
        started.set()
        release.wait(10)
        return document

    async def scenario() -> tuple[bool, float]:
        worker = mod.DocumentWorker(ingest=ingest)
        worker.start()
        await asyncio.to_thread(started.wait, 10)
        before = time.monotonic()
        await worker.stop()
        took = time.monotonic() - before
        running = worker.processing
        release.set()
        return running, took

    running, took = asyncio.run(scenario())

    assert running
    assert took < 5


async def _until(condition: Callable[[], bool]) -> None:
    async with asyncio.timeout(10):
        while not condition():
            await asyncio.sleep(0.005)


@pytest.mark.parametrize("woken", [True, False])
def test_a_sleeping_worker_takes_a_document(queue: _Queue, woken: bool) -> None:
    """At once when an upload wakes it, else when it next looks for lost ones."""
    done: list[str] = []

    def ingest(document: dict[str, Any], _path: Path) -> dict[str, Any]:
        done.append(document["id"])
        return document

    async def scenario() -> None:
        recovery = timedelta(hours=1) if woken else timedelta(milliseconds=20)
        worker = mod.DocumentWorker(ingest=ingest, recovery=recovery)
        worker.start()
        await _until(lambda: queue.found_empty > 0)
        added = queue.add()
        if woken:
            worker.wake()
        await _until(lambda: bool(done))
        await worker.stop()
        assert done == [added["id"]]

    asyncio.run(scenario())


def test_a_queue_that_cannot_be_read_is_tried_again(
    queue: _Queue, monkeypatch: pytest.MonkeyPatch
) -> None:
    document = queue.add()
    failures = iter([ConnectionError("no database")])

    def claim(**kw: Any) -> dict[str, Any] | None:
        for error in failures:
            raise error
        return queue.claim(**kw)

    monkeypatch.setattr(mod.dal, "claim_next_document", claim)

    async def scenario() -> None:
        worker = mod.DocumentWorker(
            ingest=lambda row, _path: row, recovery=timedelta(milliseconds=5)
        )
        worker.start()
        await _until(lambda: not document_path(document).exists())
        await worker.stop()

    asyncio.run(scenario())


def test_a_pdf_that_waits_does_not_hold_up_other_files(
    queue: _Queue, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = threading.Event()
    done: list[str] = []

    def ingest(document: dict[str, Any], _path: Path) -> dict[str, Any]:
        if document["file_type"] == "pdf":
            release.wait(10)
        done.append(document["file_type"])
        return document

    monkeypatch.setattr(
        mod,
        "DocumentWorker",
        functools.partial(mod.DocumentWorker, ingest=ingest),
    )
    queue.add("pdf")
    others = [str(file_type) for file_type in FileType if file_type is not FileType.PDF]

    async def scenario() -> None:
        workers = mod.document_workers()
        for worker in workers:
            worker.start()
        for file_type in others:
            queue.add(file_type)
        for worker in workers:
            worker.wake()
        await _until(lambda: len(done) == len(others))
        release.set()
        await _until(lambda: len(done) == len(others) + 1)
        for worker in workers:
            await worker.stop()

    try:
        asyncio.run(scenario())
    finally:
        release.set()

    assert done == [*others, "pdf"]
