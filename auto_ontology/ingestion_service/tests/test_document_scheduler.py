# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The document worker: drains the queue, stays alive, and tidies the files.

The queue is a list and the ingest a function. The queue's own rules are in
``dal/tests/test_documents.py``.
"""

from __future__ import annotations

import asyncio
import threading
import time
import uuid
from collections.abc import Mapping
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from auto_ontology.ingestion_service import document_scheduler as mod
from auto_ontology.ingestion_service.document_files import document_path


class _Queue:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.waiting: list[dict[str, Any]] = []
        self.beats = 0
        self.held = True

    def add(self) -> dict[str, Any]:
        document = {"id": str(uuid.uuid4()), "file_type": "txt"}
        self.directory.mkdir(exist_ok=True)
        document_path(document).write_bytes(b"x")
        self.waiting.append(document)
        return document

    def claim(self, *, stale_after_seconds: float) -> dict[str, Any] | None:
        assert stale_after_seconds > mod.HEARTBEAT_INTERVAL.total_seconds()
        return self.waiting.pop(0) if self.waiting else None

    def beat(self, _document: Mapping[str, Any]) -> bool:
        self.beats += 1
        return self.held


@pytest.fixture
def queue(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Queue:
    monkeypatch.setenv("DOCUMENTS_TMP_DIR", str(tmp_path / "uploads"))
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
        scheduler = mod.DocumentScheduler(ingest=ingest, **kw)
        await scheduler._run_once()
        await scheduler.stop()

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
        scheduler = mod.DocumentScheduler(ingest=ingest)
        scheduler.start()
        await asyncio.to_thread(started.wait, 10)
        before = time.monotonic()
        await scheduler.stop()
        took = time.monotonic() - before
        running = scheduler.processing
        release.set()
        return running, took

    running, took = asyncio.run(scenario())

    assert running
    assert took < 5


def test_an_upload_during_a_pass_is_taken(queue: _Queue) -> None:
    async def scenario() -> list[str]:
        done: list[str] = []

        def ingest(document: dict[str, Any], _path: Path) -> dict[str, Any]:
            done.append(document["id"])
            return document

        scheduler = mod.DocumentScheduler(ingest=ingest)
        scheduler.start()
        await scheduler.wait_first_pass()
        added = queue.add()
        scheduler.trigger()
        for _ in range(500):
            if done:
                break
            await asyncio.sleep(0.01)
        await scheduler.stop()
        assert done == [added["id"]]
        return done

    assert asyncio.run(scenario())
