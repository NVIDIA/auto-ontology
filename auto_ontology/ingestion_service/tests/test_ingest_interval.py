# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``INGEST_INTERVAL_HOURS`` sets the ingest cadence.

``.env.example`` documents the variable; the scheduler has to read it, and a
bad value has to fall back to the 24h default rather than stop the service.
"""

from __future__ import annotations

import asyncio
import itertools
import logging
from datetime import datetime, timedelta, timezone

import pytest

from auto_ontology.ingestion_service.data_scheduler import (
    DEFAULT_INGEST_INTERVAL,
    INGEST_INTERVAL_ENV,
    DataScheduler,
    resolve_ingest_interval,
)
from auto_ontology.ingestion_service.scheduler import IntervalScheduler


def test_unset_means_24h(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(INGEST_INTERVAL_ENV, raising=False)
    assert resolve_ingest_interval() == timedelta(hours=24)
    assert DataScheduler()._interval == DEFAULT_INGEST_INTERVAL


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("6", timedelta(hours=6)),
        ("0.5", timedelta(minutes=30)),
        (" 12 ", timedelta(hours=12)),
        ("1e-9", timedelta(microseconds=4)),
    ],
)
def test_positive_hours_are_honoured(
    monkeypatch: pytest.MonkeyPatch, raw: str, expected: timedelta
) -> None:
    monkeypatch.setenv(INGEST_INTERVAL_ENV, raw)
    assert resolve_ingest_interval() == expected
    assert DataScheduler()._interval == expected


@pytest.mark.parametrize(
    "raw", ["0", "-3", "daily", "nan", "inf", "1e-12", "1e11", "1e8"]
)
def test_invalid_value_warns_and_defaults(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, raw: str
) -> None:
    monkeypatch.setenv(INGEST_INTERVAL_ENV, raw)
    with caplog.at_level(logging.WARNING):
        assert resolve_ingest_interval() == DEFAULT_INGEST_INTERVAL
        assert DataScheduler()._interval == DEFAULT_INGEST_INTERVAL
    assert INGEST_INTERVAL_ENV in caplog.text


# timedelta(0) is falsy: an explicit argument must win on presence, not truthiness.
@pytest.mark.parametrize("interval", [timedelta(hours=1), timedelta(0)])
def test_explicit_interval_wins_over_env(
    monkeypatch: pytest.MonkeyPatch, interval: timedelta
) -> None:
    monkeypatch.setenv(INGEST_INTERVAL_ENV, "6")
    assert DataScheduler(interval)._interval == interval


@pytest.mark.parametrize("triggered", [False, True])
def test_expired_wait_yields_to_other_tasks(triggered: bool) -> None:
    async def scenario() -> None:
        scheduler = IntervalScheduler(timedelta(microseconds=4))
        if triggered:
            scheduler.trigger()
        peer_ran = asyncio.Event()
        loop = asyncio.get_running_loop()
        loop.call_soon(peer_ran.set)

        await scheduler._wait_for_next(loop.time() - 1)

        assert peer_ran.is_set()

    asyncio.run(scenario())


@pytest.mark.parametrize("lookup_fails", [False, True])
def test_tiny_interval_passes_do_not_starve_controls(
    monkeypatch: pytest.MonkeyPatch, lookup_fails: bool
) -> None:
    from auto_ontology.ingestion_service import data_scheduler as mod

    monkeypatch.setenv(INGEST_INTERVAL_ENV, "1e-9")

    async def scenario() -> None:
        scheduler = DataScheduler()
        calls = 0
        observed: list[int] = []

        loop = asyncio.get_running_loop()

        def connectors(*, fresh: bool = False) -> list[object]:
            nonlocal calls
            calls += 1
            # Bound even a broken, non-cooperative loop, so the regression
            # fails rather than hanging the test process.
            if calls == 3:
                loop.call_soon_threadsafe(scheduler._stop.set)
            if lookup_fails:
                raise RuntimeError("connector lookup failed")
            return []

        monkeypatch.setattr(mod, "get_connectors", connectors)
        # Every 4us deadline has deterministically expired by its first check.
        # Keep the fake clock scoped to this loop, including its shutdown.
        with monkeypatch.context() as clock_patch:
            ticks = itertools.count()
            clock_patch.setattr(loop, "time", lambda: float(next(ticks)))
            assert scheduler.start()
            loop.call_soon(lambda: observed.append(calls))
            assert scheduler._task is not None
            await scheduler._task

        assert scheduler._interval == timedelta(microseconds=4)
        assert len(observed) == 1 and observed[0] < 3
        assert calls == 3

    asyncio.run(scenario())


def test_interval_remains_live_when_startup_crosses_datetime_boundary(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from auto_ontology.ingestion_service import data_scheduler as data_mod
    from auto_ontology.ingestion_service import scheduler as scheduler_mod

    maximum = datetime.max.replace(tzinfo=timezone.utc)
    now = maximum - timedelta(hours=2)

    class Clock(datetime):
        @classmethod
        def now(cls, tz: object = None) -> datetime:
            return now

    monkeypatch.setenv(INGEST_INTERVAL_ENV, "1")
    monkeypatch.setattr(data_mod, "datetime", Clock)
    monkeypatch.setattr(scheduler_mod, "datetime", Clock)

    async def scenario() -> None:
        scheduler = DataScheduler()
        loop = asyncio.get_running_loop()
        calls = 0
        second_pass = asyncio.Event()

        def connectors(*, fresh: bool = False) -> list[object]:
            nonlocal now, calls
            calls += 1
            now = maximum - timedelta(minutes=30)
            if calls == 2:
                loop.call_soon_threadsafe(second_pass.set)
            return []

        monkeypatch.setattr(data_mod, "get_connectors", connectors)
        assert scheduler._interval == timedelta(hours=1)
        assert scheduler.start()
        await scheduler.wait_first_pass()
        # Let the wait enter its normal, non-expired monotonic timer.
        await asyncio.sleep(0)
        assert scheduler._task is not None
        assert not scheduler._task.done()
        assert calls == 1
        assert "beyond datetime range" in caplog.text
        assert not scheduler.start()

        # The live task must still service an on-demand pass and stop cleanly;
        # a clipped datetime deadline must not run an extra automatic pass.
        scheduler.trigger()
        await asyncio.wait_for(second_pass.wait(), timeout=1)
        await scheduler.stop()
        assert calls == 2
        assert scheduler._task.exception() is None

    with caplog.at_level(logging.INFO):
        asyncio.run(scenario(), debug=True)
