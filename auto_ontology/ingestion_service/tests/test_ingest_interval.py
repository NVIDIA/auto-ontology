# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for INGEST_INTERVAL_HOURS env var reading in DataScheduler."""

from __future__ import annotations

from datetime import timedelta

import pytest

from auto_ontology.ingestion_service.data_scheduler import (
    DEFAULT_INGEST_INTERVAL_HOURS,
    MAX_INGEST_INTERVAL_HOURS,
    DataScheduler,
    _ingest_interval,
)


class TestIngestInterval:
    def test_default_when_unset(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("INGEST_INTERVAL_HOURS", raising=False)
        result = _ingest_interval()
        assert result == timedelta(hours=24)

    def test_default_when_empty(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("INGEST_INTERVAL_HOURS", "")
        result = _ingest_interval()
        assert result == timedelta(hours=24)

    def test_default_when_whitespace(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("INGEST_INTERVAL_HOURS", "   ")
        result = _ingest_interval()
        assert result == timedelta(hours=24)

    def test_custom_value(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("INGEST_INTERVAL_HOURS", "6")
        result = _ingest_interval()
        assert result == timedelta(hours=6)

    @pytest.mark.parametrize(
        "raw",
        ["0.5", "6.0", "1e3", "+6", "1_0", "٦", "6h", "not-a-number", "inf", "nan"],
    )
    def test_non_integer_falls_back_to_default(
        self, monkeypatch: pytest.MonkeyPatch, raw: str
    ) -> None:
        monkeypatch.setenv("INGEST_INTERVAL_HOURS", raw)
        assert _ingest_interval() == timedelta(hours=DEFAULT_INGEST_INTERVAL_HOURS)

    def test_surrounding_whitespace_is_ignored(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("INGEST_INTERVAL_HOURS", " 12 ")
        assert _ingest_interval() == timedelta(hours=12)

    @pytest.mark.parametrize("raw", [str(MAX_INGEST_INTERVAL_HOURS + 1), "9" * 30])
    def test_above_maximum_falls_back_to_default(
        self, monkeypatch: pytest.MonkeyPatch, raw: str
    ) -> None:
        monkeypatch.setenv("INGEST_INTERVAL_HOURS", raw)
        assert _ingest_interval() == timedelta(hours=DEFAULT_INGEST_INTERVAL_HOURS)

    def test_maximum_is_accepted(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("INGEST_INTERVAL_HOURS", str(MAX_INGEST_INTERVAL_HOURS))
        assert _ingest_interval() == timedelta(hours=MAX_INGEST_INTERVAL_HOURS)

    def test_zero_falls_back_to_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("INGEST_INTERVAL_HOURS", "0")
        result = _ingest_interval()
        assert result == timedelta(hours=DEFAULT_INGEST_INTERVAL_HOURS)

    def test_negative_falls_back_to_default(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("INGEST_INTERVAL_HOURS", "-1")
        result = _ingest_interval()
        assert result == timedelta(hours=DEFAULT_INGEST_INTERVAL_HOURS)


class TestDataSchedulerConstruction:
    def test_default_interval(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("INGEST_INTERVAL_HOURS", raising=False)
        scheduler = DataScheduler()
        assert scheduler._interval == timedelta(hours=24)

    def test_env_interval(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("INGEST_INTERVAL_HOURS", "12")
        scheduler = DataScheduler()
        assert scheduler._interval == timedelta(hours=12)

    def test_explicit_interval_overrides_env(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("INGEST_INTERVAL_HOURS", "6")
        scheduler = DataScheduler(interval=timedelta(hours=48))
        assert scheduler._interval == timedelta(hours=48)
