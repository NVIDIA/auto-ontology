# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Delete-cleanup retry and reset-mode routing.

A transient failure in the successor check must not lose the cleanup
forever: the trigger thread retries with bounded backoff. A proven
successor stands down terminally. The documented /ingest/delete
endpoint is an operator reset by default; delete-cleanup is explicit.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from auto_ontology.dal.reset import (
    ResetMode,
    ResetResult,
    ResetVectorsPendingError,
)
from auto_ontology.ingestion_service import ingest as mod
from auto_ontology.ingestion_service import router


def test_delete_cleanup_retries_transient_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str | None, Any]] = []
    sleeps: list[float] = []

    def flaky(database_name: str | None, mode: Any = None) -> Any:
        calls.append((database_name, mode))
        if len(calls) < 3:
            raise ConnectionError("vault unreachable")
        return SimpleNamespace(status="deleted")

    monkeypatch.setattr(mod, "delete_all_data", flaky)

    result = mod._run_delete_ingest(
        "catalog",
        ResetMode.DELETE_CLEANUP,
        attempts=3,
        sleep=sleeps.append,
    )

    assert result.status == "deleted"
    assert calls == [("catalog", ResetMode.DELETE_CLEANUP)] * 3
    assert len(sleeps) == 2


def test_delete_cleanup_retry_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"n": 0}

    def always_fails(database_name: str | None, mode: Any = None) -> Any:
        calls["n"] += 1
        raise ConnectionError("vault unreachable")

    monkeypatch.setattr(mod, "delete_all_data", always_fails)

    with pytest.raises(ConnectionError, match="vault unreachable"):
        mod._run_delete_ingest(
            "catalog",
            ResetMode.DELETE_CLEANUP,
            attempts=3,
            sleep=lambda _: None,
        )
    assert calls["n"] == 3


def test_successor_stand_down_is_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"n": 0}

    def stands_down(database_name: str | None, mode: Any = None) -> Any:
        calls["n"] += 1
        return SimpleNamespace(status="skipped_successor")

    monkeypatch.setattr(mod, "delete_all_data", stands_down)

    result = mod._run_delete_ingest(
        "catalog",
        ResetMode.DELETE_CLEANUP,
        attempts=3,
        sleep=lambda _: (_ for _ in ()).throw(AssertionError("must not retry")),
    )

    assert result.status == "skipped_successor"
    assert calls["n"] == 1


def test_ingest_delete_defaults_to_operator_reset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[str, Any]] = []
    monkeypatch.setattr(
        router,
        "trigger_delete_ingest",
        lambda name, mode=None: seen.append((name, mode)),
    )

    asyncio.run(router.ingest_delete("catalog"))
    asyncio.run(router.ingest_delete("catalog", mode=ResetMode.DELETE_CLEANUP))

    assert seen == [
        ("catalog", ResetMode.OPERATOR_RESET),
        ("catalog", ResetMode.DELETE_CLEANUP),
    ]


def test_vectors_pending_partial_is_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    """Relational wipe already committed: never re-run the whole
    reset, which could delete data written since."""
    calls = {"n": 0}

    def partial(database_name: str | None, mode: Any = None) -> Any:
        calls["n"] += 1
        raise ResetVectorsPendingError(
            ResetResult(
                database_name=database_name,
                data_rows=0,
                semantic_rows=0,
                status="vectors_pending",
            )
        )

    monkeypatch.setattr(mod, "delete_all_data", partial)
    result = mod._run_delete_ingest(
        "catalog",
        ResetMode.OPERATOR_RESET,
        attempts=3,
        sleep=lambda _: (_ for _ in ()).throw(AssertionError("must not retry")),
    )
    assert result.status == "vectors_pending"
    assert calls["n"] == 1
