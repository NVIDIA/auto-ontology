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

    def flaky(database_name: str | None, mode: Any = None, **kwargs: Any) -> Any:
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

    def always_fails(database_name: str | None, mode: Any = None, **kwargs: Any) -> Any:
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

    def stands_down(database_name: str | None, mode: Any = None, **kwargs: Any) -> Any:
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
        lambda name, mode=None, **kwargs: seen.append((name, mode)),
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

    def partial(database_name: str | None, mode: Any = None, **kwargs: Any) -> Any:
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


def test_delete_cleanup_stands_down_for_env_successor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An env-managed graph under the same name is a successor the
    row/Vault check cannot see: cleanup must stand down, not wipe it."""
    monkeypatch.setattr(mod, "env_owns_database", lambda name: True)
    monkeypatch.setattr(
        mod,
        "delete_all_data",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not wipe")),
    )

    result = mod._run_delete_ingest(
        "catalog", ResetMode.DELETE_CLEANUP, attempts=3, sleep=lambda _: None
    )

    assert result.status == "skipped_successor"


def test_delete_cleanup_env_probe_failure_retries_then_abandons(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unknown env ownership is not 'no successor': bounded retry,
    then abandon with the graph intact."""
    calls = {"n": 0}

    def probe(name: str) -> bool:
        calls["n"] += 1
        raise ConnectionError("env connector unreachable")

    monkeypatch.setattr(mod, "env_owns_database", probe)
    monkeypatch.setattr(
        mod,
        "delete_all_data",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not wipe")),
    )

    with pytest.raises(ConnectionError, match="unreachable"):
        mod._run_delete_ingest(
            "catalog", ResetMode.DELETE_CLEANUP, attempts=3, sleep=lambda _: None
        )
    assert calls["n"] == 3


def test_operator_reset_ignores_env_successor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        mod,
        "env_owns_database",
        lambda name: (_ for _ in ()).throw(AssertionError("must not probe")),
    )
    monkeypatch.setattr(
        mod,
        "delete_all_data",
        lambda name, mode=None, **kwargs: SimpleNamespace(status="deleted"),
    )

    result = mod._run_delete_ingest(
        "catalog", ResetMode.OPERATOR_RESET, attempts=1, sleep=lambda _: None
    )
    assert result.status == "deleted"


def test_vector_retry_keeps_completed_phase_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Semantic succeeds, data fails once: the retry must not recount
    semantic as 0 in the result."""
    from contextlib import contextmanager

    from auto_ontology.dal import connections as dal_connections
    from auto_ontology.dal import reset as reset_mod

    @contextmanager
    def noop(*a: Any, **k: Any) -> Any:
        yield

    monkeypatch.setattr(reset_mod, "hold_scope", noop)
    monkeypatch.setattr(reset_mod, "write_transaction", noop)
    monkeypatch.setattr(reset_mod, "_delete_semantic_rows", lambda name: None)
    monkeypatch.setattr(reset_mod, "_delete_data_rows", lambda name: None)
    monkeypatch.setattr(reset_mod.time, "sleep", lambda _: None)
    monkeypatch.setattr(dal_connections, "connection_exists", lambda name: False)

    semantic_calls = {"n": 0}

    def semantic(name: str | None) -> int:
        semantic_calls["n"] += 1
        return 5 if semantic_calls["n"] == 1 else 0

    data_calls = {"n": 0}

    def data(name: str | None, ledger: dict | None = None) -> int:
        data_calls["n"] += 1
        if data_calls["n"] == 1:
            raise ConnectionError("pgvector blip")
        return 7

    monkeypatch.setattr(reset_mod, "_delete_semantic_vectors", semantic)
    monkeypatch.setattr(reset_mod, "_delete_data_vectors", data)

    result = reset_mod.delete_all_data("catalog")

    assert result.semantic_rows == 5
    assert result.data_rows == 7
    assert semantic_calls["n"] == 1


def test_successor_guard_snapshot_distinguishes_sibling_from_successor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pre-existing sibling does not veto; a new identity does;
    no snapshot keeps the any-match guard."""
    from auto_ontology.dal import reset as reset_mod
    from auto_ontology.dal import connections as conn_mod

    monkeypatch.setattr(
        conn_mod, "live_connection_identities", lambda name: {"strasse"}
    )
    assert reset_mod._successor_exists("straße", ["strasse"]) is False
    assert reset_mod._successor_exists("straße", []) is True
    monkeypatch.setattr(
        conn_mod,
        "live_connection_identities",
        lambda name: {"strasse", "STRASSE"},
    )
    assert reset_mod._successor_exists("straße", ["strasse"]) is True
    monkeypatch.setattr(conn_mod, "connection_exists", lambda name: True)
    assert reset_mod._successor_exists("straße", None) is True


def test_env_dormant_beside_ui_sibling_does_not_veto(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With a snapshot, env ownership only vetoes when env is
    eligible; a live UI sibling makes env dormant."""
    monkeypatch.setattr(mod, "env_owns_database", lambda name: True)
    monkeypatch.setattr(mod, "_env_is_eligible", lambda: False)
    seen = {}

    def fake_delete(name, mode=None, preexisting_identities=None):
        seen["preexisting"] = preexisting_identities
        return SimpleNamespace(status="deleted")

    monkeypatch.setattr(mod, "delete_all_data", fake_delete)
    result = mod._run_delete_ingest(
        "demo",
        ResetMode.DELETE_CLEANUP,
        attempts=1,
        sleep=lambda _: None,
        preexisting_identities=["Demo"],
    )
    assert result.status == "deleted"
    assert seen["preexisting"] == ["Demo"]

    monkeypatch.setattr(mod, "_env_is_eligible", lambda: True)
    result = mod._run_delete_ingest(
        "demo",
        ResetMode.DELETE_CLEANUP,
        attempts=1,
        sleep=lambda _: None,
        preexisting_identities=["Demo"],
    )
    assert result.status == "skipped_successor"


def test_router_snapshot_translation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Marker distinguishes empty snapshot from no snapshot."""
    seen = []
    monkeypatch.setattr(
        router,
        "trigger_delete_ingest",
        lambda name, mode=None, preexisting_identities=None: seen.append(
            preexisting_identities
        ),
    )
    asyncio.run(router.ingest_delete("demo", mode=ResetMode.DELETE_CLEANUP))
    asyncio.run(
        router.ingest_delete(
            "demo",
            mode=ResetMode.DELETE_CLEANUP,
            preexisting_snapshot=True,
            preexisting=None,
        )
    )
    asyncio.run(
        router.ingest_delete(
            "demo",
            mode=ResetMode.DELETE_CLEANUP,
            preexisting_snapshot=True,
            preexisting=["Demo"],
        )
    )
    assert seen == [None, [], ["Demo"]]
