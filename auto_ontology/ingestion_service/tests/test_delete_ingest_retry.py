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


def _honor_env_check(kwargs: dict[str, Any]) -> Any:
    """Fake delete_all_data honoring the in-lock env callback."""
    check = kwargs.get("env_successor_check")
    if check is not None and check():
        return SimpleNamespace(status="skipped_successor")
    return SimpleNamespace(status="deleted")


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


def test_ingest_delete_defaults_to_guarded_delete_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[str, Any]] = []
    monkeypatch.setattr(
        router,
        "trigger_delete_ingest",
        lambda name, mode=None, **kwargs: seen.append((name, mode)),
    )

    # A legacy sender supplying only the name is asking for
    # delete-cleanup; missing mode must never select the unguarded
    # operator wipe. Operator reset is explicit or not at all.
    asyncio.run(router.ingest_delete("catalog"))
    asyncio.run(router.ingest_delete("catalog", mode=ResetMode.OPERATOR_RESET))

    assert seen == [
        ("catalog", ResetMode.DELETE_CLEANUP),
        ("catalog", ResetMode.OPERATOR_RESET),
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
    monkeypatch.setattr(mod, "delete_all_data", lambda *a, **k: _honor_env_check(k))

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
    monkeypatch.setattr(mod, "delete_all_data", lambda *a, **k: _honor_env_check(k))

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
        conn_mod, "live_connection_identities", lambda name, *a, **k: {"strasse"}
    )
    assert reset_mod._successor_exists("straße", ["strasse"]) is False
    assert reset_mod._successor_exists("straße", []) is True
    monkeypatch.setattr(
        conn_mod,
        "live_connection_identities",
        lambda name, *a, **k: {"strasse", "STRASSE"},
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
    seen: dict[str, Any] = {}

    def fake_delete(
        name: str,
        mode: Any = None,
        preexisting_identities: list[str] | None = None,
        **kwargs: Any,
    ) -> Any:
        seen["preexisting"] = preexisting_identities
        return _honor_env_check(kwargs)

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


def test_operator_reset_precommit_failure_is_not_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Operator verified the target at submit; an automatic retry
    after the lock releases could wipe a same-name replacement."""
    calls = {"n": 0}

    def fails(name: str | None, mode: Any = None, **kwargs: Any) -> Any:
        calls["n"] += 1
        raise ConnectionError("db unreachable")

    monkeypatch.setattr(mod, "delete_all_data", fails)
    with pytest.raises(ConnectionError, match="unreachable"):
        mod._run_delete_ingest(
            "catalog",
            ResetMode.OPERATOR_RESET,
            attempts=3,
            sleep=lambda _: (_ for _ in ()).throw(AssertionError("must not retry")),
        )
    assert calls["n"] == 1


def test_dormant_env_cleanup_never_probes(monkeypatch: pytest.MonkeyPatch) -> None:
    """With a delete-time snapshot and env dormant (a UI sibling
    lives), env cannot own the graph: a broken env connector must
    not block cleanup."""
    monkeypatch.setattr(mod, "_env_is_eligible", lambda: False)
    monkeypatch.setattr(
        mod,
        "env_owns_database",
        lambda name: (_ for _ in ()).throw(ConnectionError("env broken")),
    )
    monkeypatch.setattr(
        mod,
        "delete_all_data",
        lambda name, mode=None, **kwargs: _honor_env_check(kwargs),
    )
    result = mod._run_delete_ingest(
        "catalog",
        ResetMode.DELETE_CLEANUP,
        attempts=1,
        sleep=lambda _: None,
        preexisting_identities=["sibling"],
    )
    assert result.status == "deleted"


class _FakeConnector:
    def __init__(self, name: str, close_fails: bool = False) -> None:
        self.database_name = name
        self.close_fails = close_fails

    def close(self) -> None:
        if self.close_fails:
            raise ConnectionError("close failed")


def _patch_env(monkeypatch: pytest.MonkeyPatch, connectors: list[Any]) -> None:
    from auto_ontology.ingestion_service import connections as conn_mod

    monkeypatch.setattr(
        conn_mod,
        "configured_connection_strings",
        lambda: [f"cs{i}" for i in range(len(connectors))],
    )
    it = iter(connectors)

    def create(_cs: str) -> Any:
        item = next(it)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(conn_mod, "create_connector", create)


def test_env_probe_is_not_cached_across_alias_remap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology.ingestion_service import connections as conn_mod

    _patch_env(monkeypatch, [_FakeConnector("other")])
    assert conn_mod.env_owns_database("catalog") is False
    # Same configured string, backend alias now reports the target.
    _patch_env(monkeypatch, [_FakeConnector("catalog")])
    assert conn_mod.env_owns_database("catalog") is True


def test_env_probe_close_failure_after_match_still_stands_down(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology.ingestion_service import connections as conn_mod

    _patch_env(monkeypatch, [_FakeConnector("catalog", close_fails=True)])
    assert conn_mod.env_owns_database("catalog") is True


def test_env_probe_failure_before_match_is_logged(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    from auto_ontology.ingestion_service import connections as conn_mod

    _patch_env(
        monkeypatch,
        [ConnectionError("boom"), _FakeConnector("catalog")],
    )
    with caplog.at_level(logging.WARNING):
        assert conn_mod.env_owns_database("catalog") is True
    assert "ConnectionError" in caplog.text


def test_env_callback_evaluated_by_real_delete_all_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The in-lock env callback is honored by real delete_all_data,
    not just by test fakes: True stands down with no wipe, a probe
    failure propagates with no wipe."""
    from contextlib import contextmanager

    from auto_ontology.dal import connections as dal_connections
    from auto_ontology.dal import reset as reset_mod

    @contextmanager
    def noop(*a: Any, **k: Any) -> Any:
        yield

    monkeypatch.setattr(reset_mod, "hold_scope", noop)
    monkeypatch.setattr(dal_connections, "connection_exists", lambda name: False)
    monkeypatch.setattr(
        reset_mod,
        "write_transaction",
        lambda: (_ for _ in ()).throw(AssertionError("must not wipe")),
    )
    result = reset_mod.delete_all_data("catalog", env_successor_check=lambda: True)
    assert result.status == "skipped_successor"

    def probe_fails() -> bool:
        raise ConnectionError("env ownership unknown")

    with pytest.raises(ConnectionError, match="unknown"):
        reset_mod.delete_all_data("catalog", env_successor_check=probe_fails)


def test_unreadable_successor_is_tri_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unknown is not a successor and not absent either.

    An unreadable record with no stored payload could hide a
    secret-only successor: outside the delete-time snapshot it
    raises for the bounded retry, inside the snapshot it is the
    sibling that already existed and cleanup proceeds. A corrupt
    record, or an unreadable one with a stored payload, proves a
    connection exists and stands cleanup down.
    """
    from auto_ontology.dal import connections as conn_mod
    from auto_ontology.dal import reset as reset_mod

    def records(*recs: Any) -> None:
        monkeypatch.setattr(
            conn_mod, "find_connection_records", lambda name: list(recs)
        )
        monkeypatch.setattr(conn_mod, "has_secret", lambda name: False)

    unreadable = conn_mod.ConnectionRecord(
        name="demo", connection=None, lookup_failed=True
    )
    records(unreadable)
    with pytest.raises(ConnectionError):
        reset_mod._successor_exists("demo", [])
    assert reset_mod._successor_exists("demo", ["demo"]) is False

    records(conn_mod.ConnectionRecord(name="demo", connection=None, corrupt=True))
    assert reset_mod._successor_exists("demo", []) is True
    assert reset_mod._successor_exists("demo", ["demo"]) is False

    records(
        conn_mod.ConnectionRecord(
            name="demo",
            connection=None,
            lookup_failed=True,
            stored_payload=True,
        )
    )
    assert reset_mod._successor_exists("demo", []) is True

    records(conn_mod.ConnectionRecord(name="demo", connection=None))
    assert reset_mod._successor_exists("demo", []) is False


def test_delete_cleanup_retries_unreadable_then_cleans(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """First lookup fails for the deleted name, retry reads an
    empty row: cleanup runs instead of standing down forever."""
    from contextlib import contextmanager

    from auto_ontology.dal import connections as conn_mod
    from auto_ontology.dal import reset as reset_mod

    @contextmanager
    def noop(*a: Any, **k: Any) -> Any:
        yield SimpleNamespace(commit_attempted=False)

    reads = [
        [
            conn_mod.ConnectionRecord(
                name="catalog", connection=None, lookup_failed=True
            )
        ],
        [conn_mod.ConnectionRecord(name="catalog", connection=None)],
    ]
    monkeypatch.setattr(conn_mod, "find_connection_records", lambda name: reads.pop(0))
    monkeypatch.setattr(conn_mod, "has_secret", lambda name: False)
    monkeypatch.setattr(reset_mod, "hold_scope", noop)
    monkeypatch.setattr(reset_mod, "write_transaction", noop)
    monkeypatch.setattr(reset_mod, "_delete_semantic_rows", lambda name: None)
    monkeypatch.setattr(reset_mod, "_delete_data_rows", lambda name: None)
    monkeypatch.setattr(reset_mod, "_delete_semantic_vectors", lambda name: 0)
    monkeypatch.setattr(reset_mod, "_delete_data_vectors", lambda name, ledger=None: 0)
    monkeypatch.setattr(mod, "env_owns_database", lambda name: False)
    monkeypatch.setattr(mod, "_env_is_eligible", lambda: True)

    result = mod._run_delete_ingest(
        "catalog",
        ResetMode.DELETE_CLEANUP,
        attempts=3,
        sleep=lambda _: None,
        preexisting_identities=[],
    )
    assert result.status == "deleted"
    assert reads == []


def test_commit_unknown_is_terminal_and_precommit_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failure after the commit was attempted may already have
    wiped: typed terminal error, never a second wipe by name. A
    pre-commit failure keeps the original error for bounded retry."""
    from contextlib import contextmanager

    from auto_ontology.dal import connections as conn_mod
    from auto_ontology.dal import reset as reset_mod

    @contextmanager
    def noop(*a: Any, **k: Any) -> Any:
        yield

    monkeypatch.setattr(reset_mod, "hold_scope", noop)
    monkeypatch.setattr(conn_mod, "connection_exists", lambda name: False)
    monkeypatch.setattr(reset_mod, "_delete_semantic_rows", lambda name: None)
    monkeypatch.setattr(reset_mod, "_delete_data_rows", lambda name: None)

    @contextmanager
    def commit_ack_lost() -> Any:
        yield SimpleNamespace(commit_attempted=True)
        raise ConnectionError("commit acknowledgment lost")

    monkeypatch.setattr(reset_mod, "write_transaction", commit_ack_lost)
    with pytest.raises(reset_mod.ResetCommitUnknownError) as caught:
        reset_mod.delete_all_data("catalog")
    assert caught.value.result.status == "commit_unknown"

    @contextmanager
    def precommit_failure() -> Any:
        yield SimpleNamespace(commit_attempted=False)
        raise ConnectionError("db unreachable")

    monkeypatch.setattr(reset_mod, "write_transaction", precommit_failure)
    with pytest.raises(ConnectionError, match="unreachable"):
        reset_mod.delete_all_data("catalog")

    calls = {"n": 0}

    def ambiguous(name: str | None, mode: Any = None, **kwargs: Any) -> Any:
        calls["n"] += 1
        raise reset_mod.ResetCommitUnknownError(
            ResetResult(
                database_name=name,
                data_rows=0,
                semantic_rows=0,
                status="commit_unknown",
            )
        )

    monkeypatch.setattr(mod, "delete_all_data", ambiguous)
    result = mod._run_delete_ingest(
        "catalog",
        ResetMode.DELETE_CLEANUP,
        attempts=3,
        sleep=lambda _: (_ for _ in ()).throw(AssertionError("must not retry")),
    )
    assert result.status == "commit_unknown"
    assert calls["n"] == 1


def test_write_transaction_signals_commit_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The phase signal flips before commit, so a lost commit
    acknowledgment is distinguishable from a rollback."""
    from auto_ontology.dal import session as session_mod

    class _Transaction:
        def commit(self) -> None:
            raise ConnectionError("commit acknowledgment lost")

        def rollback(self) -> None:
            raise AssertionError("commit failure must not roll back")

    class _Connection:
        def __enter__(self) -> "_Connection":
            return self

        def __exit__(self, *a: Any) -> None:
            return None

        def begin(self) -> _Transaction:
            return _Transaction()

    class _Engine:
        def connect(self) -> _Connection:
            return _Connection()

    monkeypatch.setattr(session_mod, "get_engine", lambda: _Engine())
    with pytest.raises(ConnectionError, match="acknowledgment"):
        with session_mod.write_transaction() as txn:
            assert txn.commit_attempted is False
    assert txn.commit_attempted is True


def test_env_probe_timeout_is_unknown_not_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A timed-out env probe raises; it never reads as no owner."""
    from auto_ontology.ingestion_service import connections as conn_mod

    _patch_env(monkeypatch, [TimeoutError("handshake stalled")])
    with pytest.raises(ConnectionError, match="ownership unknown"):
        conn_mod.env_owns_database("catalog")
