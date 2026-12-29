# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A reset and the writers of its scope, on Postgres's advisory locks.

A reset waits for a writer that shares the scope, and a writer for a reset;
writers do not wait for each other. A writer that already shares the scope
must not ask again from a transaction: a reset queued behind its lock would
take that request's turn, and the process would wait on itself.

Needs a database and skips without one.
"""

from __future__ import annotations

import os
import threading
import uuid
from collections.abc import Iterator

import pytest

pytest.importorskip("sqlalchemy")

from auto_ontology.dal.scope_lock import (  # noqa: E402
    ScopeBusy,
    hold_scope,
    try_hold_scope,
    share_scope,
    wait_for_reset,
)
from auto_ontology.dal.session import write_transaction  # noqa: E402

#: Long enough for a lock that would be granted to be granted.
_SETTLE_S = 0.5
#: Past any wait these tests expect to end.
_DEADLINE_S = 10.0


@pytest.fixture(scope="module", autouse=True)
def require_database() -> None:
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set")


@pytest.fixture
def scope() -> str:
    return f"lock_{uuid.uuid4().hex[:8]}"


class _Holder:
    """Holds a lock on its own thread until released."""

    def __init__(self, lock: Iterator[None]) -> None:
        self.entered = threading.Event()
        self._release = threading.Event()
        self._thread = threading.Thread(target=self._run, args=(lock,), daemon=True)
        self._thread.start()

    def _run(self, lock: Iterator[None]) -> None:
        with lock:  # type: ignore[attr-defined]
            self.entered.set()
            self._release.wait(_DEADLINE_S)

    def release(self) -> None:
        self._release.set()
        self._thread.join(_DEADLINE_S)


def test_a_reset_waits_for_a_writer_sharing_its_scope(scope: str) -> None:
    writer = _Holder(share_scope(scope))
    assert writer.entered.wait(_DEADLINE_S)

    reset = _Holder(hold_scope(scope))
    assert not reset.entered.wait(_SETTLE_S)

    writer.release()
    assert reset.entered.wait(_DEADLINE_S)
    reset.release()


def test_a_reset_of_every_scope_waits_for_a_writer(scope: str) -> None:
    writer = _Holder(share_scope(scope))
    assert writer.entered.wait(_DEADLINE_S)

    reset = _Holder(hold_scope(None))
    assert not reset.entered.wait(_SETTLE_S)

    writer.release()
    assert reset.entered.wait(_DEADLINE_S)
    reset.release()


def test_writers_of_one_scope_do_not_wait_for_each_other(scope: str) -> None:
    first = _Holder(share_scope(scope))
    second = _Holder(share_scope(scope))

    assert first.entered.wait(_DEADLINE_S)
    assert second.entered.wait(_DEADLINE_S)
    first.release()
    second.release()


def test_a_writer_sharing_its_scope_is_not_queued_behind_a_waiting_reset(
    scope: str,
) -> None:
    done = threading.Event()
    reset: list[_Holder] = []

    def write() -> None:
        with share_scope(scope):
            reset.append(_Holder(hold_scope(scope)))
            assert not reset[0].entered.wait(_SETTLE_S)
            with write_transaction():
                wait_for_reset(scope)
            done.set()

    writer = threading.Thread(target=write, daemon=True)
    writer.start()
    writer.join(_DEADLINE_S)

    assert done.is_set()
    assert reset[0].entered.wait(_DEADLINE_S)
    reset[0].release()


def test_interactive_change_fails_fast_and_releases_partial_locks(scope: str) -> None:
    with share_scope(scope):
        with pytest.raises(ScopeBusy), try_hold_scope(scope):
            pytest.fail("writer was still publishing")
    with hold_scope(None):
        with pytest.raises(ScopeBusy), try_hold_scope(scope):
            pytest.fail("global reset was still active")
    with try_hold_scope(scope):
        with pytest.raises(ScopeBusy), try_hold_scope(scope):
            pytest.fail("another editor held the scope")
