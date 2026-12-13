# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fence catalog and semantic writes against a lost refresh coordinator."""

import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from datetime import datetime
from functools import wraps
from typing import ParamSpec, TypeVar

import psycopg
from sqlalchemy import Connection, text

REFRESH_LOCK_NAMESPACE = 0x414F4352  # AOCR: owns the refresh.
WRITE_BARRIER_NAMESPACE = 0x414F4357  # AOCW: drains its in-flight transactions.
PUBLICATION_WRITE_NAMESPACE = 0x414F4358  # AOCX: protects reviews during that drain.


class RefreshLockLost(RuntimeError):
    """The session holding a source's refresh lock ended before its work did."""


@dataclass(frozen=True)
class RefreshFence:
    database_name: str
    pid: int
    backend_start: datetime
    publishing: bool = False


_active_fence: ContextVar[RefreshFence | None] = ContextVar(
    "_active_refresh_fence", default=None
)
_P = ParamSpec("_P")
_R = TypeVar("_R")


@contextmanager
def refresh_fence(fence: RefreshFence | None) -> Iterator[None]:
    token = _active_fence.set(fence)
    try:
        yield
    finally:
        _active_fence.reset(token)


@contextmanager
def catalog_publication_fence() -> Iterator[None]:
    fence = _active_fence.get()
    with refresh_fence(replace(fence, publishing=True) if fence else None):
        yield


def inherit_refresh_fence(fn: Callable[_P, _R]) -> Callable[_P, _R]:
    """Propagate the fence into an executor without sharing a DAL transaction."""
    fence = _active_fence.get()
    if fence is None:
        return fn

    @wraps(fn)
    def run(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        with refresh_fence(fence):
            return fn(*args, **kwargs)

    return run


def refresh_fence_active() -> bool:
    return _active_fence.get() is not None


# Each *writing transaction* first shares the drain barrier, then verifies its
# own coordinator still holds the exclusive source lock. A replacement owner
# drains that barrier before taking any snapshot. Thus a write admitted before
# loss can finish, but never behind the replacement; a later write cannot start.
# pg_locks and backend_start identify the coordinator even if a PID is reused.
_GUARD = """
    SELECT CASE WHEN
        pg_try_advisory_xact_lock_shared(:barrier, hashtext(:name))
        AND (NOT :publishing OR
             pg_try_advisory_xact_lock_shared(:publication, hashtext(:name)))
    THEN EXISTS (
        SELECT 1 FROM pg_locks AS l JOIN pg_stat_activity AS a USING (pid)
        WHERE l.locktype = 'advisory' AND l.granted AND l.mode = 'ExclusiveLock'
          AND l.database = (SELECT oid FROM pg_database WHERE datname = current_database())
          AND l.classid = CAST(:owner AS oid) AND l.objsubid = 2
          AND l.objid = CAST((CAST(hashtext(:name) AS bigint) & 4294967295) AS oid)
          AND l.pid = :pid AND a.backend_start = :backend_start
    ) ELSE FALSE END
"""
_SQLALCHEMY_GUARD = text(_GUARD)
_PSYCOPG_GUARD = re.sub(r":(\w+)", r"%(\1)s", _GUARD)
FENCE_QUERY_OPTION = "auto_ontology_refresh_fence"


def _parameters(fence: RefreshFence) -> dict:
    return {
        "barrier": WRITE_BARRIER_NAMESPACE,
        "publication": PUBLICATION_WRITE_NAMESPACE,
        "owner": REFRESH_LOCK_NAMESPACE,
        "name": fence.database_name,
        "pid": fence.pid,
        "backend_start": fence.backend_start,
        "publishing": fence.publishing,
    }


def guard_sqlalchemy_write(connection: Connection) -> None:
    fence = _active_fence.get()
    if (
        fence
        and not connection.execute(
            _SQLALCHEMY_GUARD,
            _parameters(fence),
            execution_options={FENCE_QUERY_OPTION: True},
        ).scalar_one()
    ):
        raise RefreshLockLost(
            f"Lost the catalog refresh lock for {fence.database_name}"
        )


def guard_psycopg_write(connection: psycopg.Connection) -> None:
    fence = _active_fence.get()
    if fence:
        row = connection.execute(_PSYCOPG_GUARD, _parameters(fence)).fetchone()
        if not row or not row[0]:
            raise RefreshLockLost(
                f"Lost the catalog refresh lock for {fence.database_name}"
            )
