# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep writes to a scope out while a reset is clearing it.

A reset commits its rows and then deletes vectors by database name, from a
store that cannot join the transaction. Between the two, an upload could
recreate the scope and publish vectors the reset's second half then deletes,
leaving the upload ``ingested`` with nothing for search to find.

:func:`hold_scope` closes that gap: the reset holds an exclusive advisory lock
on the scope across both halves, as a model import does. A writer that also
works in two stores -- an upload writing turns then vectors, a delete clearing
vectors then rows -- holds the shared side across all of it with
:func:`share_scope`, so a reset can never land between its halves either. A
single write takes the shared side with :func:`wait_for_reset` inside its own
transaction. Shared on the writer's side, so uploads into one scope do not
queue behind each other; per name, so resets of two scopes do not either. A
reset of every scope takes the global key exclusively, which every writer
shares.

The held locks live on a dedicated connection, not a pooled one: an upload
holds its lock while it embeds, and ten uploads at once would otherwise hold
the whole pool while each still needs a connection for its own transaction.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import psycopg
from sqlalchemy import text

from auto_ontology.dal import session
from auto_ontology.dal.session import store
from auto_ontology.infra.postgres import get_postgres_connection_string

__all__ = ["hold_scope", "share_scope", "wait_for_reset"]

_ALL_SCOPES_LOCK = 0x414F5253  # AORS: Auto-Ontology reset scope.

#: The pooled engine's connect timeout (``session.get_engine``): a blackholed
#: database must fail the lock, not hang the request holding it.
_CONNECT_TIMEOUT_S = 3

#: Scopes this context already shares or holds exclusively. Asking again from a
#: transaction or nested block would queue behind a waiting reset or our own
#: exclusive session lock -- a deadlock Postgres cannot see, since one side of
#: it is this process.
_shared: ContextVar[frozenset[str]] = ContextVar("_shared_scopes", default=frozenset())
_held: ContextVar[frozenset[str | None]] = ContextVar(
    "_held_scopes", default=frozenset()
)


def _scope_key(database_name: str) -> str:
    # Lower case because chat and the upload resolver match names that way, and
    # locking two spellings as one only costs an occasional needless wait.
    return f"auto_ontology.scope:{database_name.lower()}"


@contextmanager
def _locked(statement: str, parameters: tuple[object, ...]) -> Iterator[None]:
    """Hold the session advisory locks *statement* takes for the block."""
    if session.get_engine().dialect.name != "postgresql":
        yield
        return
    with psycopg.connect(
        get_postgres_connection_string(),
        autocommit=True,
        connect_timeout=_CONNECT_TIMEOUT_S,
    ) as conn:
        conn.execute(statement, parameters)
        # Closing the connection releases the session locks.
        yield


@contextmanager
def hold_scope(database_name: str | None) -> Iterator[None]:
    """Hold writers out of *database_name*, or every scope, for the block."""
    held = _held.get()
    if database_name is None:
        if None in held:
            yield
            return
        with _locked("SELECT pg_advisory_lock(%s)", (_ALL_SCOPES_LOCK,)):
            token = _held.set(held | {None})
            try:
                yield
            finally:
                _held.reset(token)
        return
    key = _scope_key(database_name)
    if None in held or key in held:
        yield
        return
    with _locked(
        "SELECT pg_advisory_lock_shared(%s), pg_advisory_lock(hashtextextended(%s, 0))",
        (_ALL_SCOPES_LOCK, key),
    ):
        token = _held.set(held | {key})
        try:
            yield
        finally:
            _held.reset(token)


@contextmanager
def share_scope(database_name: str) -> Iterator[None]:
    """Write to *database_name* for the block with no reset of it in between."""
    key = _scope_key(database_name)
    held = _held.get()
    if None in held or key in held or key in _shared.get():
        yield
        return
    with _locked(
        "SELECT pg_advisory_lock_shared(%s), "
        "pg_advisory_lock_shared(hashtextextended(%s, 0))",
        (_ALL_SCOPES_LOCK, key),
    ):
        token = _shared.set(_shared.get() | {key})
        try:
            yield
        finally:
            _shared.reset(token)


def wait_for_reset(database_name: str) -> None:
    """Inside a write transaction: wait while a reset is clearing this scope."""
    key = _scope_key(database_name)
    held = _held.get()
    if None in held or key in held or key in _shared.get():
        return
    if session.get_engine().dialect.name != "postgresql":
        return
    store().query_write(
        text(
            "SELECT pg_advisory_xact_lock_shared(:all_scopes), "
            "pg_advisory_xact_lock_shared(hashtextextended(:scope, 0))"
        ),
        {"all_scopes": _ALL_SCOPES_LOCK, "scope": key},
    )
