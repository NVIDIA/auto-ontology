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
shares. Env ingestion is the one ingest that also holds
:func:`hold_connection_writer` for its whole run, so its admissibility
recheck is atomic against a same-name connection create.

The held locks live on a dedicated connection, not a pooled one: an upload
holds its lock while it embeds, and ten uploads at once would otherwise hold
the whole pool while each still needs a connection for its own transaction.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
import os

import psycopg
from sqlalchemy import text

from auto_ontology.dal import session
from auto_ontology.dal.session import store
from auto_ontology.infra.postgres import get_postgres_connection_string

__all__ = [
    "hold_connection_writer",
    "hold_operator_reset",
    "hold_scope",
    "share_scope",
    "wait_for_reset",
]

_ALL_SCOPES_LOCK = 0x414F5253  # AORS: Auto-Ontology reset scope.

#: The pooled engine's connect timeout (``session.get_engine``): a blackholed
#: database must fail the lock, not hang the request holding it.
_CONNECT_TIMEOUT_S = 3

#: Scopes this context already shares. Asking again from a transaction would
#: queue behind a waiting reset, which waits on the lock already held here --
#: a deadlock Postgres cannot see, since one side of it is this process.
_shared: ContextVar[frozenset[str]] = ContextVar("_shared_scopes", default=frozenset())

#: Connection names this context already holds the writer lock for.
#: Asking again would take the lock on a second connection and wait
#: on the first, a self-deadlock Postgres cannot see. A nested hold
#: for the same name joins the outer one instead.
_connection_writers: ContextVar[frozenset[str]] = ContextVar(
    "_connection_writers", default=frozenset()
)


def _connection_key(database_name: str) -> str:
    # Canonical (trimmed, case-folded) like every other name match, so
    # a legacy padded spelling locks with its canonical name.
    return f"auto_ontology.connection:{database_name.strip().casefold()}"


def _scope_key(database_name: str) -> str:
    # Lower case because chat and the upload resolver match names that way, and
    # locking two spellings as one only costs an occasional needless wait.
    return f"auto_ontology.scope:{database_name.strip().casefold()}"


@contextmanager
def _locked(statement: str, parameters: tuple[object, ...]) -> Iterator[None]:
    """Hold the session advisory locks *statement* takes for the block."""
    if session._engine is None and not os.environ.get("POSTGRES_USER"):
        # No database configured: the DAL cannot run either, so there
        # is nothing to serialize against (unit tests mock the DAL).
        yield
        return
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
    if database_name is None:
        with _locked("SELECT pg_advisory_lock(%s)", (_ALL_SCOPES_LOCK,)):
            yield
        return
    with _locked(
        "SELECT pg_advisory_lock_shared(%s), pg_advisory_lock(hashtextextended(%s, 0))",
        (_ALL_SCOPES_LOCK, _scope_key(database_name)),
    ):
        yield


@contextmanager
def share_scope(database_name: str) -> Iterator[None]:
    """Write to *database_name* for the block with no reset of it in between."""
    key = _scope_key(database_name)
    if key in _shared.get():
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
    if _scope_key(database_name) in _shared.get():
        return
    if session.get_engine().dialect.name != "postgresql":
        return
    store().query_write(
        text(
            "SELECT pg_advisory_xact_lock_shared(:all_scopes), "
            "pg_advisory_xact_lock_shared(hashtextextended(:scope, 0))"
        ),
        {"all_scopes": _ALL_SCOPES_LOCK, "scope": _scope_key(database_name)},
    )


@contextmanager
def hold_connection_writer(database_name: str) -> Iterator[None]:
    """Serialize connection writers for one name, reset held out too.

    A connection's identity is its name across two stores (catalog row
    and Vault secret), and several writes are multi-step with
    compensation: a legacy migration that rolls its Vault write back by
    deleting the path, a create inserting the row before the secret, a
    delete clearing the row before the secret and queueing a reset.
    Without mutual exclusion a second writer's committed save can be
    deleted by the first writer's compensation, and a deferred reset
    can land between a create's two halves. The exclusive connection
    lock serializes writers of this name; sharing the scope keeps a
    reset out for the whole write. The reset takes the scope
    exclusively and never the connection lock, so there is no cycle.

    Reentrant for the same name in one context (a nested hold joins
    the outer one); env ingestion holds this lock for its whole run,
    so a caller already inside a writer must not self-deadlock.
    """
    key = _connection_key(database_name)
    if key in _connection_writers.get():
        yield
        return
    with _locked(
        "SELECT pg_advisory_lock_shared(%s), "
        "pg_advisory_lock_shared(hashtextextended(%s, 0)), "
        "pg_advisory_lock(hashtextextended(%s, 0))",
        (
            _ALL_SCOPES_LOCK,
            _scope_key(database_name),
            key,
        ),
    ):
        # Mark the scope shared in this context too, so a nested
        # share_scope/wait_for_reset does not queue behind a waiting
        # reset that is itself waiting on this writer.
        token = _shared.set(_shared.get() | {_scope_key(database_name)})
        writer_token = _connection_writers.set(_connection_writers.get() | {key})
        try:
            yield
        finally:
            _connection_writers.reset(writer_token)
            _shared.reset(token)


@contextmanager
def hold_operator_reset(database_name: str) -> Iterator[None]:
    """Hold an operator reset's scope and connection identity together.

    An operator reset deletes the catalog row and re-inserts the
    identity row; a concurrent connection edit must not interleave
    with that, and writers must stay out of the scope as for any
    reset. One statement, same lock order as
    :func:`hold_connection_writer` (all, scope, connection), so the
    two cannot deadlock: whoever holds the scope side first wins and
    the other waits before touching the connection lock.
    """
    with _locked(
        "SELECT pg_advisory_lock_shared(%s), "
        "pg_advisory_lock(hashtextextended(%s, 0)), "
        "pg_advisory_lock(hashtextextended(%s, 0))",
        (
            _ALL_SCOPES_LOCK,
            _scope_key(database_name),
            _connection_key(database_name),
        ),
    ):
        yield
