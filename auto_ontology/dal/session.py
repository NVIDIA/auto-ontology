# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Connection and transaction scope for the Postgres DAL.

Two entry points, used by every read and write in the DAL:

* :func:`store` returns the active transaction if there is one, otherwise a
  handle that runs each statement in its own autocommitted transaction — the
  same split the DAL relies on for single-statement writes.
* :func:`write_transaction` makes every statement in the block one unit of
  work. Nesting reuses the outermost scope, so a routine that calls another
  transactional routine still commits once. :func:`savepoint` is the one
  exception: a block that may fail without aborting the outer transaction.

**Pooling.** The DAL is called from three places with different concurrency
shapes: FastAPI request handlers, ingestion ``ThreadPoolExecutor`` threads
(``write_to_graph`` fans out), and a *spawned* chat-worker subprocess
(:mod:`auto_ontology.server.chat.worker`). SQLAlchemy's ``QueuePool`` is thread-safe, and
the ``ContextVar`` holding the active transaction is per-thread and per-task, so
two threads inside ``write_transaction`` get genuinely separate transactions
rather than trampling one connection.

The subprocess is the case worth naming: a pool cannot be inherited across a
fork, and file descriptors carried into a child produce corruption that only
shows under load. :func:`dispose_engine` exists for that reason and is called on
process boundaries; ``spawn`` (which is what the worker uses) starts a fresh
interpreter and so builds its own engine anyway.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from sqlalchemy import Connection, NestedTransaction, create_engine, text
from sqlalchemy.engine import Engine

from auto_ontology.infra.postgres import get_postgres_connection_string

logger = logging.getLogger(__name__)

# psycopg / libpq reject a statement with more than 65535 bind parameters.
# Callers that expand an ``IN`` list of catalog ids stay at this size, well
# under the cap and in the same range illumex used for the equivalent Neo4j
# writes. Read at call time so tests can shrink it without rewriting queries.
IN_QUERY_BATCH = 1000

# Auto Ontology's tables are unqualified and resolve through `search_path`, which
# `get_engine` pins to `public` on every connection. There is deliberately no
# schema constant: naming the default schema is what produced permanent
# autogenerate drift and made Alembic stop recognising its own version table,
# and a name that appears in one place inevitably has to be repeated in every
# raw query, view definition, ops probe and chart comment. The pin is the one
# exception, and it is an assertion about the connection rather than a name the
# model reads.

_engine: Engine | None = None
_active: ContextVar[StoreConn | None] = ContextVar("_active_pg_conn", default=None)


def sqlalchemy_url() -> str:
    """The shared Postgres URL, pinned to the psycopg 3 driver.

    ``get_postgres_connection_string()`` returns a bare ``postgresql://`` URL,
    which SQLAlchemy resolves to **psycopg2** — a package this repo does not
    install. The rewrite mirrors ``auto_ontology/vdb/postgres.py``'s ``_to_async_url``,
    which does the same thing for asyncpg.
    """
    url = get_postgres_connection_string()
    if url.startswith("postgresql://"):
        return url.replace("postgresql://", "postgresql+psycopg://", 1)
    if url.startswith("postgres://"):
        return url.replace("postgres://", "postgresql+psycopg://", 1)
    return url


def get_engine() -> Engine:
    """The process-wide engine, built on first use."""
    global _engine
    if _engine is None:
        _engine = create_engine(
            sqlalchemy_url(),
            pool_size=int(os.environ.get("AUTO_ONTOLOGY_PG_POOL_SIZE", "5")),
            max_overflow=int(os.environ.get("AUTO_ONTOLOGY_PG_MAX_OVERFLOW", "5")),
            # Recycle below any middlebox idle timeout, and check liveness
            # before handing a connection out. Without pre_ping, a connection
            # killed server-side surfaces as a failed query on an unrelated
            # request rather than as a reconnect.
            pool_recycle=1800,
            pool_pre_ping=True,
            # A TCP connect must not hang forever, and the case that matters is
            # a *blackholed* database -- packets dropped with no RST -- which
            # hangs rather than failing fast the way a refused connection does.
            # Without a timeout every request that touches Postgres waits
            # indefinitely and holds its worker, so the pool drains and the
            # process stops serving requests that need no database at all.
            #
            # `/api/health` is the readiness probe, and it cannot report
            # "degraded" if it never returns: it would time out, so the signal
            # degrades from "the database is unreachable" to "the probe failed".
            # Liveness (`/api/health/live`) touches nothing and keeps answering,
            # which is correct -- a restart cannot fix someone else's network --
            # but it also means nothing here self-heals, so the bound has to
            # come from the connect itself.
            #
            # 3 seconds to match every other Postgres consumer in the repo
            # (auto_ontology/server/chat/*_dal.py, auto_ontology/ingestion_service/history.py).
            #
            # `search_path` is pinned here, per connection, and not inherited.
            # Every table in this metadata is unqualified, so `search_path` is
            # the only thing deciding where a query lands, and the default is
            # `"$user", public` -- where `"$user"` is inert only for as long as
            # no schema shares the role's name. Create one and every unqualified
            # statement silently retargets to it; that is not hypothetical, it
            # is what happened when Auto Ontology's tables lived in a `auto_ontology` schema.
            #
            # `alembic/env.py` issues an `ALTER ROLE ... SET search_path` too,
            # but that is not this guarantee and cannot stand in for it: it
            # applies to whichever role runs the migration, which need not be
            # the role the application connects as, and it deliberately swallows
            # `insufficient_privilege` -- so on a managed database it may have
            # done nothing at all, silently. This pin needs no privileges and
            # covers the connections that actually serve requests.
            #
            # Safe to hardcode: `public` is the default anyway, and the two
            # other schemas in the database are reached by owners that name
            # theirs explicitly -- Prisma through `?schema=frontend` in its own
            # URL, langchain_postgres through the `vdb` it is handed. Neither
            # goes through this engine.
            connect_args={
                "connect_timeout": 3,
                "options": "-c search_path=public",
            },
            future=True,
        )
    return _engine


def dispose_engine() -> None:
    """Close every pooled connection. Idempotent.

    Called from ``auto_ontology.dal.close_store()`` on shutdown, and before handing a
    process to a child, since pooled sockets must not be shared across a fork.
    """
    global _engine
    if _engine is not None:
        try:
            _engine.dispose()
        except Exception:
            logger.warning("dispose_engine: engine failed to dispose", exc_info=True)
        finally:
            _engine = None


def _rows(result: Any) -> list[dict[str, Any]]:
    """Normalise a result to ``list[dict]``."""
    if result.returns_rows:
        return [dict(row) for row in result.mappings()]
    return []


class StoreConn:
    """A thin handle over a SQLAlchemy connection.

    The ``query_read`` / ``query_write`` split is naming only: it documents
    intent at the call site, and Postgres needs no routing hint.
    """

    def __init__(self, connection: Connection | None = None) -> None:
        self._connection = connection

    def query(
        self, statement: Any, parameters: dict[str, Any] | None = None, **_: Any
    ) -> list[dict[str, Any]]:
        compiled = text(statement) if isinstance(statement, str) else statement
        if self._connection is not None:
            return _rows(self._connection.execute(compiled, parameters or {}))
        # No open transaction: one autocommitted statement, connection returned
        # to the pool immediately. This is why a multi-statement write that
        # must be all-or-nothing has to go through write_transaction().
        with (
            get_engine()
            .connect()
            .execution_options(isolation_level="AUTOCOMMIT") as connection
        ):
            return _rows(connection.execute(compiled, parameters or {}))

    def query_read(
        self, statement: Any, parameters: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        return self.query(statement, parameters)

    def query_write(
        self, statement: Any, parameters: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        return self.query(statement, parameters)

    def begin_nested(self) -> NestedTransaction:
        """Open a SAVEPOINT on this handle's transaction.

        Raises:
            RuntimeError: the handle holds no connection, so there is no
                transaction to nest in. :func:`store` returns such a handle
                outside :func:`write_transaction`.
        """
        if self._connection is None:
            raise RuntimeError("a SAVEPOINT needs an open write_transaction()")
        return self._connection.begin_nested()


def store() -> StoreConn:
    """Return the active transaction, or an autocommitting handle."""
    active = _active.get()
    return active if active is not None else StoreConn()


def in_write_transaction() -> bool:
    """Whether :func:`store` queries here run inside :func:`write_transaction`."""
    return _active.get() is not None


class WriteTransaction:
    """Phase signal for one :func:`write_transaction` block.

    ``commit_attempted`` flips immediately before the commit call.
    An exception with it still false is pre-commit: the block
    rolled back and a retry starts from the same state. An
    exception after it flips is ambiguous: the commit may have
    landed and only its acknowledgment was lost, so a caller whose
    work is keyed by name must not blindly run it again. Nested
    blocks share the outermost signal, since they share its commit.
    """

    def __init__(self) -> None:
        self.commit_attempted = False


_active_transaction: ContextVar[WriteTransaction | None] = ContextVar(
    "_active_write_transaction", default=None
)


@contextmanager
def write_transaction() -> Iterator[WriteTransaction]:
    """Run every :func:`store` query in the block in one transaction.

    Commits on clean exit, rolls back on any exception. Nesting reuses the
    outermost transaction so the whole block stays a single unit of work —
    ``model_interchange``'s import depends on this. Yields the
    :class:`WriteTransaction` phase signal for callers that must tell
    a pre-commit failure from a lost commit acknowledgment.
    """
    active = _active_transaction.get()
    if _active.get() is not None and active is not None:
        yield active
        return

    with get_engine().connect() as connection:
        transaction = connection.begin()
        state = WriteTransaction()
        token = _active.set(StoreConn(connection))
        state_token = _active_transaction.set(state)
        try:
            yield state
        except BaseException:
            transaction.rollback()
            raise
        else:
            state.commit_attempted = True
            transaction.commit()
        finally:
            _active.reset(token)
            _active_transaction.reset(state_token)


@contextmanager
def savepoint() -> Iterator[None]:
    """Run the block as a unit that may fail on its own.

    Inside :func:`write_transaction` the block runs under a SAVEPOINT: an
    exception rolls back only the block's statements and the outer transaction
    stays usable, where Postgres would otherwise refuse every later statement
    of the aborted transaction. Outside one, the block is a
    :func:`write_transaction` of its own. The exception is re-raised either
    way; a caller that swallows it may carry on writing.
    """
    active = _active.get()
    if active is None:
        with write_transaction():
            yield
        return
    with active.begin_nested():
        yield
