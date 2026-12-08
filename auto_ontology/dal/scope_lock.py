# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep writes to a scope out while a reset is clearing it.

A reset commits its rows and then deletes vectors by database name, from a
store that cannot join the transaction. Between the two, an upload could
recreate the scope and publish vectors the reset's second half then deletes,
leaving the upload ``ingested`` with nothing for search to find.

:func:`hold_scope` closes that gap: the reset holds an exclusive advisory lock
on the scope across both halves, on a dedicated connection, as a model import
does. A writer takes the shared side with :func:`wait_for_reset` inside its own
transaction, so it waits out a reset in progress and never overlaps one.
Shared on the writer's side, so uploads into one scope do not queue behind each
other; per name, so resets of two scopes do not either. A reset of every scope
takes the global key exclusively, which every writer shares.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import psycopg
from sqlalchemy import text

from auto_ontology.dal import session
from auto_ontology.dal.session import store
from auto_ontology.infra.postgres import get_postgres_connection_string

__all__ = ["hold_scope", "wait_for_reset"]

_ALL_SCOPES_LOCK = 0x414F5253  # AORS: Auto-Ontology reset scope.


def _scope_key(database_name: str) -> str:
    # Lower case because chat and the upload resolver match names that way, and
    # locking two spellings as one only costs an occasional needless wait.
    return f"auto_ontology.scope:{database_name.lower()}"


@contextmanager
def hold_scope(database_name: str | None) -> Iterator[None]:
    """Hold writers out of *database_name*, or every scope, for the block."""
    if session.get_engine().dialect.name != "postgresql":
        yield
        return
    with psycopg.connect(get_postgres_connection_string(), autocommit=True) as conn:
        if database_name is None:
            conn.execute("SELECT pg_advisory_lock(%s)", (_ALL_SCOPES_LOCK,))
        else:
            conn.execute(
                "SELECT pg_advisory_lock_shared(%s), "
                "pg_advisory_lock(hashtextextended(%s, 0))",
                (_ALL_SCOPES_LOCK, _scope_key(database_name)),
            )
        # Closing the connection releases the session locks.
        yield


def wait_for_reset(database_name: str) -> None:
    """Inside a write transaction: wait while a reset is clearing this scope."""
    if session.get_engine().dialect.name != "postgresql":
        return
    store().query_write(
        text(
            "SELECT pg_advisory_xact_lock_shared(:all_scopes), "
            "pg_advisory_xact_lock_shared(hashtextextended(:scope, 0))"
        ),
        {"all_scopes": _ALL_SCOPES_LOCK, "scope": _scope_key(database_name)},
    )
