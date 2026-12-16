# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Every store shares one engine, so one pool, for the whole process (#553).

A catalog build creates a ``PostgresVDB`` per table, on worker threads. With a
pool per store, 40 such calls from 8 threads left 22 idle connections open
after the threads had exited, and two builds sharing a server exhausted
``max_connections``. Stores are now handles on one engine: however many are
built, the connections stay within one pool's bound, and ``dispose_engine``
returns them all.
"""

from __future__ import annotations

import os
import threading
import time
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import psycopg
import pytest

import auto_ontology.vdb.postgres as pg
from auto_ontology.infra.postgres import get_postgres_connection_string
from auto_ontology.vdb import VDB_SCHEMA
from auto_ontology.vdb.postgres import PostgresVDB, dispose_engine
from auto_ontology.vdb.records import write_embedded_rows

_DIMENSIONS = 2048
_CALLS = 40
_WORKERS = 8


class _Embeddings:
    def embed_query(self, text: str) -> list[float]:
        return [0.001] * _DIMENSIONS

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]


def _client_connections(conn: psycopg.Connection) -> int:
    row = conn.execute(
        "SELECT count(*) FROM pg_stat_activity "
        "WHERE datname = current_database() AND backend_type = 'client backend' "
        "AND pid <> pg_backend_pid()"
    ).fetchone()
    return int(row[0]) if row else 0


@pytest.fixture
def probe() -> Iterator[tuple[psycopg.Connection, str]]:
    """A throwaway collection, a connection to count the others, no engine."""
    try:
        conn = psycopg.connect(
            get_postgres_connection_string(), connect_timeout=3, autocommit=True
        )
    except psycopg.OperationalError as exc:
        pytest.skip(f"postgres not reachable: {exc}")
    dispose_engine()
    collection = f"engine_probe_{uuid.uuid4().hex[:8]}"
    try:
        yield conn, collection
    finally:
        dispose_engine()
        conn.execute(f'DROP TABLE IF EXISTS {VDB_SCHEMA}."{collection}"')
        conn.close()


def _store(collection: str) -> PostgresVDB:
    return PostgresVDB(
        connection_string=get_postgres_connection_string(),
        collection_name=collection,
        schema_name=VDB_SCHEMA,
        embeddings=_Embeddings(),
    )


def test_stores_built_per_call_share_one_pool(
    probe: tuple[psycopg.Connection, str],
) -> None:
    """40 calls from 8 threads, each with its own store, as a build makes them.

    Every call races to write first, so the collection is created under
    contention; each also searches, which is what holds pool connections.
    """
    conn, collection = probe
    built: list[object] = []
    real_build = pg._build_engine

    def counting_build(connection_string: str) -> object:
        engine = real_build(connection_string)
        built.append(engine)
        return engine

    def one_call(index: int) -> None:
        store = _store(collection)
        write_embedded_rows(
            store,
            [
                {
                    "text": f"engine probe {index}",
                    "metadata": {
                        "id": f"probe-{index}",
                        "database_name": "engine_probe",
                        "embedding": [0.001] * _DIMENSIONS,
                    },
                }
            ],
        )
        assert store.retrieval([[0.001] * _DIMENSIONS], top_k=1)[0]
        store.close()

    pool_bound = int(os.environ.get("AUTO_ONTOLOGY_VDB_POOL_SIZE", "20")) + int(
        os.environ.get("AUTO_ONTOLOGY_VDB_MAX_OVERFLOW", "10")
    )
    before = _client_connections(conn)
    with patch.object(pg, "_build_engine", side_effect=counting_build):
        with ThreadPoolExecutor(_WORKERS) as pool:
            list(pool.map(one_call, range(_CALLS)))

    assert len(built) == 1
    assert _client_connections(conn) - before <= pool_bound
    rows = conn.execute(f'SELECT count(*) FROM {VDB_SCHEMA}."{collection}"').fetchone()
    assert rows == (_CALLS,)

    dispose_engine()
    deadline = time.monotonic() + 5
    while _client_connections(conn) != before and time.monotonic() < deadline:
        time.sleep(0.05)
    assert _client_connections(conn) == before


def test_closing_a_store_leaves_the_pool_open(
    probe: tuple[psycopg.Connection, str],
) -> None:
    _, collection = probe
    first, second = _store(collection), _store(collection)
    first.create_index()
    engine = second._get_engine()

    first.close()

    assert pg._engine is engine
    assert second._get_store() is not None


def test_a_store_held_across_disposal_moves_to_the_new_engine(
    probe: tuple[psycopg.Connection, str],
) -> None:
    """Rather than reopening a pool on the old engine that nothing disposes."""
    _, collection = probe
    store = _store(collection)
    store.create_index()
    old = store._store_engine

    dispose_engine()
    store._get_store()

    assert store._store_engine is not old
    assert store._store_engine is pg._engine


def test_disposal_waits_for_a_query_in_flight(
    probe: tuple[psycopg.Connection, str],
) -> None:
    _, collection = probe
    store = _store(collection)
    store.create_index()
    released = threading.Event()
    disposed_at: list[float] = []

    def query() -> None:
        with pg._engine_in_use(store.connection_string):
            released.wait(5)

    worker = threading.Thread(target=query)
    worker.start()
    time.sleep(0.1)
    started = time.monotonic()

    def dispose() -> None:
        dispose_engine(timeout=5)
        disposed_at.append(time.monotonic())

    disposer = threading.Thread(target=dispose)
    disposer.start()
    time.sleep(0.3)
    assert pg._engine is not None, "disposed under a running query"
    released.set()
    disposer.join(5)
    worker.join(5)

    assert disposed_at and disposed_at[0] - started >= 0.3
    assert pg._engine is None


def test_disposal_gives_up_waiting_after_its_timeout(
    probe: tuple[psycopg.Connection, str],
) -> None:
    _, collection = probe
    store = _store(collection)
    store.create_index()
    released = threading.Event()

    def query() -> None:
        with pg._engine_in_use(store.connection_string):
            released.wait(5)

    worker = threading.Thread(target=query)
    worker.start()
    time.sleep(0.1)
    started = time.monotonic()
    dispose_engine(timeout=0.2)
    elapsed = time.monotonic() - started
    released.set()
    worker.join(5)

    assert elapsed < 2
    assert pg._engine is None


def test_a_known_table_is_not_checked_again(
    probe: tuple[psycopg.Connection, str],
) -> None:
    _, collection = probe
    _store(collection).create_index()

    with patch.object(pg.psycopg, "connect", side_effect=AssertionError):
        assert _store(collection)._table_exists()


def test_the_fork_reset_clears_what_the_child_cannot_use(
    probe: tuple[psycopg.Connection, str],
) -> None:
    """The engine, both locks, and the event loop PGEngine keeps on its class."""
    _, collection = probe
    _store(collection).create_index()
    parent = pg._engine
    saved = (pg.PGEngine._default_loop, pg.PGEngine._default_thread)
    cond, table_lock = pg._engine_cond, pg._table_creation_lock
    assert parent is not None and saved[0] is not None

    pg._forget_engine_after_fork()
    try:
        assert pg._engine is None
        assert not pg._known_tables
        assert pg._engine_cond is not cond
        assert pg._table_creation_lock is not table_lock
        assert pg.PGEngine._default_loop is None
        assert pg.PGEngine._default_thread is None
    finally:
        # Hand the parent's engine and loop back so the fixture disposes them.
        pg._engine = parent
        pg.PGEngine._default_loop, pg.PGEngine._default_thread = saved


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_a_forked_child_can_search(probe: tuple[psycopg.Connection, str]) -> None:
    """A child forked after the parent's first search runs one of its own.

    Without the reset, the child's engine submits to the parent's event loop,
    whose thread the child does not have, and the search never returns.
    """
    _, collection = probe
    parent_store = _store(collection)
    write_embedded_rows(
        parent_store,
        [
            {
                "text": "fork probe",
                "metadata": {
                    "id": "fork-probe",
                    "database_name": "engine_probe",
                    "embedding": [0.001] * _DIMENSIONS,
                },
            }
        ],
    )
    assert parent_store.retrieval([[0.001] * _DIMENSIONS], top_k=1)[0]

    pid = os.fork()
    if pid == 0:  # pragma: no cover - runs in the child
        code = 1
        try:
            hits = _store(collection).retrieval([[0.001] * _DIMENSIONS], top_k=1)
            code = 0 if hits and hits[0] else 3
        except BaseException:
            code = 2
        finally:
            os._exit(code)

    deadline = time.monotonic() + 30
    status = None
    while time.monotonic() < deadline:
        done, status = os.waitpid(pid, os.WNOHANG)
        if done:
            break
        time.sleep(0.1)
    else:
        os.kill(pid, 9)
        os.waitpid(pid, 0)
        pytest.fail("the forked child's search hung")
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0
