# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A per-call store must give its connections back when the call ends (#553).

A catalog build creates a ``PostgresVDB`` per table, on worker threads, and drops
it. Dropped there, the store's pool was not disposed: 40 such calls from 8
threads left 22 idle connections open after the threads had exited, and two
builds sharing a server exhausted ``max_connections``. Using the store as a
context manager closes it deterministically, so the count returns to where it
started.
"""

from __future__ import annotations

import os
import threading
import time
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock

import psycopg
import pytest

from auto_ontology.infra.postgres import get_postgres_connection_string
from auto_ontology.vdb import VDB_SCHEMA
from auto_ontology.vdb.postgres import PostgresVDB
from auto_ontology.vdb.records import write_embedded_rows

_DIMENSIONS = 2048
_CALLS = 24
_WORKERS = 8


def _client_connections(conn: psycopg.Connection) -> int:
    row = conn.execute(
        "SELECT count(*) FROM pg_stat_activity "
        "WHERE datname = current_database() AND backend_type = 'client backend' "
        "AND pid <> pg_backend_pid()"
    ).fetchone()
    return int(row[0]) if row else 0


@pytest.fixture
def probe() -> Iterator[tuple[psycopg.Connection, str]]:
    """A throwaway collection, and a connection to count the others with."""
    try:
        conn = psycopg.connect(
            get_postgres_connection_string(), connect_timeout=3, autocommit=True
        )
    except psycopg.OperationalError as exc:
        pytest.skip(f"postgres not reachable: {exc}")
    collection = f"pool_probe_{uuid.uuid4().hex[:8]}"
    try:
        yield conn, collection
    finally:
        conn.execute(f'DROP TABLE IF EXISTS {VDB_SCHEMA}."{collection}"')
        conn.close()


def test_closing_each_store_returns_its_connections(
    probe: tuple[psycopg.Connection, str],
) -> None:
    conn, collection = probe

    def one_call(index: int) -> None:
        with PostgresVDB(
            connection_string=get_postgres_connection_string(),
            collection_name=collection,
            schema_name=VDB_SCHEMA,
        ) as vdb:
            node_id = f"probe-{index}"
            write_embedded_rows(
                vdb,
                [
                    {
                        "text": "pool lifecycle probe",
                        "metadata": {
                            "id": node_id,
                            "label": "Column",
                            "embedding": [0.001] * _DIMENSIONS,
                        },
                    }
                ],
            )
            vdb.delete_by_id(node_id)

    # The first write creates the collection; doing that concurrently races.
    one_call(-1)
    before = _client_connections(conn)
    with ThreadPoolExecutor(_WORKERS) as pool:
        list(pool.map(one_call, range(_CALLS)))

    assert _client_connections(conn) == before


def test_the_context_manager_closes_the_store() -> None:
    vdb = PostgresVDB(connection_string="postgresql://unused")
    vdb.close = MagicMock()  # type: ignore[method-assign]

    with vdb as entered:
        assert entered is vdb
        vdb.close.assert_not_called()

    vdb.close.assert_called_once_with()


def test_workers_sharing_a_store_build_one_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Semantic FK resolution shares one store across its workers.

    Each engine built is a pool, and ``close()`` disposes only the one the
    store keeps, so a second engine built by a racing worker would stay open.
    """
    import auto_ontology.vdb.postgres as mod

    built: list[object] = []
    all_waiting = threading.Barrier(_WORKERS)

    def _slow_engine(*args: object, **kwargs: object) -> object:
        engine = object()
        built.append(engine)
        time.sleep(0.05)  # let the other workers reach the check meanwhile
        return engine

    monkeypatch.setattr(mod.PGEngine, "from_connection_string", _slow_engine)
    monkeypatch.setattr(mod, "_instrument_engine", lambda engine: None)
    vdb = PostgresVDB(connection_string="postgresql://unused")

    def first_use(_: int) -> object:
        all_waiting.wait()
        return vdb._get_engine()

    with ThreadPoolExecutor(max_workers=_WORKERS) as pool:
        engines = list(pool.map(first_use, range(_WORKERS)))

    assert len(built) == 1
    assert all(engine is built[0] for engine in engines)


def test_build_writes_share_one_pool(
    probe: tuple[psycopg.Connection, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """40 per-table refreshes from 8 threads, as a build makes them (#553).

    Through ``refresh_catalog_embeddings`` and the shared store it writes to:
    one store is built, the connections it holds stay within one pool's bound
    however many calls run, and disposing it returns them all.
    """
    import pandas as pd

    import auto_ontology.vdb as vdb_module
    from auto_ontology.utils import catalog_reembed

    conn, collection = probe
    built: list[str] = []
    real_get_vdb = vdb_module.get_vdb

    def counting_get_vdb(**kwargs: object) -> PostgresVDB:
        built.append(str(kwargs["collection_name"]))
        return real_get_vdb(**kwargs)  # type: ignore[arg-type]

    def one_table(index: int) -> tuple[pd.DataFrame, pd.DataFrame, str]:
        tables = pd.DataFrame(
            [
                {
                    "id": f"t{index}",
                    "table_name": f"t{index}",
                    "table_schema": "main",
                    "description": "",
                }
            ]
        )
        columns = pd.DataFrame(
            [
                {
                    "id": f"c{index}",
                    "table_name": f"t{index}",
                    "table_schema": "main",
                    "column_name": "id",
                    "data_type": "INTEGER",
                    "description": "",
                    "sample_values": [],
                }
            ]
        )
        return tables, columns, "pool_probe"

    def embedded(rows: list[dict], *_: object, **__: object) -> list[dict]:
        for row in rows:
            row["metadata"]["embedding"] = [0.001] * _DIMENSIONS
        return rows

    vdb_module._shared.clear()
    monkeypatch.setattr(vdb_module, "get_vdb", counting_get_vdb)
    monkeypatch.setattr(catalog_reembed, "DATA_VDB_COLLECTION", collection)
    monkeypatch.setattr(
        catalog_reembed, "fetch_parent_table_id_for_column", lambda _: None
    )
    monkeypatch.setattr(
        catalog_reembed,
        "fetch_tables_and_columns_by_node_ids",
        lambda ids: one_table(int(ids[0][1:])),
    )
    monkeypatch.setattr(catalog_reembed, "get_embed_params", lambda: MagicMock())
    monkeypatch.setattr(catalog_reembed, "stamp_embed_model", lambda *_: None)
    monkeypatch.setattr(catalog_reembed, "embed_rows", embedded)

    def one_call(index: int) -> None:
        catalog_reembed.refresh_catalog_embeddings([f"t{index}"])

    pool_bound = int(os.environ.get("AUTO_ONTOLOGY_VDB_POOL_SIZE", "10")) + int(
        os.environ.get("AUTO_ONTOLOGY_VDB_MAX_OVERFLOW", "10")
    )
    before = _client_connections(conn)
    try:
        # The first write creates the collection; doing that concurrently races.
        one_call(0)
        with ThreadPoolExecutor(_WORKERS) as pool:
            list(pool.map(one_call, range(1, 41)))

        assert built == [collection]
        assert _client_connections(conn) - before <= pool_bound
    finally:
        vdb_module.close_shared_vdbs()
    assert _client_connections(conn) == before
