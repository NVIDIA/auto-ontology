# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in benchmark: existing add_embeddings vs COPY + upsert.

Run with a real database::

    RUN_VDB_WRITE_BENCHMARK=1 pytest -s \
        auto_ontology/vdb/tests/test_write_benchmark.py

Optional environment variables:

* ``VDB_BENCH_N`` — rows to write (default ``1000``)
* ``VDB_BENCH_DIM`` — vector dimension (default ``1024``)
* ``VDB_BENCH_OLD_BATCH`` — old path batch size (default ``500``)
* ``VDB_BENCH_NEW_BATCH`` — new path COPY chunk size (default ``N``)

The test only asserts that both paths wrote the expected number of rows.
Speed is reported, not asserted, because CI hardware and database load vary.
"""

from __future__ import annotations

import logging
import math
import os
import time
import uuid
from typing import Any

import psycopg
import pytest
from psycopg import sql

from auto_ontology.env import load_env
from auto_ontology.infra.postgres import get_postgres_connection_string
from auto_ontology.vdb.postgres import PostgresVDB, _row_id

_DEFAULT_ROWS = 1000
_DEFAULT_DIMENSIONS = 1024
logger = logging.getLogger(__name__)


def _make_rows(
    n: int, dimensions: int
) -> tuple[
    list[str],
    list[dict[str, Any]],
    list[str | None],
    list[list[float]],
    list[list[dict[str, Any]]],
]:
    """Build identical data for both write paths."""
    metas: list[dict] = []
    ids: list[str] = []
    vectors: list[list[float]] = []
    texts: list[str] = []
    records: list[list[dict]] = []

    for index in range(n):
        metadata = {
            "id": f"bench-{index}",
            "database_name": "bench",
            "label": "Table",
            "name": f"table-{index}",
        }
        vector = [0.0] * dimensions
        vector[index % dimensions] = 1.0
        text = f"bench row {index}"
        metas.append(metadata)
        ids.append(_row_id(metadata))
        vectors.append(vector)
        texts.append(text)
        records.append(
            [
                {
                    "document_type": "text",
                    "content": text,
                    "metadata": {**metadata, "embedding": vector},
                }
            ]
        )

    return texts, metas, ids, vectors, records


def _drop_tables(connection_string: str, names: list[str]) -> None:
    with psycopg.connect(connection_string) as conn:
        with conn.cursor() as cur:
            for name in names:
                cur.execute(
                    sql.SQL("DROP TABLE IF EXISTS {}").format(
                        sql.Identifier("vdb", name)
                    )
                )
        conn.commit()


@pytest.mark.skipif(
    os.environ.get("RUN_VDB_WRITE_BENCHMARK") != "1",
    reason="set RUN_VDB_WRITE_BENCHMARK=1 to run the write benchmark",
)
def test_copy_upsert_markdown_benchmark() -> None:
    load_env()
    try:
        connection_string = get_postgres_connection_string()
    except Exception as exc:  # noqa: BLE001 — no database configuration
        logger.warning("postgres write benchmark unavailable", exc_info=True)
        pytest.skip(f"postgres not configured: {exc}")

    try:
        with psycopg.connect(connection_string, connect_timeout=5) as conn:
            conn.execute("select 1")
    except Exception as exc:  # noqa: BLE001 — no database, nothing to benchmark
        logger.warning("postgres write benchmark unavailable", exc_info=True)
        pytest.skip(f"postgres not reachable: {exc}")

    n = int(os.environ.get("VDB_BENCH_N", str(_DEFAULT_ROWS)))
    dimensions = int(os.environ.get("VDB_BENCH_DIM", str(_DEFAULT_DIMENSIONS)))
    old_batch = int(os.environ.get("VDB_BENCH_OLD_BATCH", "500"))
    new_batch = int(os.environ.get("VDB_BENCH_NEW_BATCH", str(n)))
    if n < 1 or dimensions < 1 or old_batch < 1 or new_batch < 1:
        pytest.skip("benchmark sizes must be positive")

    suffix = uuid.uuid4().hex[:8]
    old_name = f"bench_old_{suffix}"
    new_name = f"bench_new_{suffix}"
    old_vdb = PostgresVDB(
        connection_string=connection_string,
        collection_name=old_name,
        schema_name="vdb",
        vector_size=dimensions,
    )
    new_vdb = PostgresVDB(
        connection_string=connection_string,
        collection_name=new_name,
        schema_name="vdb",
        vector_size=dimensions,
    )

    texts, metas, ids, vectors, records = _make_rows(n, dimensions)

    try:
        old_store = old_vdb._get_store()
        new_vdb._get_store()

        before_started = time.perf_counter()
        for start in range(0, n, old_batch):
            end = min(start + old_batch, n)
            old_store.add_embeddings(
                texts=texts[start:end],
                embeddings=vectors[start:end],
                metadatas=metas[start:end],
                ids=ids[start:end],
            )
        before_seconds = time.perf_counter() - before_started

        after_started = time.perf_counter()
        inserted = new_vdb.write_to_index(
            records,
            upsert=True,
            batch_size=new_batch,
        )
        after_seconds = time.perf_counter() - after_started

        with psycopg.connect(connection_string) as conn:
            old_count = conn.execute(
                sql.SQL("SELECT count(*) FROM {}").format(
                    sql.Identifier("vdb", old_name)
                )
            ).fetchone()[0]
            new_count = conn.execute(
                sql.SQL("SELECT count(*) FROM {}").format(
                    sql.Identifier("vdb", new_name)
                )
            ).fetchone()[0]

        before_rate = n / before_seconds if before_seconds else float("inf")
        after_rate = n / after_seconds if after_seconds else float("inf")
        speedup = before_seconds / after_seconds if after_seconds else float("inf")
        improvement = (
            (after_rate / before_rate - 1) * 100 if before_rate else float("inf")
        )
        speedup_text = (
            f"`~{speedup:.1f}x` faster" if math.isfinite(speedup) else "not measurable"
        )
        improvement_text = (
            f"`+{improvement:,.0f}%`"
            if math.isfinite(improvement)
            else "not measurable"
        )

        assert old_count == n
        assert new_count == n
        assert inserted == n

        table = f"""| Metric | Before (Existing) | After (`COPY` in This PR) | Improvement |
| :--- | :--- | :--- | :--- |
| Batch size (`N` vectors) | `{n:,}` | `{n:,}` | n/a |
| Total ingestion time | `{before_seconds:.2f}s` | `{after_seconds:.2f}s` | {speedup_text} |
| Throughput | `{before_rate:,.0f}` rows/s | `{after_rate:,.0f}` rows/s | {improvement_text} |"""

        print(
            f"\nVDB write benchmark (N={n:,}, dim={dimensions}, "
            f"old_batch={old_batch}, new_batch={new_batch})\n",
            flush=True,
        )
        print(table, flush=True)
    finally:
        old_vdb.close()
        new_vdb.close()
        _drop_tables(connection_string, [old_name, new_name])
