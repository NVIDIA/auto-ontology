# SPDX-FileCopyrightText: Copyright (c) 2026 Christos Delivorias
# SPDX-License-Identifier: Apache-2.0

"""The vector column width follows the embedding model, set by EMBED_DIMENSIONS."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Iterator

import psycopg
import pytest
from psycopg import sql

from auto_ontology.infra.postgres import get_postgres_connection_string
from auto_ontology.vdb.postgres import PostgresVDB

logger = logging.getLogger(__name__)

_DSN = "postgresql://user:pass@localhost:5432/db"


def test_defaults_to_2048_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EMBED_DIMENSIONS", raising=False)

    assert PostgresVDB(connection_string=_DSN).vector_size == 2048


def test_reads_embed_dimensions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBED_DIMENSIONS", "1024")

    assert PostgresVDB(connection_string=_DSN).vector_size == 1024


def test_explicit_vector_size_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBED_DIMENSIONS", "1024")

    assert PostgresVDB(connection_string=_DSN, vector_size=768).vector_size == 768


@pytest.mark.parametrize(
    "value", ["abc", "0", "-5", "1024.5", "1_024", "+1024", "\u0661\u0660\u0662\u0664"]
)
def test_rejects_invalid_value(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("EMBED_DIMENSIONS", value)

    with pytest.raises(ValueError, match="EMBED_DIMENSIONS"):
        PostgresVDB(connection_string=_DSN)


def test_accepts_the_widest_indexable_size(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBED_DIMENSIONS", "4000")

    assert PostgresVDB(connection_string=_DSN).vector_size == 4000


def test_rejects_a_size_the_hnsw_index_cannot_hold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # pgvector's HNSW index over halfvec stops at 4000 dimensions. A wider
    # column would ingest, fail to index, and make every search a sequential
    # scan with only a logged warning.
    monkeypatch.setenv("EMBED_DIMENSIONS", "4001")

    with pytest.raises(ValueError, match="4000"):
        PostgresVDB(connection_string=_DSN)


@pytest.fixture
def collection() -> Iterator[str]:
    """A collection name in the vdb schema, dropped afterwards."""
    dsn = get_postgres_connection_string()
    try:
        psycopg.connect(dsn, connect_timeout=3).close()
    except Exception as exc:  # noqa: BLE001 -- no database, nothing to assert
        logger.warning("postgres not reachable", exc_info=True)
        pytest.skip(f"postgres not reachable: {exc}")
    name = f"probe_{uuid.uuid4().hex[:8]}"
    yield name
    with psycopg.connect(dsn) as conn:
        conn.execute(
            sql.SQL("DROP TABLE IF EXISTS {}").format(sql.Identifier("vdb", name))
        )


def _store(collection: str, size: int) -> PostgresVDB:
    return PostgresVDB(
        connection_string=get_postgres_connection_string(),
        collection_name=collection,
        schema_name="vdb",
        vector_size=size,
    )


def test_a_table_of_another_width_is_refused_with_its_width(collection: str) -> None:
    # Without this, every later write fails with a pgvector dimension error
    # that names neither the setting nor the table.
    _store(collection, 4).create_index()

    with pytest.raises(
        ValueError, match=r"vdb\.probe_\w+ holds 4-wide .*EMBED_DIMENSIONS is 8"
    ):
        _store(collection, 8).create_index()


def test_a_table_of_the_same_width_is_reused(collection: str) -> None:
    _store(collection, 4).create_index()

    assert _store(collection, 4).create_index() == collection
