# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Search stores are built once per collection, not once per query."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any
from unittest.mock import patch

import pytest

import auto_ontology.vdb as vdb


@pytest.fixture
def built() -> Iterator[list[str]]:
    collections: list[str] = []

    def _build(**kwargs: Any) -> object:
        collections.append(kwargs["collection_name"])
        return object()

    vdb.shared_vdb.cache_clear()
    with patch.object(vdb, "get_vdb", side_effect=_build):
        yield collections
    vdb.shared_vdb.cache_clear()


def test_repeated_searches_share_one_store(built: list[str]) -> None:
    first = vdb.shared_vdb(vdb.CONVERSATION_VDB_COLLECTION)
    again = vdb.shared_vdb(vdb.CONVERSATION_VDB_COLLECTION)

    assert first is again
    assert built == [vdb.CONVERSATION_VDB_COLLECTION]


def test_each_collection_has_its_own_store(built: list[str]) -> None:
    nodes = vdb.shared_vdb(vdb.CONVERSATION_SEMANTIC_VDB_COLLECTION)
    paths = vdb.shared_vdb(vdb.ONE_HOP_PATH_VDB_COLLECTION)

    assert nodes is not paths
    assert len(built) == 2


def test_postgres_vdb_vector_size_uses_embed_dimensions_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology.vdb.postgres import PostgresVDB

    monkeypatch.setenv("EMBED_DIMENSIONS", "1024")
    store = PostgresVDB(connection_string="postgresql://u:p@localhost:5432/db")
    assert store.vector_size == 1024

    explicit = PostgresVDB(
        connection_string="postgresql://u:p@localhost:5432/db", vector_size=768
    )
    assert explicit.vector_size == 768

    monkeypatch.setenv("EMBED_DIMENSIONS", "   ")
    blank_store = PostgresVDB(connection_string="postgresql://u:p@localhost:5432/db")
    assert blank_store.vector_size == 2048

    monkeypatch.delenv("EMBED_DIMENSIONS")
    default_store = PostgresVDB(connection_string="postgresql://u:p@localhost:5432/db")
    assert default_store.vector_size == 2048


def test_postgres_vdb_rejects_non_positive_embed_dimensions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology.vdb.postgres import PostgresVDB

    monkeypatch.setenv("EMBED_DIMENSIONS", "0")
    with pytest.raises(ValueError, match="EMBED_DIMENSIONS must be positive"):
        PostgresVDB(connection_string="postgresql://u:p@localhost:5432/db")


def test_postgres_vdb_reset_aborts_before_delete_on_dimension_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology.vdb.postgres import PostgresVDB

    deleted: list[str] = []
    monkeypatch.setattr(PostgresVDB, "_existing_vector_size", lambda self: 2048)
    monkeypatch.setattr(
        PostgresVDB,
        "delete_by_database",
        lambda self, db: deleted.append(db) or [],
    )

    # Configured EMBED_DIMENSIONS disagrees with existing table width.
    monkeypatch.setenv("EMBED_DIMENSIONS", "1024")
    with pytest.raises(ValueError, match="does not match configured vector_size=1024"):
        PostgresVDB(
            connection_string="postgresql://u:p@localhost:5432/db",
            database_name="pagila",
            reset=True,
        )
    assert deleted == []

    # Incoming vector width disagrees with existing table width even when config matches.
    monkeypatch.setenv("EMBED_DIMENSIONS", "2048")
    with pytest.raises(ValueError, match="does not match incoming embedding dimension"):
        PostgresVDB(
            connection_string="postgresql://u:p@localhost:5432/db",
            database_name="pagila",
            reset=True,
            expected_vector_size=1024,
        )
    assert deleted == []

    # Matching existing, configured, and incoming dimensions allows reset.
    PostgresVDB(
        connection_string="postgresql://u:p@localhost:5432/db",
        database_name="pagila",
        reset=True,
        expected_vector_size=2048,
    )
    assert deleted == ["pagila"]


def test_postgres_vdb_reset_rejects_incoming_mismatch_before_table_creation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology.vdb.postgres import PostgresVDB

    deleted: list[str] = []
    monkeypatch.setattr(PostgresVDB, "_existing_vector_size", lambda self: None)
    monkeypatch.setattr(
        PostgresVDB,
        "delete_by_database",
        lambda self, db: deleted.append(db) or [],
    )
    monkeypatch.setenv("EMBED_DIMENSIONS", "2048")

    with pytest.raises(ValueError, match="Incoming embedding dimension 1024"):
        PostgresVDB(
            connection_string="postgresql://u:p@localhost:5432/db",
            database_name="pagila",
            reset=True,
            expected_vector_size=1024,
        )
    assert deleted == []
