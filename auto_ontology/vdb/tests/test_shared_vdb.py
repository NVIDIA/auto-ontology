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
    with patch.object(vdb, "_postgres_vdb", side_effect=_build):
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


@pytest.mark.parametrize(
    "build",
    [
        lambda: vdb.shared_vdb(vdb.CONVERSATION_VDB_COLLECTION),
        lambda: vdb.get_conversation_vdb(database_name="pagila"),
        lambda: vdb.get_conversation_semantic_vdb(database_name="pagila"),
        lambda: vdb.get_one_hop_path_vdb(database_name="pagila"),
    ],
    ids=["shared", "turns", "nodes", "paths"],
)
def test_conversation_stores_stay_on_pgvector_with_elasticsearch_set(
    build: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Their writes upsert and delete per conversation, and their searches pass
    # a query vector: only the pgvector store does those.
    monkeypatch.setenv("VDB_BACKEND", "elasticsearch")
    vdb.shared_vdb.cache_clear()
    with (
        patch.object(vdb, "get_postgres_connection_string", return_value="pg://"),
        patch.object(vdb, "PostgresVDB", return_value="pg") as postgres,
        patch.object(vdb, "ElasticsearchVDB") as elasticsearch,
    ):
        assert build() == "pg"
    vdb.shared_vdb.cache_clear()
    postgres.assert_called_once()
    elasticsearch.assert_not_called()
