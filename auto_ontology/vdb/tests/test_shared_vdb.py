# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Search stores are built once per collection, not once per query."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

import auto_ontology.vdb as vdb


@pytest.fixture
def built() -> Iterator[list[str]]:
    collections: list[str] = []

    def _build(**kwargs: Any) -> object:
        collections.append(kwargs["collection_name"])
        return object()

    vdb._shared.clear()
    with patch.object(vdb, "get_vdb", side_effect=_build):
        yield collections
    vdb._shared.clear()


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


def test_closing_a_shared_store_leaves_it_open() -> None:
    """Every caller in the process uses it, so none of them may close it."""
    from auto_ontology.vdb.postgres import PostgresVDB

    store = PostgresVDB(connection_string="postgresql://unused", shared=True)
    store.dispose = MagicMock()  # type: ignore[method-assign]

    store.close()
    with store:
        pass

    store.dispose.assert_not_called()


def test_a_store_a_call_owns_is_still_closed() -> None:
    from auto_ontology.vdb.postgres import PostgresVDB

    store = PostgresVDB(connection_string="postgresql://unused")
    store.dispose = MagicMock()  # type: ignore[method-assign]

    with store:
        pass

    store.dispose.assert_called_once_with()


def test_close_shared_vdbs_disposes_every_shared_store() -> None:
    vdb._shared.clear()
    try:
        first = vdb.shared_vdb(vdb.DATA_VDB_COLLECTION)
        second = vdb.shared_vdb(vdb.SEMANTIC_VDB_COLLECTION)
        for store in (first, second):
            store.dispose = MagicMock()  # type: ignore[method-assign]

        vdb.close_shared_vdbs()

        first.dispose.assert_called_once_with()
        second.dispose.assert_called_once_with()
        # A later caller gets a fresh store rather than a disposed one.
        assert vdb.shared_vdb(vdb.DATA_VDB_COLLECTION) is not first
    finally:
        vdb._shared.clear()
