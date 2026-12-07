# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Embedding configuration must reach collection creation without resizing data."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

from auto_ontology.vdb import postgres
from auto_ontology.vdb.postgres import PostgresVDB


@pytest.fixture
def bedrock_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBED_PROVIDER", "bedrock")
    monkeypatch.delenv("BEDROCK_EMBED_DIMENSIONS", raising=False)


def _vdb(**kwargs: Any) -> PostgresVDB:
    return PostgresVDB(
        connection_string="postgresql://unused", collection_name="terms", **kwargs
    )


@pytest.mark.parametrize("configured", [None, "1024"])
def test_new_collections_use_the_embedding_dimensions(
    bedrock_env: None, monkeypatch: pytest.MonkeyPatch, configured: str | None
) -> None:
    if configured:
        monkeypatch.setenv("BEDROCK_EMBED_DIMENSIONS", configured)
    vdb = _vdb()
    engine = MagicMock()
    monkeypatch.setattr(vdb, "_get_engine", lambda: engine)
    monkeypatch.setattr(vdb, "_table_exists", lambda: False)
    monkeypatch.setattr(vdb, "_ensure_schema", MagicMock())
    monkeypatch.setattr(vdb, "_create_vector_index", MagicMock())
    monkeypatch.setattr(postgres.PGVectorStore, "create_sync", MagicMock())

    vdb._get_store()

    expected = int(configured) if configured else 1536
    assert vdb.vector_size == expected
    assert engine.init_vectorstore_table.call_args.kwargs["vector_size"] == expected


@pytest.mark.parametrize("size", [None, 256])
def test_explicit_vector_size_is_preserved(
    bedrock_env: None, monkeypatch: pytest.MonkeyPatch, size: int | None
) -> None:
    monkeypatch.setenv("BEDROCK_EMBED_DIMENSIONS", "invalid")

    assert _vdb(vector_size=size).vector_size == size


def test_nvidia_keeps_its_existing_collection_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EMBED_PROVIDER", "nvidia")
    monkeypatch.setenv("BEDROCK_EMBED_DIMENSIONS", "1024")

    assert _vdb().vector_size == 2048


@pytest.mark.parametrize("stored_size", [1536, 2048])
def test_existing_collections_are_checked_without_altering_vectors(
    bedrock_env: None, monkeypatch: pytest.MonkeyPatch, stored_size: int
) -> None:
    vdb = _vdb()
    engine = MagicMock()
    connection = MagicMock()
    cursor = (
        connection.__enter__.return_value.cursor.return_value.__enter__.return_value
    )
    cursor.fetchone.return_value = (stored_size,)
    monkeypatch.setattr(postgres.psycopg, "connect", lambda _url: connection)
    monkeypatch.setattr(vdb, "_get_engine", lambda: engine)
    monkeypatch.setattr(vdb, "_table_exists", lambda: True)
    create = MagicMock()
    monkeypatch.setattr(postgres.PGVectorStore, "create_sync", create)

    if stored_size == 2048:
        with pytest.raises(ValueError, match="2048.*1536.*Rebuild"):
            vdb._get_store()
        create.assert_not_called()
    else:
        assert vdb._get_store() is create.return_value
    engine.init_vectorstore_table.assert_not_called()
    cursor.execute.assert_called_once()
    assert cursor.execute.call_args.args[0].strip().startswith("SELECT")
    assert cursor.execute.call_args.args[1] == ("public", "terms")
