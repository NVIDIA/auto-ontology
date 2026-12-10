# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``get_vdb()`` honours the VDB_VECTOR_SIZE override.

The override exists so deployments can match the pgvector column dimension to
what their embedding endpoint actually emits (e.g. 1024 for OpenAI-compatible
endpoints) without code changes. Unset, the constructor's 2048 default applies.
"""

from __future__ import annotations

import pytest

import auto_ontology.vdb as vdb_module


class _RecordingPostgresVDB:
    """Stands in for PostgresVDB and records the constructor kwargs."""

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs


def _call_get_vdb(monkeypatch: pytest.MonkeyPatch) -> _RecordingPostgresVDB:
    monkeypatch.setattr(vdb_module, "PostgresVDB", _RecordingPostgresVDB)
    monkeypatch.setattr(
        vdb_module,
        "get_postgres_connection_string",
        lambda: "postgresql://user:password@localhost/db",
    )
    vdb = vdb_module.get_vdb()
    assert isinstance(vdb, _RecordingPostgresVDB)
    return vdb


def test_unset_keeps_the_2048_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """With VDB_VECTOR_SIZE unset the constructor sees no override."""
    monkeypatch.delenv("VDB_VECTOR_SIZE", raising=False)
    vdb = _call_get_vdb(monkeypatch)
    assert "vector_size" not in vdb.kwargs


def test_set_passes_the_override_through(monkeypatch: pytest.MonkeyPatch) -> None:
    """With VDB_VECTOR_SIZE set, the integer lands in the constructor kwargs."""
    monkeypatch.setenv("VDB_VECTOR_SIZE", "1024")
    vdb = _call_get_vdb(monkeypatch)
    assert vdb.kwargs["vector_size"] == 1024
