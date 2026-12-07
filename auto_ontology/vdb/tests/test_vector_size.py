# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The vector column width follows the embedding model, set by EMBED_DIMENSIONS."""

from __future__ import annotations

import pytest

from auto_ontology.vdb.postgres import PostgresVDB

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


@pytest.mark.parametrize("value", ["abc", "0", "-5", "1024.5"])
def test_rejects_invalid_value(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("EMBED_DIMENSIONS", value)

    with pytest.raises(ValueError, match="EMBED_DIMENSIONS"):
        PostgresVDB(connection_string=_DSN)
