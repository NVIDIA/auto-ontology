# SPDX-FileCopyrightText: Copyright (c) 2026 Chen Li
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest

from auto_ontology.vdb.postgres import PostgresVDB


def test_vector_size_reads_embedding_dimensions_from_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EMBEDDING_DIMENSIONS", "1024")

    store = PostgresVDB(
        connection_string="postgresql://user:password@localhost:5432/db",
    )

    assert store.vector_size == 1024


@pytest.mark.parametrize("value", ["", "unknown", "0", "-2", "16001"])
def test_invalid_embedding_dimensions_name_the_setting(
    value: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EMBEDDING_DIMENSIONS", value)

    store = PostgresVDB(
        connection_string="postgresql://user:password@localhost:5432/db"
    )

    with pytest.raises(ValueError, match="EMBEDDING_DIMENSIONS must be an integer"):
        _ = store.vector_size
