# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A search that failed can be told from one that found nothing."""

from __future__ import annotations

from typing import Any

import pytest

from auto_ontology.infra.postgres import get_postgres_connection_string
from auto_ontology.vdb.postgres import PostgresVDB, VectorSearchError


class _Unreachable:
    def similarity_search_with_score_by_vector(self, **_kwargs: Any) -> list:
        raise OSError("connection lost")


def test_a_failed_search_has_no_hits_unless_strict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The real address, though nothing connects to it: a search opens the pool the
    # whole process shares, and later tests would search the host named here.
    vdb = PostgresVDB(connection_string=get_postgres_connection_string())
    monkeypatch.setattr(vdb, "_get_store", _Unreachable)

    assert vdb.retrieval([[0.1], [0.2]]) == [[], []]
    with pytest.raises(VectorSearchError, match="connection lost"):
        vdb.retrieval([[0.1]], strict=True)
