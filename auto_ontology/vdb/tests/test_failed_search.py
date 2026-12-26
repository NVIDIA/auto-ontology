# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A search that failed can be told from one that found nothing."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import pytest

import auto_ontology.vdb.postgres as pg
from auto_ontology.vdb.postgres import PostgresVDB, VectorSearchError


class _Unreachable:
    def similarity_search_with_score_by_vector(self, **_kwargs: Any) -> list:
        raise OSError("connection lost")


def test_a_failed_search_has_no_hits_unless_strict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vdb = PostgresVDB(connection_string="postgresql://unused")
    monkeypatch.setattr(vdb, "_get_store", _Unreachable)
    # A search would open the pool that the whole process shares.
    monkeypatch.setattr(pg, "_engine_in_use", lambda _url: nullcontext())

    assert vdb.retrieval([[0.1], [0.2]]) == [[], []]
    with pytest.raises(VectorSearchError, match="connection lost"):
        vdb.retrieval([[0.1]], strict=True)
