# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A vector search that can't reach Postgres raises instead of finding nothing (#1016)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any
from unittest.mock import patch

import asyncpg
import pytest

from auto_ontology.vdb.postgres import PostgresVDB, dispose_engine


class _FailingStore:
    def __init__(self, exc: BaseException) -> None:
        self._exc = exc

    def similarity_search_with_score_by_vector(self, **kwargs: Any) -> list:
        raise self._exc


@pytest.fixture(autouse=True)
def _no_shared_engine_left_behind() -> Iterator[None]:
    """``retrieval`` builds the process-wide engine from this module's dummy
    URL; later tests would reuse it."""
    yield
    dispose_engine()


def _vdb() -> PostgresVDB:
    return PostgresVDB(connection_string="postgresql://u:p@localhost:1/db")


def test_an_outage_is_raised_not_returned_as_no_matches() -> None:
    store = _FailingStore(asyncpg.exceptions.TooManyConnectionsError("too many"))
    with patch.object(PostgresVDB, "_get_store", return_value=store):
        with pytest.raises(asyncpg.exceptions.TooManyConnectionsError):
            _vdb().retrieval([[0.1, 0.2]])


def test_another_search_error_still_returns_empty_results() -> None:
    store = _FailingStore(ValueError("bad filter"))
    with patch.object(PostgresVDB, "_get_store", return_value=store):
        assert _vdb().retrieval([[0.1], [0.2]]) == [[], []]
