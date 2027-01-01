# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A build that can't reach Postgres fails instead of finishing damaged (#553).

At the server's connection limit, the handlers that log and skip a failed
column-description refresh or re-embed also skipped the "too many clients"
error, and the build finished with missing semantic FKs and stale embeddings.
They now re-raise it, so the table fails and the pass is recorded as failed.
Other errors are still logged and skipped.
"""

from __future__ import annotations

from unittest.mock import patch

import psycopg
import pytest
import sqlalchemy.exc

from auto_ontology.semantic import deterministic, unmatched_fks


def _too_many_clients() -> sqlalchemy.exc.OperationalError:
    return sqlalchemy.exc.OperationalError(
        "SELECT 1",
        {},
        psycopg.OperationalError(
            "connection failed: FATAL:  sorry, too many clients already"
        ),
    )


def _describe(refresh_error: BaseException) -> list[str]:
    columns = [{"id": "c1", "name": "amt"}]
    with (
        patch.object(
            deterministic,
            "_generate_column_descriptions",
            return_value={"amt": "Order amount"},
        ),
        patch.object(deterministic, "store_column_descriptions", return_value={"c1"}),
        patch.object(
            deterministic, "refresh_catalog_embeddings", side_effect=refresh_error
        ),
    ):
        return deterministic.fill_missing_column_descriptions("t1", columns)


def test_a_refresh_that_cant_reach_the_vector_store_is_raised() -> None:
    """This handler logged the 49 failed refreshes in the issue."""
    with pytest.raises(sqlalchemy.exc.OperationalError):
        _describe(_too_many_clients())


def test_a_refresh_that_fails_for_another_reason_is_still_logged() -> None:
    assert _describe(RuntimeError("embedding endpoint returned 500")) == ["amt"]


def _attach(table_error: BaseException) -> int:
    with (
        patch.object(
            unmatched_fks,
            "find_unlinked_fk_columns",
            return_value=[
                {"id": "c1", "table_id": "t1", "name": "a"},
                {"id": "c2", "table_id": "t2", "name": "b"},
            ],
        ),
        patch.object(unmatched_fks, "is_flag_enabled", return_value=False),
        patch.object(unmatched_fks, "_attach_table", side_effect=[table_error, 1]),
    ):
        return unmatched_fks.attach_unmatched_fk_columns("db")


def test_an_outage_fails_the_unmatched_fk_stage() -> None:
    with pytest.raises(sqlalchemy.exc.OperationalError):
        _attach(_too_many_clients())


def test_another_table_error_is_skipped_by_the_unmatched_fk_stage() -> None:
    assert _attach(ValueError("bad description")) == 1
