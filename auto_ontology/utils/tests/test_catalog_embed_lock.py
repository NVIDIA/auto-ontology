# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Two syncs of one database never run at once; two databases do not wait.

Needs Postgres, as the vector-store tests do.
"""

from __future__ import annotations

import psycopg

from auto_ontology.infra.postgres import get_postgres_connection_string
from auto_ontology.utils.catalog_embed_sync import _database_lock, _lock_key


def _try_lock(conn: psycopg.Connection, database_name: str) -> bool:
    row = conn.execute(
        "SELECT pg_try_advisory_lock(%s)", (_lock_key(database_name),)
    ).fetchone()
    return bool(row[0])


def test_a_second_sync_of_the_same_database_is_held_off_until_the_first_ends() -> None:
    with psycopg.connect(get_postgres_connection_string(), autocommit=True) as other:
        with _database_lock("shop"):
            assert _try_lock(other, "shop") is False
            assert _try_lock(other, "another") is True
        # The lock went with the first sync's connection.
        assert _try_lock(other, "shop") is True


def test_the_key_is_stable_and_fits_a_bigint() -> None:
    assert _lock_key("shop") == _lock_key("shop")
    assert _lock_key("shop") != _lock_key("shop2")
    assert -(2**63) <= _lock_key("shop") < 2**63
