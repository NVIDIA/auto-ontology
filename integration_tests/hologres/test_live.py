# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests against a real Hologres server with isolated, synthetic data."""

from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import os

import psycopg

import pytest

from auto_ontology.connectors.base import StatementTimeout
from auto_ontology.connectors.hologres import HologresSession


def test_connection(hg_url, sandbox, monkeypatch):
    session = HologresSession(hg_url)
    try:
        assert session.database_name == os.environ["HG_DATABASE"]
        assert session.version >= (4, 0)
        assert sandbox.conn.autocommit
        with session._pool.connection() as conn:
            assert conn.autocommit
            assert (
                conn.execute("SELECT hg_version()").fetchone()[0].startswith("Hologres")
            )
        with monkeypatch.context() as m:
            m.setattr(
                "auto_ontology.connectors.hologres._version", lambda _: fail_version()
            )
            with pytest.raises(ValueError, match="version rejected"):
                HologresSession(hg_url)
        with session._pool.connection() as conn:
            assert conn.execute("SELECT 1").fetchone() == (1,)
    finally:
        session.close()
    assert session._pool.closed


def fail_version():
    raise ValueError("version rejected")


def test_read_only_and_timeout(hg_url, sandbox):
    ref = sandbox.create("TABLE", "readonly", "(id bigint)")
    session = HologresSession(hg_url)
    try:
        with session._pool.connection() as conn:
            with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
                conn.execute(f"INSERT INTO {ref} VALUES (1)")
            before = conn.execute("SHOW statement_timeout").fetchone()
        assert session.execute(f"SELECT count(*) FROM {ref}").iat[0, 0] == 0
        result = session.execute(
            "SELECT %s::bigint AS n, 1.23::numeric AS n, now() AS ts UNION ALL SELECT NULL, NULL, NULL",
            [2**60 + 1],
            read_only=True,
        )
        assert list(result.columns) == ["n", "n", "ts"]
        assert result.iat[0, 0] == 2**60 + 1 and result.iat[1, 0] is None
        assert result.iat[0, 1] == Decimal("1.23")
        assert result.iat[0, 2].tzinfo
        with pytest.raises(StatementTimeout):
            session.execute("SELECT pg_sleep(0.25)", timeout_s=0.05)
        with session._pool.connection() as conn:
            assert conn.execute("SHOW statement_timeout").fetchone() == before
        with ThreadPoolExecutor(2) as workers:
            slow = workers.submit(
                session.execute, "SELECT pg_sleep(0.25)", timeout_s=0.05
            )
            session.execute("SELECT pg_sleep(0.15)", timeout_s=2)
            with pytest.raises(StatementTimeout):
                slow.result()
        assert session.execute("SELECT 1").iat[0, 0] == 1
    finally:
        session.close()
