# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests against a real Hologres server with isolated, synthetic data."""

import os

import pytest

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
