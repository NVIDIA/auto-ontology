# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit live suite. Never use the catalog's POSTGRES_* or production URLs."""

from contextlib import ExitStack
import os
from urllib.parse import quote
from uuid import uuid4

import psycopg
from psycopg import sql
import pytest


@pytest.fixture(scope="session")
def hg_url():
    try:
        host, port, db, user, password = (
            os.environ["HG_" + key]
            for key in ("HOST", "PORT", "DATABASE", "USER", "PASSWORD")
        )
    except KeyError as error:
        pytest.fail(f"Missing required integration test variable {error}")
    return (
        f"hologres://{quote(user, safe='')}:{quote(password, safe='')}"
        f"@{host}:{int(port)}/{quote(db, safe='')}"
    )


class Sandbox:
    """Track only objects this test successfully created, in dependency order."""

    def __init__(self, conn, cleanup):
        self.conn = conn
        self.cleanup = cleanup
        self.name = "ao_it_" + uuid4().hex
        conn.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(self.name)))
        cleanup.callback(self.drop_schema)

    def drop_schema(self):
        self.conn.execute(
            sql.SQL("DROP SCHEMA {} RESTRICT").format(sql.Identifier(self.name))
        )
        assert not self.conn.execute(
            "SELECT 1 FROM pg_namespace WHERE nspname=%s", (self.name,)
        ).fetchone()

    def ref(self, name):
        return sql.Identifier(self.name, name).as_string(self.conn)

    def create(self, kind, name, definition):
        ref = self.ref(name)
        self.conn.execute(f"CREATE {kind} {ref} {definition}")
        self.cleanup.callback(self.conn.execute, f"DROP {kind} {ref}")
        return ref


@pytest.fixture
def sandbox_factory(hg_url):
    with (
        psycopg.connect(
            hg_url.replace("hologres://", "postgresql://", 1),
            autocommit=True,
            prepare_threshold=None,
            connect_timeout=10,
            sslmode="require",
            application_name="ao_it_" + uuid4().hex,
        ) as conn,
        ExitStack() as cleanup,
    ):
        yield lambda: Sandbox(conn, cleanup)


@pytest.fixture
def sandbox(sandbox_factory):
    return sandbox_factory()


@pytest.fixture
def catalog():
    """Use a unique catalog name on a disposable local test server only."""
    from auto_ontology.dal.session import get_engine
    from auto_ontology.dal.schema import catalog_database

    engine = get_engine()
    assert engine.url.host in {
        "127.0.0.1",
        "localhost",
    } and engine.url.database.endswith("_test")
    name = "ao_it_" + uuid4().hex
    try:
        yield name
    finally:
        with engine.begin() as conn:
            conn.execute(
                catalog_database.delete().where(catalog_database.c.name == name)
            )
