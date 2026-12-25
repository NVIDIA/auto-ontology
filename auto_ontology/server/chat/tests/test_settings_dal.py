# SPDX-FileCopyrightText: Copyright (c) 2026 deepinsight coder
# SPDX-License-Identifier: Apache-2.0

"""Custom prompts reach the agent in a stable order.

Needs Postgres. ``prompts`` is Prisma's table, so CI's Alembic database does not
have it; the fixture creates one in a schema of its own and leaves any real
``frontend.prompts`` untouched.
"""

from __future__ import annotations

from collections.abc import Iterator
import os
import uuid

import psycopg
import pytest

from auto_ontology.infra.postgres import get_postgres_connection_string
from auto_ontology.server.chat import settings_dal

ID_1 = "00000000-0000-4000-8000-000000000001"
ID_2 = "00000000-0000-4000-8000-000000000002"
ID_3 = "00000000-0000-4000-8000-000000000003"


@pytest.fixture
def conn(monkeypatch: pytest.MonkeyPatch) -> Iterator[psycopg.Connection]:
    """A connection whose search_path is the empty schema the DAL now reads."""
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set")
    schema = f"prompts_{uuid.uuid4().hex[:8]}"
    monkeypatch.setattr(settings_dal, "FRONTEND_SCHEMA", schema)
    with psycopg.connect(get_postgres_connection_string(), autocommit=True) as conn:
        conn.execute(f"CREATE SCHEMA {schema}")
        conn.execute(f"SET search_path TO {schema}")
        try:
            yield conn
        finally:
            conn.execute(f"DROP SCHEMA {schema} CASCADE")


@pytest.fixture
def prompts(conn: psycopg.Connection) -> psycopg.Connection:
    """The table as `prisma db push` creates it."""
    conn.execute(
        """
        CREATE TABLE prompts (
            id uuid PRIMARY KEY,
            content text NOT NULL DEFAULT '',
            created_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    return conn


def _add(conn: psycopg.Connection, prompt_id: str, content: str, day: int) -> None:
    conn.execute(
        "INSERT INTO prompts (id, content, created_at) "
        "VALUES (%s, %s, make_timestamptz(2026, 1, %s, 0, 0, 0))",
        (prompt_id, content, day),
    )


def test_prompts_are_joined_oldest_first(prompts: psycopg.Connection) -> None:
    # Neither the insertion order nor the id order is the creation order.
    _add(prompts, ID_1, "C", day=3)
    _add(prompts, ID_3, "A", day=1)
    _add(prompts, ID_2, "B", day=2)

    assert settings_dal.fetch_custom_prompts() == "A\n\nB\n\nC"


def test_editing_a_prompt_keeps_its_place(prompts: psycopg.Connection) -> None:
    _add(prompts, ID_1, "A", day=1)
    _add(prompts, ID_2, "B", day=2)
    _add(prompts, ID_3, "C", day=3)

    prompts.execute("UPDATE prompts SET content = 'A2' WHERE id = %s", (ID_1,))

    assert settings_dal.fetch_custom_prompts() == "A2\n\nB\n\nC"


def test_deleting_a_prompt_keeps_the_others_in_order(
    prompts: psycopg.Connection,
) -> None:
    _add(prompts, ID_3, "A", day=1)
    _add(prompts, ID_2, "B", day=2)
    _add(prompts, ID_1, "C", day=3)

    prompts.execute("DELETE FROM prompts WHERE id = %s", (ID_2,))

    assert settings_dal.fetch_custom_prompts() == "A\n\nC"


def test_prompts_older_than_the_column_come_back_in_id_order(
    conn: psycopg.Connection,
) -> None:
    """Adding the column gives every existing row the same timestamp."""
    conn.execute("CREATE TABLE prompts (id uuid PRIMARY KEY, content text NOT NULL)")
    for prompt_id, content in ((ID_3, "C"), (ID_1, "A"), (ID_2, "B")):
        conn.execute("INSERT INTO prompts VALUES (%s, %s)", (prompt_id, content))
    conn.execute(
        "ALTER TABLE prompts ADD COLUMN created_at timestamptz "
        "NOT NULL DEFAULT CURRENT_TIMESTAMP"
    )

    assert settings_dal.fetch_custom_prompts() == "A\n\nB\n\nC"


def test_an_empty_prompt_is_skipped(prompts: psycopg.Connection) -> None:
    _add(prompts, ID_1, "A", day=1)
    _add(prompts, ID_2, "", day=2)
    _add(prompts, ID_3, "C", day=3)

    assert settings_dal.fetch_custom_prompts() == "A\n\nC"


def test_a_missing_table_yields_no_prompts(conn: psycopg.Connection) -> None:
    """A deployment without the frontend has no such table; chat still runs."""
    assert settings_dal.fetch_custom_prompts() == ""
