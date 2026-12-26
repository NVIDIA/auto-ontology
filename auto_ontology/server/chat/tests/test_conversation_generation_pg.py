# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real PostgreSQL regression coverage for conversation generation guards.

Exercises both persistence paths (``persist_assistant_result`` and
``persist_result_message``) against actual PostgreSQL row locks and
transactions: stale generations are rejected, current generations persist,
and a concurrent deletion waits until the persistence transaction ends.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Iterator
from typing import Any

import psycopg
import pytest

from auto_ontology.infra.postgres import get_postgres_connection_string
from auto_ontology.server.chat import conversation_dal, router
from auto_ontology.server.chat.conversation_dal import (
    ConversationAccessError,
    PreparedConversation,
    persist_assistant_result,
    persist_result_message,
    prepare_conversation,
)

_USER_ID = "generation-test-user"
_ASSISTANT_RESPONSE = "42"
_ASSISTANT_SQL = "SELECT 42"
_CHART_SQL_RESPONSE = '[{"count": 42}]'


def _connect() -> psycopg.Connection[Any]:
    """Open a connection to the PostgreSQL instance used by the DAL."""

    return psycopg.connect(get_postgres_connection_string(), connect_timeout=3)


@pytest.fixture(name="pg_schema")
def pg_schema_fixture(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """Create an isolated schema shaped like Prisma's ``frontend`` tables.

    Monkeypatching ``FRONTEND_SCHEMA`` keeps these tests from touching any real
    conversation rows while still executing the DAL's exact SQL on PostgreSQL.
    """

    schema = f"chat_generation_test_{uuid.uuid4().hex[:12]}"
    try:
        # Fail fast with a clear skip when POSTGRES_* credentials are absent.
        get_postgres_connection_string()
        with _connect() as conn, conn.transaction(), conn.cursor() as cur:
            cur.execute(f'CREATE SCHEMA "{schema}"')
            cur.execute(
                f'CREATE TABLE "{schema}".conversations ('
                "id UUID PRIMARY KEY, "
                "user_id TEXT NOT NULL, "
                "title TEXT NOT NULL DEFAULT '', "
                "created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP, "
                "updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP, "
                "generation UUID NOT NULL DEFAULT gen_random_uuid())"
            )
            cur.execute(
                f'CREATE TABLE "{schema}".messages ('
                "id UUID PRIMARY KEY, "
                f'conversation_id UUID NOT NULL REFERENCES "{schema}".conversations(id) '
                "ON DELETE CASCADE, "
                "role TEXT NOT NULL, "
                "content TEXT NOT NULL DEFAULT '', "
                "sql_code TEXT, "
                "sql_response TEXT, "
                "target_db TEXT, "
                "created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP)"
            )
            cur.execute(
                f'CREATE TABLE "{schema}".conversation_analytics ('
                "id UUID PRIMARY KEY, "
                "user_id TEXT NOT NULL, "
                "source TEXT NOT NULL DEFAULT 'app', "
                "question TEXT NOT NULL DEFAULT '', "
                "question_timestamp TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP, "
                "response TEXT, "
                "response_timestamp TIMESTAMPTZ, "
                "sql TEXT, "
                "target_db TEXT)"
            )
    except (KeyError, psycopg.OperationalError) as exc:
        pytest.skip(f"PostgreSQL unavailable for generation regression tests: {exc}")

    monkeypatch.setattr(conversation_dal, "FRONTEND_SCHEMA", schema)
    try:
        yield schema
    finally:
        with _connect() as conn, conn.transaction(), conn.cursor() as cur:
            cur.execute(f'DROP SCHEMA "{schema}" CASCADE')


def _insert_conversation(schema: str, conversation_id: uuid.UUID) -> uuid.UUID:
    """Insert a conversation using the database-generated UUID default."""

    with _connect() as conn, conn.cursor() as cur:
        cur.execute(
            f'INSERT INTO "{schema}".conversations (id, user_id, title) '
            "VALUES (%s, %s, 'New conversation') RETURNING generation",
            (str(conversation_id), _USER_ID),
        )
        row = cur.fetchone()
        assert row is not None
        return row[0]


def _recreate_conversation(schema: str, conversation_id: uuid.UUID) -> uuid.UUID:
    """Delete and recreate the same conversation ID with a new generation."""

    with _connect() as conn, conn.transaction(), conn.cursor() as cur:
        cur.execute(
            f'DELETE FROM "{schema}".conversations WHERE id = %s',
            (str(conversation_id),),
        )
        assert cur.rowcount == 1
    return _insert_conversation(schema, conversation_id)


def _setup_recreated_conversation(
    schema: str,
) -> tuple[uuid.UUID, PreparedConversation, uuid.UUID]:
    """Prepare a conversation (G1), then delete/recreate it as G2."""

    conversation_id = uuid.uuid4()
    prepared = prepare_conversation(
        conversation_id=conversation_id,
        user_id=_USER_ID,
        question="how many orders?",
        source="app",
    )
    new_generation = _recreate_conversation(schema, conversation_id)
    assert new_generation != prepared.generation
    return conversation_id, prepared, new_generation


def _persist(
    path: str,
    *,
    conversation_id: uuid.UUID,
    analytics_id: str,
    generation: uuid.UUID,
) -> None:
    """Invoke one of the two real DAL persistence paths."""

    if path == "assistant":
        persist_assistant_result(
            conversation_id=conversation_id,
            user_id=_USER_ID,
            analytics_id=analytics_id,
            response=_ASSISTANT_RESPONSE,
            sql_code=_ASSISTANT_SQL,
            target_db="sales",
            generation=generation,
        )
    elif path == "result":
        persist_result_message(
            conversation_id=conversation_id,
            user_id=_USER_ID,
            content="",
            sql_response=_CHART_SQL_RESPONSE,
            generation=generation,
        )
    else:
        raise AssertionError(f"unknown persistence path: {path}")


def _messages(schema: str, conversation_id: uuid.UUID) -> list[tuple[Any, ...]]:
    with _connect() as conn, conn.cursor() as cur:
        cur.execute(
            f'SELECT role, content, sql_code, sql_response FROM "{schema}".messages '
            "WHERE conversation_id = %s ORDER BY created_at, id",
            (str(conversation_id),),
        )
        return cur.fetchall()


def _analytics_response(schema: str, analytics_id: str) -> Any:
    with _connect() as conn, conn.cursor() as cur:
        cur.execute(
            f'SELECT response FROM "{schema}".conversation_analytics WHERE id = %s',
            (analytics_id,),
        )
        row = cur.fetchone()
        assert row is not None
        return row[0]


def test_prepare_conversation_returns_stored_generation(pg_schema: str) -> None:
    """The generation returned to the chat slot is the one stored in Postgres."""

    conversation_id = uuid.uuid4()
    prepared = prepare_conversation(
        conversation_id=conversation_id,
        user_id=_USER_ID,
        question="how many orders?",
        source="app",
    )

    assert isinstance(prepared.generation, uuid.UUID)
    with _connect() as conn, conn.cursor() as cur:
        cur.execute(
            f'SELECT generation FROM "{pg_schema}".conversations WHERE id = %s',
            (str(conversation_id),),
        )
        row = cur.fetchone()
    assert row is not None
    assert row[0] == prepared.generation


@pytest.mark.parametrize("path", ("assistant", "result"))
def test_stale_generation_is_rejected(pg_schema: str, path: str) -> None:
    """An in-flight answer from G1 cannot write into the recreated G2 chat."""

    conversation_id, prepared, _new_generation = _setup_recreated_conversation(
        pg_schema
    )

    with pytest.raises(ConversationAccessError):
        _persist(
            path,
            conversation_id=conversation_id,
            analytics_id=prepared.analytics_id,
            generation=prepared.generation,
        )

    assert _messages(pg_schema, conversation_id) == []
    assert _analytics_response(pg_schema, prepared.analytics_id) is None


@pytest.mark.parametrize("path", ("assistant", "result"))
def test_current_generation_is_accepted(pg_schema: str, path: str) -> None:
    """The recreated conversation's own answer persists normally."""

    conversation_id, prepared, new_generation = _setup_recreated_conversation(pg_schema)

    _persist(
        path,
        conversation_id=conversation_id,
        analytics_id=prepared.analytics_id,
        generation=new_generation,
    )

    rows = _messages(pg_schema, conversation_id)
    assert len(rows) == 1
    assert rows[0][0] == "assistant"
    if path == "assistant":
        assert rows[0][1] == _ASSISTANT_RESPONSE
        assert rows[0][2] == _ASSISTANT_SQL
        assert (
            _analytics_response(pg_schema, prepared.analytics_id) == _ASSISTANT_RESPONSE
        )
    else:
        assert rows[0][3] == _CHART_SQL_RESPONSE


def test_pump_with_real_dal_rejects_stale_and_persists_current(
    pg_schema: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``_pump`` propagates the slot generation into both real DAL paths."""

    monkeypatch.setattr(router, "_non_reasoning_llm", None)
    monkeypatch.setattr(router, "_reasoning_llm", None)
    monkeypatch.setattr(router, "_release", lambda _slot: None)
    conversation_id, prepared, new_generation = _setup_recreated_conversation(pg_schema)

    class _FakeWorker:
        def events(self) -> Iterator[dict[str, Any]]:
            return iter(
                [
                    {
                        "type": "result",
                        "answer": {
                            "response": _ASSISTANT_RESPONSE,
                            "sql_code": _ASSISTANT_SQL,
                            "sql_response_from_db": [{"count": 42}],
                        },
                    }
                ]
            )

    def _run_pump(generation: uuid.UUID) -> None:
        slot = router._Slot(
            key=f"{_USER_ID}:{uuid.uuid4()}",
            worker=_FakeWorker(),  # type: ignore[arg-type]
            user_id=_USER_ID,
            conversation_id=conversation_id,
            analytics_id=prepared.analytics_id,
            question="how many orders?",
            client_alive=threading.Event(),
            cancelled=threading.Event(),
            released=threading.Event(),
            generation=generation,
        )
        router._pump(slot)

    # G1's in-flight answer writes neither the assistant turn nor Message 2.
    _run_pump(prepared.generation)
    assert _messages(pg_schema, conversation_id) == []
    assert _analytics_response(pg_schema, prepared.analytics_id) is None

    # G2's answer writes both the assistant turn and the chart/table bubble.
    _run_pump(new_generation)
    rows = _messages(pg_schema, conversation_id)
    assert len(rows) == 2
    assert rows[0][1] == _ASSISTANT_RESPONSE
    assert rows[0][2] == _ASSISTANT_SQL
    assert rows[1][3] == _CHART_SQL_RESPONSE
    assert _analytics_response(pg_schema, prepared.analytics_id) == _ASSISTANT_RESPONSE


def _wait_for_blocked_query(fragment: str, blocker: int, timeout: float = 5.0) -> int:
    """Observe the waiting backend and its actual blocker, not thread timing."""
    deadline = time.monotonic() + timeout
    with _connect() as conn:
        conn.autocommit = True  # Fresh activity snapshot on each poll.
        while time.monotonic() < deadline:
            row = conn.execute(
                "SELECT pid FROM pg_stat_activity WHERE datname = current_database() "
                "AND pid <> pg_backend_pid() AND state = 'active' "
                "AND strpos(query, %s) > 0 AND %s = ANY(pg_blocking_pids(pid))",
                (fragment, blocker),
            ).fetchone()
            if row is not None:
                return int(row[0])
            time.sleep(0.02)
    pytest.fail(f"{fragment} was not blocked by backend {blocker}")


@pytest.mark.parametrize("path", ("assistant", "result"))
def test_concurrent_deletion_waits_for_persistence_transaction(
    pg_schema: str, path: str
) -> None:
    """The FOR UPDATE lock and the INSERT share one transaction.

    A trigger on ``messages`` parks the persistence INSERT on a row lock held
    by this test. While it is parked, the persistence transaction still holds
    the ``FOR UPDATE`` lock on the conversation row, so a concurrent DELETE
    cannot complete until the gate opens and that transaction ends. If the
    lock were released before the INSERT (or they were in separate
    transactions), the DELETE would finish while the gate is still closed.
    """

    conversation_id, prepared, new_generation = _setup_recreated_conversation(pg_schema)

    # Commit the gate DDL first so the concurrent DELETE cannot block on it.
    with _connect() as conn, conn.transaction(), conn.cursor() as cur:
        cur.execute(f'CREATE TABLE "{pg_schema}"._gate (id int PRIMARY KEY)')
        cur.execute(f'INSERT INTO "{pg_schema}"._gate VALUES (1)')
        cur.execute(
            f'CREATE FUNCTION "{pg_schema}"._hold_insert() RETURNS trigger '
            "LANGUAGE plpgsql AS $$ BEGIN "
            f'PERFORM 1 FROM "{pg_schema}"._gate WHERE id = 1 FOR UPDATE; '
            "RETURN NEW; END $$"
        )
        cur.execute(
            f'CREATE TRIGGER _hold_messages BEFORE INSERT ON "{pg_schema}".messages '
            f'FOR EACH ROW EXECUTE FUNCTION "{pg_schema}"._hold_insert()'
        )

    persist_errors: list[BaseException] = []
    delete_errors: list[BaseException] = []
    persist_done = threading.Event()
    delete_done = threading.Event()

    def _run_persist() -> None:
        try:
            _persist(
                path,
                conversation_id=conversation_id,
                analytics_id=prepared.analytics_id,
                generation=new_generation,
            )
        except BaseException as exc:  # pragma: no cover - surfaced via assertion
            persist_errors.append(exc)
        finally:
            persist_done.set()

    def _run_delete() -> None:
        try:
            with (
                _connect() as del_conn,
                del_conn.transaction(),
                del_conn.cursor() as del_cur,
            ):
                del_cur.execute(
                    f'DELETE FROM "{pg_schema}".conversations WHERE id = %s',
                    (str(conversation_id),),
                )
        except BaseException as exc:  # pragma: no cover - surfaced via assertion
            delete_errors.append(exc)
        finally:
            delete_done.set()

    gate_conn = _connect()
    try:
        with gate_conn.cursor() as gate_cur:
            # Hold the gate row lock until the assertions below have run.
            gate_cur.execute(
                f'SELECT 1 FROM "{pg_schema}"._gate WHERE id = 1 FOR UPDATE'
            )

            persist_thread = threading.Thread(target=_run_persist, daemon=True)
            delete_thread = threading.Thread(target=_run_delete, daemon=True)
            persist_thread.start()
            writer = _wait_for_blocked_query(
                f"INSERT INTO {pg_schema}.messages", gate_conn.info.backend_pid
            )

            delete_thread.start()
            _wait_for_blocked_query(f'DELETE FROM "{pg_schema}".conversations', writer)
            assert not delete_done.is_set(), (
                "concurrent DELETE completed before the persistence transaction ended"
            )
            assert not persist_done.is_set()
    finally:
        # Releasing the gate lets persistence commit, which releases the
        # conversation row lock and unblocks the DELETE.
        gate_conn.commit()
        gate_conn.close()

    assert persist_done.wait(timeout=10)
    assert delete_done.wait(timeout=10)
    assert not persist_errors
    assert not delete_errors
    with _connect() as conn, conn.cursor() as cur:
        cur.execute(
            f'SELECT 1 FROM "{pg_schema}".conversations WHERE id = %s',
            (str(conversation_id),),
        )
        assert cur.fetchone() is None
