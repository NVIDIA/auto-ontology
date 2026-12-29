# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shaping persisted messages into safe agent context, and a stuck database."""

import time
import uuid
from collections.abc import Callable, Iterator
from typing import Any

import psycopg
import pytest

from auto_ontology.infra.postgres import get_postgres_connection_string
from auto_ontology.server.chat import conversation_dal
from auto_ontology.server.chat.conversation_dal import _rows_to_history


def _row(
    role: str,
    content: str,
    *,
    sql_code: str | None = None,
    sql_response: str | None = None,
) -> dict:
    return {
        "role": role,
        "content": content,
        "sql_code": sql_code,
        "sql_response": sql_response,
    }


def test_history_excludes_results_charts_and_errors() -> None:
    rows = [
        _row("user", "Show revenue"),
        _row(
            "assistant",
            "Revenue query",
            sql_code="SELECT SUM(revenue) FROM sales",
        ),
        _row("assistant", "", sql_response='[{"revenue": 10}]'),
        _row("assistant", "```chart\n{}\n```"),
        _row("user", "Broken request"),
        _row("assistant", "Agent failed: unavailable"),
    ]

    history = _rows_to_history(rows)

    assert len(history) == 1
    assert history[0].question == "Show revenue"
    assert history[0].sql_code == "SELECT SUM(revenue) FROM sales"


def test_history_keeps_only_latest_five_completed_turns() -> None:
    rows = []
    for index in range(7):
        rows.extend(
            [
                _row("user", f"question {index}"),
                _row("assistant", f"answer {index}"),
            ]
        )

    history = _rows_to_history(rows)

    assert [turn.question for turn in history] == [
        "question 2",
        "question 3",
        "question 4",
        "question 5",
        "question 6",
    ]


def test_new_user_message_replaces_unanswered_pending_turn() -> None:
    rows = [
        _row("user", "cancelled question"),
        _row("user", "completed question"),
        _row("assistant", "completed answer"),
    ]

    history = _rows_to_history(rows)

    assert len(history) == 1
    assert history[0].question == "completed question"


def test_one_large_turn_is_bounded() -> None:
    history = _rows_to_history(
        [
            _row("user", "q" * 10_000),
            _row("assistant", "a" * 10_000, sql_code="s" * 10_000),
        ]
    )

    turn = history[0]
    assert len(turn.question) + len(turn.response) + len(turn.sql_code or "") <= 12_000


# ----------------------------------------------------------------------
# A stuck database
# ----------------------------------------------------------------------

# A transaction past its limit. Which error it is depends on where it was: Postgres
# hangs up on the client, in the middle of a statement or between two.
_STOPPED = psycopg.Error

_CONVERSATION = {"conversation_id": uuid.uuid4(), "user_id": "user"}
_ANSWER = {"analytics_id": str(uuid.uuid4()), "response": "one", "sql_code": None}
_QUESTION = {"question": "how many orders?", "source": "api"}


@pytest.fixture
def lock_tables(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[], Any]]:
    """The tables these functions use, holding ``_CONVERSATION``, and a way to lock them."""
    schema = f"chat_{uuid.uuid4().hex}"
    monkeypatch.setattr(conversation_dal, "FRONTEND_SCHEMA", schema)

    def lock() -> Any:
        other = psycopg.connect(get_postgres_connection_string())
        # Lets go by itself, so a call without a limit fails its test, not hangs it.
        other.execute("SET idle_in_transaction_session_timeout = '5s'")
        other.execute(
            f"LOCK TABLE {schema}.conversations, {schema}.messages, "
            f"{schema}.conversation_analytics"
        )
        return other

    with psycopg.connect(get_postgres_connection_string(), autocommit=True) as conn:
        conn.execute(
            f"""
            CREATE SCHEMA {schema}
            CREATE TABLE conversations (
                id uuid PRIMARY KEY, user_id text, title text,
                created_at timestamptz, updated_at timestamptz)
            CREATE TABLE messages (
                id uuid PRIMARY KEY, conversation_id uuid, role text, content text,
                sql_code text, sql_response text, target_db text, created_at timestamptz)
            CREATE TABLE conversation_analytics (
                id uuid PRIMARY KEY, user_id text, source text, question text,
                question_timestamp timestamptz, response text,
                response_timestamp timestamptz, sql text, target_db text)
            """
        )
        try:
            conversation_dal.prepare_conversation(**_CONVERSATION, **_QUESTION)
            yield lock
        finally:
            conn.execute(f"DROP SCHEMA {schema} CASCADE")


@pytest.mark.parametrize(
    ("function", "arguments"),
    [
        ("prepare_conversation", _CONVERSATION | _QUESTION),
        ("persist_assistant_result", _CONVERSATION | _ANSWER),
        ("persist_result_message", _CONVERSATION | {"content": "", "sql_response": ""}),
        ("create_stateless_analytics", {"user_id": "user"} | _QUESTION),
        ("persist_analytics_result", {"user_id": "user"} | _ANSWER),
    ],
)
def test_a_locked_table_fails_the_call_instead_of_holding_it_up(
    lock_tables: Callable[[], Any], function: str, arguments: dict[str, Any]
) -> None:
    call = getattr(conversation_dal, function)

    with lock_tables():
        with pytest.raises(_STOPPED):
            call(**arguments, timeout_s=0.05)

    call(**arguments, timeout_s=5)


@pytest.mark.parametrize("default", ["0", "5s"])
def test_the_limit_is_for_all_statements_together(
    monkeypatch: pytest.MonkeyPatch, default: str
) -> None:
    """Whatever limit the database gives a transaction by default."""
    monkeypatch.setenv("PGOPTIONS", f"-c transaction_timeout={default}")

    with pytest.raises(_STOPPED):
        with conversation_dal._transaction(0.2) as conn:
            for _ in range(50):
                conn.execute("SELECT pg_sleep(0.05)")


def test_connecting_counts_towards_the_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Or a turn could still be saved when nobody waits for it any more."""
    connect = psycopg.connect

    def slow_connect(*args: Any, **kwargs: Any) -> Any:
        time.sleep(0.4)
        return connect(*args, **kwargs)

    monkeypatch.setattr(psycopg, "connect", slow_connect)

    with pytest.raises(_STOPPED):
        with conversation_dal._transaction(0.5) as conn:
            conn.execute("SELECT pg_sleep(0.3)")


def test_an_older_postgres_limits_each_statement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(psycopg.ConnectionInfo, "server_version", 160000)

    with pytest.raises(psycopg.errors.QueryCanceled):
        with conversation_dal._transaction(0.05) as conn:
            conn.execute("SELECT pg_sleep(5)")
