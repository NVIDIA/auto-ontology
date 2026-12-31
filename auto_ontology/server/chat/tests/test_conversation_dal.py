# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for shaping persisted messages into safe agent context."""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator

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


def test_history_says_which_document_passages_an_answer_cited() -> None:
    cited = _row("assistant", "Above $4.00.")
    cited["document_citations"] = [
        {"label": "policy.md, section Premium"},
        {"label": "policy.md, section Premium"},
        {"label": "notes.txt, passage 1"},
    ]
    rows = [
        _row("user", "What is a premium title?"),
        cited,
        _row("user", "How many films?"),
        _row("assistant", "1000"),
    ]

    first, second = _rows_to_history(rows)

    assert first.documents == ("policy.md, section Premium", "notes.txt, passage 1")
    assert second.documents == ()


@pytest.fixture
def chat_schema(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """The chat tables as Prisma left them before ``document_citations``."""
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set")
    schema = f"test_chat_{uuid.uuid4().hex[:8]}"
    monkeypatch.setattr(conversation_dal, "FRONTEND_SCHEMA", schema)
    with psycopg.connect(get_postgres_connection_string(), autocommit=True) as conn:
        conn.execute(f"CREATE SCHEMA {schema}")
        conn.execute(
            f"""
            CREATE TABLE {schema}.conversations
                (id uuid PRIMARY KEY, user_id text, updated_at timestamptz);
            CREATE TABLE {schema}.messages
                (id uuid PRIMARY KEY, conversation_id uuid, role text, content text,
                 sql_code text, target_db text, created_at timestamptz);
            CREATE TABLE {schema}.conversation_analytics
                (id text PRIMARY KEY, user_id text, response text, sql text,
                 target_db text, response_timestamp timestamptz);
            """
        )
        yield schema
        conn.execute(f"DROP SCHEMA {schema} CASCADE")


@pytest.mark.parametrize("upgraded", [True, False])
def test_a_cited_answer_is_kept_while_its_column_does_not_exist(
    chat_schema: str, upgraded: bool
) -> None:
    """The frontend adds the column, and may be upgraded after the backend."""
    conversation, cited = uuid.uuid4(), [{"label": "policy.md, section Late"}]
    with psycopg.connect(get_postgres_connection_string(), autocommit=True) as conn:
        conn.execute(
            f"INSERT INTO {chat_schema}.conversations VALUES (%s, 'u1', NULL)",
            (conversation,),
        )
        conn.execute(
            f"INSERT INTO {chat_schema}.conversation_analytics VALUES ('a1', 'u1')"
        )
        if upgraded:
            conn.execute(
                f"ALTER TABLE {chat_schema}.messages ADD document_citations jsonb"
            )

        conversation_dal.persist_assistant_result(
            conversation_id=conversation,
            user_id="u1",
            analytics_id="a1",
            response="Late after 5 days.",
            sql_code=None,
            document_citations=cited,
        )

        row = conn.execute(
            f"SELECT to_jsonb(m) FROM {chat_schema}.messages m"
        ).fetchone()[0]
        analytics = conn.execute(
            f"SELECT response FROM {chat_schema}.conversation_analytics"
        ).fetchone()
    assert row["content"] == "Late after 5 days."
    assert row.get("document_citations") == (cited if upgraded else None)
    assert analytics == ("Late after 5 days.",)
