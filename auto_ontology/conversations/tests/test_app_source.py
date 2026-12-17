# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for :mod:`auto_ontology.conversations.sources.app`.

The pairing is tested on rows shaped like ``frontend.messages``; the two
queries around it are thin and are checked against their arguments only.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

import pytest

from auto_ontology.conversations.sources import app
from auto_ontology.conversations.sources.app import (
    APP_PREFIX,
    AnsweredChat,
    AppChatSource,
    list_answered_chats,
    turns_from_app_messages,
)

_DAY = datetime(2026, 12, 1, 9, 30, tzinfo=timezone.utc)


def _user(content: str, created_at: datetime = _DAY) -> dict[str, Any]:
    return {
        "role": "user",
        "content": content,
        "sql_code": None,
        "target_db": None,
        "created_at": created_at,
    }


def _answer(
    content: str, target_db: str | None = "sales", sql_code: str | None = None
) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": content,
        "sql_code": sql_code,
        "target_db": target_db,
        "created_at": _DAY,
    }


def test_a_question_and_its_answer_become_one_turn() -> None:
    turns = turns_from_app_messages(
        [_user("how many orders?"), _answer("42", sql_code="SELECT COUNT(*) FROM o")],
        database_name="sales",
    )

    assert len(turns) == 1
    assert turns[0].question == "how many orders?"
    assert turns[0].answer == "42\n\nSQL:\nSELECT COUNT(*) FROM o"
    assert turns[0].index == 0
    assert turns[0].time_anchor == "2026-12-01"


def test_a_second_answer_to_one_question_joins_its_turn() -> None:
    turns = turns_from_app_messages(
        [_user("how many orders?"), _answer("42"), _answer("43, recounted")],
        database_name="sales",
    )

    assert [(t.question, t.answer) for t in turns] == [
        ("how many orders?", "42\n\n43, recounted")
    ]


def test_an_answer_from_another_database_does_not_take_the_question() -> None:
    rows = [_user("how many orders?"), _answer("7", "hr"), _answer("42", "sales")]

    assert [t.answer for t in turns_from_app_messages(rows, database_name="hr")] == [
        "7"
    ]
    assert [t.answer for t in turns_from_app_messages(rows, database_name="sales")] == [
        "42"
    ]


def test_a_question_with_no_text_is_not_a_turn() -> None:
    turns = turns_from_app_messages(
        [_user("   "), _answer("42"), _user("and today?"), _answer("5")],
        database_name="sales",
    )

    assert [(t.question, t.index) for t in turns] == [("and today?", 0)]


def test_errors_and_chart_bubbles_are_not_memory() -> None:
    """Neither carries a database, which is how an answer is recognised."""
    turns = turns_from_app_messages(
        [
            _user("broken?"),
            _answer("Agent stream failed: boom", target_db=None),
            _user("how many orders?"),
            _answer("42"),
            _answer("```chart\n{}\n```", target_db=None),
        ],
        database_name="sales",
    )

    assert [(t.question, t.answer) for t in turns] == [("how many orders?", "42")]


def test_a_chat_that_changes_database_splits_between_them() -> None:
    rows = [
        _user("orders?"),
        _answer("42", target_db="sales"),
        _user("staff?"),
        _answer("7", target_db="hr"),
        _user("refunds?"),
        _answer("3", target_db="sales"),
    ]

    sales = turns_from_app_messages(rows, database_name="sales")
    hr = turns_from_app_messages(rows, database_name="hr")

    assert [(t.question, t.index) for t in sales] == [("orders?", 0), ("refunds?", 1)]
    assert [(t.question, t.index) for t in hr] == [("staff?", 0)]


def test_an_answer_pairs_with_the_latest_question_only() -> None:
    turns = turns_from_app_messages(
        [_user("cancelled"), _user("asked again"), _answer("ok")],
        database_name="sales",
    )

    assert [t.question for t in turns] == ["asked again"]


def test_an_answer_with_no_question_before_it_is_skipped() -> None:
    assert turns_from_app_messages([_answer("orphan")], database_name="sales") == []


def test_conversations_are_listed_with_the_app_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chat = uuid.uuid4()
    calls: list[tuple[str, tuple[Any, ...]]] = []

    def query(_self: AppChatSource, sql: str, params: tuple[Any, ...]) -> list:
        calls.append((sql, params))
        return [{"conversation_id": chat}]

    monkeypatch.setattr(AppChatSource, "_query", query)

    assert AppChatSource("sales").get_conversations() == [f"{APP_PREFIX}{chat}"]
    assert calls[0][1] == ("sales",)


def test_turns_are_read_for_the_chat_the_id_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chat = uuid.uuid4()
    calls: list[tuple[Any, ...]] = []

    def query(_self: AppChatSource, _sql: str, params: tuple[Any, ...]) -> list:
        calls.append(params)
        return [_user("orders?"), _answer("42")]

    monkeypatch.setattr(AppChatSource, "_query", query)

    conversation = AppChatSource("sales").read(f"{APP_PREFIX}{chat}")

    assert calls == [(str(chat),)]
    assert conversation.conversation_id == f"{APP_PREFIX}{chat}"
    assert [t.question for t in conversation.turns] == ["orders?"]


def test_turns_read_for_an_owner_are_only_of_a_chat_still_theirs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chat = uuid.uuid4()
    calls: list[tuple[str, tuple[Any, ...]]] = []

    def query(_self: AppChatSource, sql: str, params: tuple[Any, ...]) -> list:
        calls.append((sql, params))
        return []

    monkeypatch.setattr(AppChatSource, "_query", query)

    AppChatSource("sales", owner="user-1").get_turns(f"{APP_PREFIX}{chat}")

    ((sql, params),) = calls
    assert "c.user_id = %s" in sql
    assert params == (str(chat), "user-1")


@pytest.mark.parametrize("conversation_id", ["1", "app:", "app:not-a-uuid", "chat:x"])
def test_an_id_that_is_not_an_app_chat_reads_nothing(
    monkeypatch: pytest.MonkeyPatch, conversation_id: str
) -> None:
    monkeypatch.setattr(
        AppChatSource,
        "_query",
        lambda *_args: pytest.fail("no query for an invalid id"),
    )

    with pytest.raises(ValueError):
        AppChatSource("sales").get_turns(conversation_id)


def test_a_blank_database_is_refused() -> None:
    with pytest.raises(ValueError, match="database_name is required"):
        AppChatSource("  ")


def test_answered_chats_are_listed_per_database_with_the_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chat = uuid.uuid4()
    seen: list[str] = []

    def read(sql: str, _params: tuple[Any, ...]) -> list[dict[str, Any]]:
        seen.append(sql)
        return [
            {
                "conversation_id": chat,
                "target_db": "sales",
                "last_answer_at": _DAY,
                "user_id": "u1",
            },
            {
                "conversation_id": chat,
                "target_db": "hr",
                "last_answer_at": _DAY,
                "user_id": "u1",
            },
        ]

    monkeypatch.setattr(app, "_read", read)

    assert list_answered_chats() == [
        AnsweredChat(f"{APP_PREFIX}{chat}", "hr", _DAY, "u1"),
        AnsweredChat(f"{APP_PREFIX}{chat}", "sales", _DAY, "u1"),
    ]
    # The title is usually the user's first question, and an upload's name is
    # shown to anyone who may read uploads.
    assert "title" not in seen[0]
    assert "target_db IS NOT NULL" in seen[0]
    # "Sales" and "sales" are one memory; two rows would overwrite each other.
    assert "GROUP BY m.conversation_id, LOWER(m.target_db)" in seen[0]
    # Each chat is remembered as the memory of the user who had it.
    assert "c.id = m.conversation_id" in seen[0]


def test_chat_owners_are_read_from_the_chats_by_their_app_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mine, theirs, gone = (uuid.uuid4() for _ in range(3))
    asked: list[tuple[Any, ...]] = []

    def read(sql: str, params: tuple[Any, ...]) -> list[dict[str, Any]]:
        asked.append(params)
        # From the chats, not their answers: one without an answer naming a
        # database is still a chat.
        assert "FROM frontend.conversations" in sql and "messages" not in sql
        return [
            {"id": str(mine), "user_id": "u1"},
            {"id": str(theirs), "user_id": "u2"},
        ]

    monkeypatch.setattr(app, "_read", read)

    ids = [f"{APP_PREFIX}{mine}", f"{APP_PREFIX}{theirs}", f"{APP_PREFIX}{gone}"]
    assert app.chat_owners([*ids, "launch_plan", f"{APP_PREFIX}nope"]) == {
        ids[0]: "u1",
        ids[1]: "u2",
    }
    assert asked == [([str(mine), str(theirs), str(gone)],)]


def test_chat_owners_of_no_app_chat_reads_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(app, "_read", lambda *_a: pytest.fail("read"))

    assert app.chat_owners(["launch_plan"]) == {}


@pytest.mark.parametrize("found", [True, False])
def test_any_app_chat_asks_whether_a_chat_exists(
    monkeypatch: pytest.MonkeyPatch, found: bool
) -> None:
    monkeypatch.setattr(app, "_read", lambda *_a: [{"exists": found}])

    assert app.any_app_chat() is found


def test_an_answer_under_another_spelling_of_the_database_is_its_turn() -> None:
    turns = turns_from_app_messages(
        [_user("how many orders?"), _answer("42", "Sales")], database_name="sales"
    )

    assert [(t.question, t.answer) for t in turns] == [("how many orders?", "42")]
