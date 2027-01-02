# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for shaping persisted messages and turn-fenced DAL writes."""

from __future__ import annotations

import threading
from typing import Any
import uuid

import pytest

from auto_ontology.server.chat import conversation_dal
from auto_ontology.server.chat.conversation_dal import (
    ConversationTurnCancelledError,
    _rows_to_history,
    persist_assistant_result,
    persist_result_message,
    prepare_conversation,
)


class _InMemoryFrontendDB:
    """Minimal Postgres stub implementing ``FOR UPDATE`` row locking for chat tables."""

    def __init__(self) -> None:
        self._meta_lock = threading.Lock()
        self._conv_locks: dict[str, threading.Lock] = {}
        self.conversations: dict[str, dict[str, Any]] = {}
        self.messages: list[dict[str, Any]] = []
        self.analytics: dict[str, dict[str, Any]] = {}
        self._ts = 0
        self.connect_calls = 0

    def _lock_for(self, cid: str) -> threading.Lock:
        with self._meta_lock:
            lock = self._conv_locks.get(cid)
            if lock is None:
                lock = threading.Lock()
                self._conv_locks[cid] = lock
            return lock

    def connect(self, *_args: Any, **_kwargs: Any) -> Any:
        self.connect_calls += 1
        db = self

        class _Cursor:
            def __init__(self, conn: Any) -> None:
                self._conn = conn
                self._rows: list[dict[str, Any]] = []
                self._idx = 0

            def __enter__(self) -> "_Cursor":
                return self

            def __exit__(self, *_a: Any) -> None:
                return None

            def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
                s = " ".join(sql.split())
                self._rows = []
                self._idx = 0
                if s.startswith("INSERT INTO frontend.conversations"):
                    cid, uid, title = params
                    lock = db._lock_for(cid)
                    if lock not in self._conn._held_locks:
                        lock.acquire()
                        self._conn._held_locks.append(lock)
                    if cid not in db.conversations:
                        self._conn._created_conv = cid
                        db.conversations[cid] = {
                            "id": cid,
                            "user_id": uid,
                            "title": title,
                        }
                        self._rows = [{"user_id": uid}]
                elif "FROM frontend.conversations WHERE id = %s FOR UPDATE" in s:
                    (cid,) = params
                    lock = db._lock_for(cid)
                    if lock not in self._conn._held_locks:
                        lock.acquire()
                        self._conn._held_locks.append(lock)
                    row = db.conversations.get(cid)
                    self._rows = [{"user_id": row["user_id"]}] if row else []
                elif (
                    "SELECT 1 FROM frontend.conversations WHERE id = %s AND user_id = %s"
                    in s
                ):
                    cid, uid = params
                    if "FOR UPDATE" in s:
                        lock = db._lock_for(cid)
                        if lock not in self._conn._held_locks:
                            lock.acquire()
                            self._conn._held_locks.append(lock)
                    row = db.conversations.get(cid)
                    self._rows = (
                        [{"?column?": 1}] if (row and row["user_id"] == uid) else []
                    )
                elif (
                    "SELECT role, content, sql_code, sql_response FROM frontend.messages"
                    in s
                ):
                    (cid,) = params
                    self._rows = [
                        dict(m)
                        for m in sorted(
                            (m for m in db.messages if m["conversation_id"] == cid),
                            key=lambda m: (m["created_at"], m["id"]),
                        )
                    ]
                elif "SELECT id, role FROM frontend.messages" in s:
                    (cid,) = params
                    ordered = sorted(
                        (m for m in db.messages if m["conversation_id"] == cid),
                        key=lambda m: (m["created_at"], m["id"]),
                        reverse=True,
                    )
                    self._rows = (
                        [{"id": ordered[0]["id"], "role": ordered[0]["role"]}]
                        if ordered
                        else []
                    )
                elif "SELECT id FROM frontend.messages" in s and "role = 'user'" in s:
                    (cid,) = params
                    ordered = sorted(
                        (
                            m
                            for m in db.messages
                            if m["conversation_id"] == cid and m["role"] == "user"
                        ),
                        key=lambda m: (m["created_at"], m["id"]),
                        reverse=True,
                    )
                    self._rows = [{"id": ordered[0]["id"]}] if ordered else []
                elif "INSERT INTO frontend.messages" in s and "'user'" in s:
                    mid, cid, content = params[0], params[1], params[2]
                    db._ts += 1
                    db.messages.append(
                        {
                            "id": mid,
                            "conversation_id": cid,
                            "role": "user",
                            "content": content,
                            "sql_code": None,
                            "sql_response": None,
                            "target_db": None,
                            "created_at": db._ts,
                        }
                    )
                elif (
                    "INSERT INTO frontend.messages" in s and "sql_code, target_db" in s
                ):
                    mid, cid, content, sql_code, target_db = params[:5]
                    db._ts += 1
                    db.messages.append(
                        {
                            "id": mid,
                            "conversation_id": cid,
                            "role": "assistant",
                            "content": content,
                            "sql_code": sql_code,
                            "sql_response": None,
                            "target_db": target_db,
                            "created_at": db._ts,
                        }
                    )
                elif "INSERT INTO frontend.messages" in s and "sql_response" in s:
                    mid, cid, content, sql_response = params[:4]
                    db._ts += 1
                    db.messages.append(
                        {
                            "id": mid,
                            "conversation_id": cid,
                            "role": "assistant",
                            "content": content,
                            "sql_code": None,
                            "sql_response": sql_response,
                            "target_db": None,
                            "created_at": db._ts,
                        }
                    )
                elif "INSERT INTO frontend.conversation_analytics" in s:
                    aid, uid, src, question = params
                    db.analytics[aid] = {
                        "id": aid,
                        "user_id": uid,
                        "source": src,
                        "question": question,
                        "response": None,
                        "sql": None,
                        "target_db": None,
                    }
                elif "UPDATE frontend.conversation_analytics" in s:
                    response, sql_code, target_db, aid, uid = params
                    row = db.analytics.get(aid)
                    if row is not None and row["user_id"] == uid:
                        row["response"] = response
                        row["sql"] = sql_code
                        row["target_db"] = target_db

            def fetchone(self) -> Any:
                if self._idx >= len(self._rows):
                    return None
                row = self._rows[self._idx]
                self._idx += 1
                return row

            def fetchall(self) -> list[Any]:
                return list(self._rows)

        class _Conn:
            def __init__(self) -> None:
                self._held_locks: list[threading.Lock] = []
                self._created_conv: str | None = None

            def __enter__(self) -> "_Conn":
                return self

            def __exit__(self, exc_type: Any, _exc: Any, _tb: Any) -> None:
                if exc_type is not None and self._created_conv is not None:
                    db.conversations.pop(self._created_conv, None)
                for lock in reversed(self._held_locks):
                    lock.release()
                self._held_locks.clear()

            def cursor(self, row_factory: Any = None) -> _Cursor:
                return _Cursor(self)

        return _Conn()


def _install_fake_db(monkeypatch: pytest.MonkeyPatch) -> _InMemoryFrontendDB:
    db = _InMemoryFrontendDB()
    monkeypatch.setattr(
        conversation_dal, "get_postgres_connection_string", lambda: "postgresql://fake"
    )
    monkeypatch.setattr(conversation_dal.psycopg, "connect", db.connect)
    return db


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


def test_persist_assistant_result_rejects_stale_turn_id_after_newer_question(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Durable turn_id check prevents a stale answer from pairing with question B."""
    db = _install_fake_db(monkeypatch)
    conv_id = uuid.uuid4()

    prep_a = prepare_conversation(
        conversation_id=conv_id, user_id="u1", question="Question A", source="api"
    )
    assert prep_a.user_message_id is not None

    # Turn B starts and commits its user question before Turn A persists.
    prep_b = prepare_conversation(
        conversation_id=conv_id, user_id="u1", question="Question B", source="api"
    )
    assert prep_b.user_message_id is not None

    # Even without an in-memory cancellation callback, durable turn_id rejects A.
    wrote_a = persist_assistant_result(
        conversation_id=conv_id,
        user_id="u1",
        analytics_id=prep_a.analytics_id,
        response="Stale Answer A",
        sql_code="SELECT 'stale'",
        turn_id=prep_a.user_message_id,
    )
    assert wrote_a is False
    assert db.analytics[prep_a.analytics_id]["response"] is None

    # Chart/result bubble for stale turn A is also rejected.
    wrote_chart_a = persist_result_message(
        conversation_id=conv_id,
        user_id="u1",
        content="```chart\n{}\n```",
        sql_response='[{"x": 1}]',
        turn_id=prep_a.user_message_id,
    )
    assert wrote_chart_a is False

    # Turn B persists normally and pairs with Question B.
    wrote_b = persist_assistant_result(
        conversation_id=conv_id,
        user_id="u1",
        analytics_id=prep_b.analytics_id,
        response="Fresh Answer B",
        sql_code="SELECT 'fresh'",
        turn_id=prep_b.user_message_id,
    )
    assert wrote_b is True
    wrote_chart_b = persist_result_message(
        conversation_id=conv_id,
        user_id="u1",
        content="",
        sql_response='[{"ok": true}]',
        turn_id=prep_b.user_message_id,
    )
    assert wrote_chart_b is True

    history = _rows_to_history(db.messages)
    assert len(history) == 1
    assert history[0].question == "Question B"
    assert history[0].response == "Fresh Answer B"
    assert db.analytics[prep_b.analytics_id]["response"] == "Fresh Answer B"


def test_persist_assistant_result_respects_cancellation_checked_under_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation observed after acquiring ``FOR UPDATE`` aborts even before Turn B."""
    db = _install_fake_db(monkeypatch)
    conv_id = uuid.uuid4()
    prep = prepare_conversation(
        conversation_id=conv_id, user_id="u1", question="Q", source="api"
    )

    cancelled = False
    checks = 0

    def flips_after_precheck() -> bool:
        nonlocal checks, cancelled
        checks += 1
        # False on the pre-connect check, True once inside the FOR UPDATE transaction.
        if checks >= 2:
            cancelled = True
        return cancelled

    wrote = persist_assistant_result(
        conversation_id=conv_id,
        user_id="u1",
        analytics_id=prep.analytics_id,
        response="Late cancelled answer",
        sql_code=None,
        turn_id=prep.user_message_id,
        is_cancelled=flips_after_precheck,
    )
    assert wrote is False
    assert [m["role"] for m in db.messages] == ["user"]
    assert db.analytics[prep.analytics_id]["response"] is None


def test_prepare_conversation_fences_cancelled_setup_thread_under_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cancelled setup thread that acquires ``FOR UPDATE`` late inserts nothing."""
    db = _install_fake_db(monkeypatch)
    conv_id = uuid.uuid4()

    # Pre-cancelled before connect skips DB entirely.
    with pytest.raises(ConversationTurnCancelledError):
        prepare_conversation(
            conversation_id=conv_id,
            user_id="u1",
            question="Pre-cancelled",
            source="api",
            is_cancelled=lambda: True,
        )
    assert db.connect_calls == 0

    # Cancelled after connect, before acquiring FOR UPDATE, rolls back cleanly.
    checks = 0

    def cancelled_after_connect() -> bool:
        nonlocal checks
        checks += 1
        return checks >= 2

    with pytest.raises(ConversationTurnCancelledError):
        prepare_conversation(
            conversation_id=conv_id,
            user_id="u1",
            question="Late cancelled question",
            source="api",
            is_cancelled=cancelled_after_connect,
        )
    assert db.messages == []
    assert db.analytics == {}
    assert db.conversations == {}
