# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The app's own chat history, read from the frontend's ``messages`` table.

Every other source reads an export somebody handed over. This one reads what
users asked in the chat UI and what the agent answered, so a deployment
accumulates memory by being used rather than by being fed transcripts.

**The memory is scoped by the database an answer ran against**, which the
router records on each answer as ``target_db``. One chat can move between
databases, so a conversation's turns are filtered rather than its whole
transcript taken: a turn joins the memory of the database that answered it and
of no other. That is also what the agent searches by, so an answer is recalled
by questions asked of the same data.

**Only answered turns are memory.** ``target_db`` is written on an answer and
never on an error, a cancelled run or a chart bubble, so filtering on it drops
all three without inspecting their text. A question whose run failed has no
answer to remember, and recalling the error would present a failure as
something the conversation established.

**A chat is its user's memory.** Each one is remembered under the user who
had it (:attr:`AnsweredChat.owner_id`), and recalled into that user's chats
alone: another user asking the same database never sees it.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any

import psycopg
from psycopg.rows import dict_row

from auto_ontology.conversations.model import Turn
from auto_ontology.conversations.sources.base import ConversationSource
from auto_ontology.infra.postgres import FRONTEND_SCHEMA, get_postgres_connection_string

__all__ = [
    "APP_PREFIX",
    "AnsweredChat",
    "AppChatSource",
    "any_app_chat",
    "chat_owners",
    "list_answered_chats",
    "turns_from_app_messages",
]

#: Prefix on every conversation id this source reports. Memory from the app
#: shares a database's scope with imported transcripts, whose ids are file
#: names; the prefix keeps the two from colliding and lets a caller find the
#: app's conversations again, for instance to forget one the user deleted.
APP_PREFIX = "app:"


def turns_from_app_messages(
    rows: Iterable[Mapping[str, Any]], *, database_name: str
) -> list[Turn]:
    """Pair one chat's stored messages into the turns *database_name* answered.

    *rows* are ``messages`` rows in the order they were written. A question is
    paired with the answers after it; a newer question before any answer
    replaces it, since the first was cancelled or failed and has nothing to
    pair with. Every answer *database_name* gave to one question is one turn,
    the later ones appended to the first: a second answer is still an answer
    to that question, and one from another database must not take the
    question with it. A question with no text is not a turn. Turns are
    numbered in the order kept, so ``index`` runs from 0 without gaps across
    this database's turns even when the chat visited others in between.
    """
    turns: list[Turn] = []
    pending: Mapping[str, Any] | None = None
    answered = False
    for row in rows:
        role = row.get("role")
        if role == "user":
            pending, answered = row, False
            continue
        if role != "assistant" or pending is None:
            continue
        if str(row.get("target_db") or "").lower() != database_name.lower():
            continue
        question = str(pending.get("content") or "").strip()
        if not question:
            continue
        if answered:
            last = turns[-1]
            turns[-1] = replace(last, answer=f"{last.answer}\n\n{_answer_text(row)}")
            continue
        turns.append(
            Turn(
                question=question,
                answer=_answer_text(row),
                index=len(turns),
                time_anchor=_date_of(pending.get("created_at")),
            )
        )
        answered = True
    return turns


def _answer_text(row: Mapping[str, Any]) -> str:
    """The answer as the user read it, followed by the query that produced it.

    The query is kept because it records how a figure was arrived at -- which
    table, which filter -- and a later question about the same figure is
    answered better by the method than by the number alone.
    """
    answer = str(row.get("content") or "").strip()
    sql = str(row.get("sql_code") or "").strip()
    if not sql:
        return answer
    return f"{answer}\n\nSQL:\n{sql}" if answer else f"SQL:\n{sql}"


def _date_of(value: object) -> str | None:
    """The calendar day *value* was written, as ``YYYY-MM-DD``."""
    if isinstance(value, datetime):
        return value.date().isoformat()
    return None


def _chat_uuid(conversation_id: str) -> str:
    """The frontend conversation id inside one of this source's ids."""
    if not conversation_id.startswith(APP_PREFIX):
        raise ValueError(
            f"conversation id {conversation_id!r} is not an app chat: "
            f"ids from this source start with {APP_PREFIX!r}"
        )
    try:
        return str(uuid.UUID(conversation_id[len(APP_PREFIX) :]))
    except ValueError:
        raise ValueError(
            f"conversation id {conversation_id!r} does not name an app chat"
        ) from None


@dataclass(frozen=True)
class AnsweredChat:
    """One chat's answers from one database: what keeping its memory needs."""

    conversation_id: str
    database_name: str
    last_answer_at: datetime
    owner_id: str


def list_answered_chats() -> list[AnsweredChat]:
    """Every chat with an answer, once per database that answered it.

    A chat deleted in the app takes its messages with it, so it is not here.
    Databases are told apart ignoring case, as the catalog does: answers
    under ``Sales`` and ``sales`` are one memory, not two writing over each
    other.
    """
    rows = _read(
        f"""
        SELECT m.conversation_id, MIN(m.target_db) AS target_db,
               MAX(m.created_at) AS last_answer_at, c.user_id
        FROM {FRONTEND_SCHEMA}.messages m
        JOIN {FRONTEND_SCHEMA}.conversations c ON c.id = m.conversation_id
        WHERE m.role = 'assistant' AND m.target_db IS NOT NULL
        GROUP BY m.conversation_id, LOWER(m.target_db), c.user_id
        """,
        (),
    )
    return sorted(
        (
            AnsweredChat(
                conversation_id=f"{APP_PREFIX}{row['conversation_id']}",
                database_name=str(row["target_db"]),
                last_answer_at=row["last_answer_at"],
                owner_id=str(row["user_id"]),
            )
            for row in rows
        ),
        key=lambda chat: (chat.database_name, chat.conversation_id),
    )


def chat_owners(conversation_ids: Iterable[str]) -> dict[str, str]:
    """Who each of *conversation_ids* belongs to, for the chats still in the app.

    Asked of the chats themselves, not of their answers: a chat missing from
    :func:`list_answered_chats` may only have no answer that names a database.
    Ids that do not name an app chat are left out, as if deleted.
    """
    uuids: dict[str, str] = {}
    for conversation_id in conversation_ids:
        try:
            uuids[_chat_uuid(conversation_id)] = conversation_id
        except ValueError:
            continue
    if not uuids:
        return {}
    rows = _read(
        f"""
        SELECT id::text AS id, user_id
        FROM {FRONTEND_SCHEMA}.conversations
        WHERE id = ANY(%s::uuid[])
        """,
        (list(uuids),),
    )
    return {uuids[row["id"]]: str(row["user_id"]) for row in rows}


def any_app_chat() -> bool:
    """Whether the app has any chat at all."""
    rows = _read(f"SELECT EXISTS (SELECT 1 FROM {FRONTEND_SCHEMA}.conversations)", ())
    return bool(rows and next(iter(rows[0].values())))


class AppChatSource(ConversationSource):
    """App chats, as answered against one catalog database.

    *owner*, when given, is the user a chat must still belong to for its turns
    to be read. Chat ids are chosen by the client, so a chat deleted after it
    was listed can come back under the same id as another user's: read without
    the owner, its messages would be remembered as the first user's.
    """

    def __init__(self, database_name: str, *, owner: str | None = None) -> None:
        database_name = database_name.strip()
        if not database_name:
            raise ValueError("database_name is required: it is what scopes the memory")
        self.database_name = database_name
        self.owner = owner

    @property
    def source(self) -> str:
        return "app"

    def get_conversations(self) -> list[str]:
        rows = self._query(
            f"""
            SELECT DISTINCT conversation_id
            FROM {FRONTEND_SCHEMA}.messages
            WHERE role = 'assistant' AND LOWER(target_db) = LOWER(%s)
            """,
            (self.database_name,),
        )
        return sorted(f"{APP_PREFIX}{row['conversation_id']}" for row in rows)

    def get_turns(self, conversation_id: str) -> list[Turn]:
        owned = "" if self.owner is None else "AND c.user_id = %s"
        rows = self._query(
            f"""
            SELECT m.role, m.content, m.sql_code, m.target_db, m.created_at
            FROM {FRONTEND_SCHEMA}.messages m
            JOIN {FRONTEND_SCHEMA}.conversations c ON c.id = m.conversation_id
            WHERE m.conversation_id = %s {owned}
            ORDER BY m.created_at ASC, m.id ASC
            """,
            (_chat_uuid(conversation_id),)
            + (() if self.owner is None else (self.owner,)),
        )
        return turns_from_app_messages(rows, database_name=self.database_name)

    def _query(self, sql: str, params: tuple[Any, ...]) -> list[dict[str, Any]]:
        return _read(sql, params)


def _read(sql: str, params: tuple[Any, ...]) -> list[dict[str, Any]]:
    with psycopg.connect(get_postgres_connection_string(), connect_timeout=3) as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(sql, params)
            return list(cur.fetchall())
