# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keeps the memory of chats asked in the app in step with the chats.

Each pass reads which chats have answers and from which database
(:func:`list_answered_chats`), and brings the ``conversation_upload`` rows of
origin ``app`` level with them:

* A chat with answers newer than its row is written again, whole, as an upload
  replacing itself -- once it has been quiet for :data:`IDLE`, and only while
  ``app_conversation_enabled`` is on. A chat has no end the app is told of, and
  rebuilding the graph after every answer would repeat minutes of model calls
  for one more turn. "Newer" is by the chat's last answer, which the row keeps
  as its ``source_version``, never by when the row was written: a pass can
  wait any time between reading a chat and writing it.
* A row whose chat is gone from the app, or whose id is now another user's
  chat, is deleted, turns, graph and vectors. This runs with the flag off too:
  turning collection off must not keep the memory of a chat its user deleted.
  Gone is asked of the chats themselves, never inferred from a short list of
  answers, and an app with no chats at all forgets nothing.

The graph is built by :class:`ConversationGraphScheduler` from the rows this
leaves ``ingested``, as an upload's is. Nothing is kept here between passes:
what is remembered is the rows, so a pass that dies part way is finished by
the next one.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from auto_ontology.conversations.sources.app import (
    APP_PREFIX,
    AppChatSource,
    any_app_chat,
    chat_owners,
    list_answered_chats,
)
from auto_ontology.dal import conversation_uploads as uploads_dal
from auto_ontology.dal.schema import ConversationOrigin, ConversationUploadStatus
from auto_ontology.infra.feature_flags import (
    APP_CONVERSATION_ENABLED_KEY,
    is_flag_enabled,
)
from auto_ontology.ingestion_service.scheduler import IntervalScheduler
from auto_ontology.server.conversation_uploads import service as uploads_service

logger = logging.getLogger(__name__)

#: How long a chat has had no new answer before it is remembered. The flag's
#: description states it, so it is not configurable.
IDLE = timedelta(minutes=30)

#: How often a pass runs. A deleted chat is forgotten within this.
SYNC_INTERVAL = timedelta(minutes=10)

_APP = ConversationOrigin.APP.value

_HOLDING = frozenset(
    {
        ConversationUploadStatus.INGESTED.value,
        ConversationUploadStatus.BUILDING.value,
        ConversationUploadStatus.READY.value,
    }
)


@dataclass(frozen=True)
class SyncResult:
    remembered: int = 0
    forgotten: int = 0
    failed: int = 0


def _holds_the_turns(row: Mapping[str, Any]) -> bool:
    """Whether *row* has the chat's turns, so it is only behind on newer answers.

    Not one an ingest left half done -- ``ingesting``, ``deleting``, or
    ``failed`` without turns -- which nothing else retries. A ``failed`` build
    keeps its turns and is left for a rebuild or the chat's next answer:
    retried here, it would repeat minutes of model calls every pass.
    """
    status = row["status"]
    if status == ConversationUploadStatus.FAILED.value:
        return bool(row["turns"])
    return status in _HOLDING


def _key(database_name: str, conversation_id: str) -> tuple[str, str]:
    # The catalog matches database names ignoring case, as chat does.
    return database_name.lower(), conversation_id


def _upload_name(conversation_id: str) -> str:
    # Not the chat's title: it is usually the user's first question, and an
    # upload's name is shown to anyone who may read uploads.
    return f"App chat {conversation_id.removeprefix(APP_PREFIX)}"


def sync_app_chat_memory(
    *, now: datetime | None = None, idle: timedelta = IDLE, remember: bool = True
) -> SyncResult:
    """Remember the quiet chats with new answers and forget the deleted ones.

    *remember* off only forgets, and reads no chats when there is no app
    memory to forget.
    """
    now = now or datetime.now(timezone.utc)
    rows = {
        _key(row["database_name"], row["conversation_id"]): row
        for row in uploads_dal.list_uploads()
        if row["origin"] == _APP
    }
    if not remember and not rows:
        return SyncResult()
    chats = list_answered_chats()
    remembered = forgotten = failed = 0

    # Forgetting first: a backlog of chats to remember must not keep a deleted
    # chat's memory readable for longer than a pass. A row whose id is now
    # another user's chat is the deleted chat's too: kept, it would stay
    # recalled for its old owner and hold the id against the new one.
    present = {
        _key(chat.database_name, chat.conversation_id): chat.owner_id for chat in chats
    }
    unlisted = {
        key: row
        for key, row in rows.items()
        if key not in present or row.get("uploaded_by") not in (None, present[key])
    }
    if unlisted and not present and not any_app_chat():
        # No chat at all is far likelier a read of the wrong or a restored
        # database than every user deleting every chat; wiping all app memory
        # on it could not be undone.
        logger.warning(
            "app-chat-memory: the app has no chats; not forgetting %d chat(s)",
            len(unlisted),
        )
        unlisted = {}
    # A chat missing from the list may only have no answer naming a database:
    # forgotten is only one gone from the app, or now another user's.
    owners = chat_owners(row["conversation_id"] for row in unlisted.values())
    for key, row in unlisted.items():
        current = owners.get(row["conversation_id"])
        if current is not None and row.get("uploaded_by") in (None, current):
            continue
        try:
            # Only the attempt read above: a replacement since then is not this
            # chat's memory to forget.
            deleted = uploads_service.delete_conversation_upload(
                str(row["id"]), attempt=row
            )
            del rows[key]
            forgotten += deleted is not None
        except uploads_service.UploadInProgressError:
            continue
        except Exception:
            logger.warning(
                "app-chat-memory: could not forget %s in %s",
                row["conversation_id"],
                row["database_name"],
                exc_info=True,
            )
            failed += 1

    for chat in chats if remember else ():
        if chat.last_answer_at > now - idle:
            continue
        row = rows.get(_key(chat.database_name, chat.conversation_id))
        if row is not None and row.get("uploaded_by") not in (None, chat.owner_id):
            # Another user's chat of this id, whose row could not be forgotten
            # above: the next pass forgets it first.
            continue
        # A row with no owner -- one written before chats had owners -- is
        # recalled for no one, and one with no version predates versions, so
        # both are written again however recent they are.
        version = None if row is None else row.get("source_version")
        if (
            row is not None
            and _holds_the_turns(row)
            and version is not None
            and version >= chat.last_answer_at
            and row.get("uploaded_by") == chat.owner_id
        ):
            continue
        # Only a database the catalog still has: the memory is not a reason to
        # bring back one that was removed.
        scope = uploads_dal.find_database_name(chat.database_name)
        if scope is None:
            continue
        try:
            turns = AppChatSource(chat.database_name, owner=chat.owner_id).get_turns(
                chat.conversation_id
            )
            if not turns:
                continue
            uploads_service.remember_conversation(
                turns,
                scope=scope,
                transcript=chat.conversation_id,
                label=_upload_name(chat.conversation_id),
                origin=_APP,
                owner=chat.owner_id,
                source_version=chat.last_answer_at,
            )
            remembered += 1
        except uploads_service.UploadSupersededError:
            # A later pass wrote a newer copy while this one waited.
            continue
        except uploads_service.UploadInProgressError:
            # Its graph is building or another ingest holds it: a wait, not a
            # failure. The next pass finds it still behind the chat.
            continue
        except Exception:
            # Left for the next pass: a row an ingest failed to clear does not
            # hold the turns.
            logger.warning(
                "app-chat-memory: could not remember %s in %s",
                chat.conversation_id,
                chat.database_name,
                exc_info=True,
            )
            failed += 1

    return SyncResult(remembered=remembered, forgotten=forgotten, failed=failed)


class AppChatMemoryScheduler(IntervalScheduler):
    """Runs :func:`sync_app_chat_memory`; with the feature off, only forgets."""

    name = "app-chat-memory"

    def __init__(
        self,
        interval: timedelta = SYNC_INTERVAL,
        *,
        on_remembered: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(interval)
        self._on_remembered = on_remembered

    async def _run_once(self) -> None:
        enabled = await asyncio.to_thread(is_flag_enabled, APP_CONVERSATION_ENABLED_KEY)
        result = await asyncio.to_thread(sync_app_chat_memory, remember=enabled)
        if result.remembered and self._on_remembered is not None:
            self._on_remembered()
        if result.remembered or result.forgotten or result.failed:
            logger.info(
                "%s: %d chat(s) remembered, %d forgotten, %d failed",
                self.name,
                result.remembered,
                result.forgotten,
                result.failed,
            )
