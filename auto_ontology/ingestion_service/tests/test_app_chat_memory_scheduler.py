# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for :mod:`auto_ontology.ingestion_service.app_chat_memory_scheduler`.

The chats, the upload rows and the service calls are faked; what is tested is
which chats a pass remembers, which rows it forgets, and what it leaves alone.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from auto_ontology.conversations.model import Turn
from auto_ontology.conversations.sources.app import AnsweredChat
from auto_ontology.ingestion_service import app_chat_memory_scheduler as mod

_NOW = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)
_QUIET = _NOW - mod.IDLE - timedelta(minutes=1)
#: When a pass that found the chat quiet saved it: IDLE after its last answer.
_SAVED = _QUIET + mod.IDLE


def _chat(cid: str, *, at: datetime = _QUIET, db: str = "sales") -> AnsweredChat:
    return AnsweredChat(f"app:{cid}", db, at, owner_id=f"user-{cid}")


def _row(
    cid: str,
    *,
    at: datetime,
    db: str = "sales",
    status: str = "ready",
    turns: int = 1,
    owner: str | None = "",
    version: datetime | None = None,
) -> dict[str, Any]:
    """An app chat's row saved *at*, holding the chat as of its answer at *version*."""
    return {
        "uploaded_by": f"user-{cid}" if owner == "" else owner,
        "source_version": version,
        "id": f"row-{cid}",
        "database_name": db,
        "conversation_id": f"app:{cid}",
        "uploaded_at": at,
        "origin": "app",
        "status": status,
        "turns": turns,
    }


class _World:
    def __init__(
        self,
        chats: list[AnsweredChat],
        rows: list[dict[str, Any]] = (),  # type: ignore[assignment]
        *,
        catalog: tuple[str, ...] = ("Sales",),
        failing: tuple[str, ...] = (),
        busy: tuple[str, ...] = (),
        busy_rows: tuple[str, ...] = (),
        superseded: tuple[str, ...] = (),
        replaced_rows: tuple[str, ...] = (),
        unlisted_chats: dict[str, str] | None = None,
    ) -> None:
        self.replaced_rows = replaced_rows
        #: Chats in the app beyond the listed ones: without answers naming a
        #: database, so not listed. By default another user's, so the app is
        #: never empty.
        self.unlisted_chats = (
            {"app:elsewhere": "user-elsewhere"}
            if unlisted_chats is None
            else unlisted_chats
        )
        self.chats = chats
        self.rows = list(rows)
        self.catalog = catalog
        self.failing = failing
        self.busy = busy
        self.busy_rows = busy_rows
        self.superseded = superseded
        self.versions: dict[str, datetime | None] = {}
        self.chats_read = 0
        self.remembered: list[tuple[str, str, str, int]] = []
        self.owners: dict[str, str] = {}
        self.read_as: dict[str, str | None] = {}
        self.forgotten: list[str] = []
        self.order: list[str] = []

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(mod, "list_answered_chats", self.list_chats)
        monkeypatch.setattr(mod, "chat_owners", self.chat_owners)
        monkeypatch.setattr(
            mod, "any_app_chat", lambda: bool(self.chats or self.unlisted_chats)
        )
        monkeypatch.setattr(mod.uploads_dal, "list_uploads", lambda: self.rows)
        monkeypatch.setattr(mod.uploads_dal, "find_database_name", self.find)
        monkeypatch.setattr(
            mod.AppChatSource, "get_turns", lambda source, cid: self.turns(source, cid)
        )
        monkeypatch.setattr(mod.uploads_service, "remember_conversation", self.remember)
        monkeypatch.setattr(
            mod.uploads_service, "delete_conversation_upload", self.forget
        )

    def list_chats(self) -> list[AnsweredChat]:
        self.chats_read += 1
        return self.chats

    def chat_owners(self, conversation_ids: Any) -> dict[str, str]:
        everyone = {
            **self.unlisted_chats,
            **{chat.conversation_id: chat.owner_id for chat in self.chats},
        }
        return {i: everyone[i] for i in conversation_ids if i in everyone}

    def find(self, name: str) -> str | None:
        return next((db for db in self.catalog if db.lower() == name.lower()), None)

    def turns(self, source: Any, conversation_id: str) -> list[Turn]:
        self.read_as[conversation_id] = source.owner
        return [Turn(question=f"q {conversation_id}", answer="a", index=0)]

    def remember(self, turns: list[Turn], **kw: Any) -> dict[str, Any]:
        if kw["transcript"] in self.failing:
            raise RuntimeError("embedding endpoint down")
        if kw["transcript"] in self.busy:
            raise mod.uploads_service.UploadInProgressError("Sales", kw["transcript"])
        if kw["transcript"] in self.superseded:
            raise mod.uploads_service.UploadSupersededError("Sales", kw["transcript"])
        assert kw["origin"] == "app"
        self.owners[kw["transcript"]] = kw["owner"]
        self.versions[kw["transcript"]] = kw["source_version"]
        self.order.append(f"remember {kw['transcript']}")
        self.remembered.append((kw["scope"], kw["transcript"], kw["label"], len(turns)))
        return {}

    def forget(self, upload_id: str, *, attempt: dict[str, Any]) -> object | None:
        if upload_id in self.busy_rows:
            raise mod.uploads_service.UploadInProgressError("Sales", upload_id)
        assert attempt["id"] == upload_id
        if upload_id in self.replaced_rows:
            return None
        self.order.append(f"forget {upload_id}")
        self.forgotten.append(upload_id)
        return object()


def _sync(*, remember: bool = True) -> mod.SyncResult:
    return mod.sync_app_chat_memory(now=_NOW, remember=remember)


def test_a_quiet_chat_is_remembered_under_the_catalog_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World([_chat("c1")])
    world.install(monkeypatch)

    assert _sync() == mod.SyncResult(remembered=1)
    # Named by its id, never its title: the title is usually the first question.
    assert world.remembered == [("Sales", "app:c1", "App chat c1", 1)]
    # Remembered as the memory of the user who had the chat, and no one else.
    assert world.owners == {"app:c1": "user-c1"}
    # Read only while the chat is still that user's.
    assert world.read_as == {"app:c1": "user-c1"}
    # Holding the chat as of the last answer seen before its turns were read.
    assert world.versions == {"app:c1": _QUIET}


def test_a_chat_whose_memory_is_busy_waits_without_failing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World([_chat("c1")], busy=("app:c1",))
    world.install(monkeypatch)

    assert _sync() == mod.SyncResult()


def test_a_row_saved_without_the_chats_owner_is_written_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Recalled for no one as it is, however recent: the owner could never see it."""
    after = _QUIET + timedelta(minutes=1)
    world = _World([_chat("c1")], [_row("c1", at=after, owner=None)])
    world.install(monkeypatch)

    assert _sync() == mod.SyncResult(remembered=1)
    assert world.owners == {"app:c1": "user-c1"}


def test_a_chat_still_going_is_left_until_it_is_quiet(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World([_chat("c1", at=_NOW - timedelta(minutes=1))])
    world.install(monkeypatch)

    assert _sync() == mod.SyncResult()
    assert world.remembered == []


def test_a_chat_remembered_since_its_last_answer_is_not_written_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World([_chat("c1")], [_row("c1", at=_SAVED, version=_QUIET)])
    world.install(monkeypatch)

    assert _sync() == mod.SyncResult()


def test_an_answer_after_the_turns_were_read_is_written_however_late_the_save(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The pass read the chat, then waited before writing it; the answer that
    came meanwhile is not in the row, however long after it the row was saved."""
    read = _QUIET - timedelta(minutes=1)
    world = _World([_chat("c1")], [_row("c1", at=_NOW, version=read)])
    world.install(monkeypatch)

    assert _sync() == mod.SyncResult(remembered=1)


def test_a_row_saved_before_versions_is_written_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World([_chat("c1")], [_row("c1", at=_SAVED, version=None)])
    world.install(monkeypatch)

    assert _sync() == mod.SyncResult(remembered=1)


def test_a_copy_overtaken_by_a_newer_one_is_a_wait_not_a_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World([_chat("c1")], superseded=("app:c1",))
    world.install(monkeypatch)

    assert _sync() == mod.SyncResult()


@pytest.mark.parametrize(
    ("status", "turns"), [("deleting", 1), ("failed", 0), ("ingesting", 0)]
)
def test_a_chat_an_ingest_left_half_done_is_written_again(
    monkeypatch: pytest.MonkeyPatch, status: str, turns: int
) -> None:
    after = _QUIET + timedelta(seconds=1)
    world = _World([_chat("c1")], [_row("c1", at=after, status=status, turns=turns)])
    world.install(monkeypatch)

    assert _sync() == mod.SyncResult(remembered=1)


def test_a_failed_build_is_left_for_a_rebuild(monkeypatch: pytest.MonkeyPatch) -> None:
    world = _World(
        [_chat("c1")],
        [_row("c1", at=_SAVED, status="failed", turns=3, version=_QUIET)],
    )
    world.install(monkeypatch)

    assert _sync() == mod.SyncResult()


def test_a_chat_with_answers_after_its_memory_is_written_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    earlier = _QUIET - timedelta(hours=1)
    world = _World([_chat("c1")], [_row("c1", at=earlier, version=earlier)])
    world.install(monkeypatch)

    assert _sync() == mod.SyncResult(remembered=1)


def test_a_chat_id_now_another_users_is_forgotten_and_theirs_remembered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The old chat was deleted and its id reused: its memory goes, and the new
    owner's chat is not held off by it."""
    world = _World(
        [_chat("c1")],
        [_row("c1", at=_SAVED, owner="user-before", version=_QUIET)],
    )
    world.install(monkeypatch)

    assert _sync() == mod.SyncResult(remembered=1, forgotten=1)
    assert world.order == ["forget row-c1", "remember app:c1"]
    assert world.owners == {"app:c1": "user-c1"}


def test_a_reused_chat_id_waits_while_the_old_memory_is_busy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World(
        [_chat("c1")],
        [_row("c1", at=_SAVED, owner="user-before", version=_QUIET)],
        busy_rows=("row-c1",),
    )
    world.install(monkeypatch)

    assert _sync() == mod.SyncResult()
    assert world.remembered == []


def test_a_deleted_chat_is_forgotten(monkeypatch: pytest.MonkeyPatch) -> None:
    world = _World([], [_row("gone", at=_QUIET)])
    world.install(monkeypatch)

    assert _sync() == mod.SyncResult(forgotten=1)
    assert world.forgotten == ["row-gone"]


def test_a_row_replaced_since_it_was_read_is_not_forgotten(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The delete is for the attempt the pass read; the replacement is kept."""
    world = _World([], [_row("gone", at=_QUIET)], replaced_rows=("row-gone",))
    world.install(monkeypatch)

    assert _sync() == mod.SyncResult()
    assert world.forgotten == []


def test_with_no_chat_in_the_app_nothing_is_forgotten(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty read -- a restored or wrong database -- must not wipe memory."""
    world = _World([], [_row("c1", at=_QUIET)], unlisted_chats={})
    world.install(monkeypatch)

    assert _sync() == mod.SyncResult()
    assert world.forgotten == []


def test_a_chat_still_in_the_app_but_not_listed_is_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Its answers may only lack a database: the chat was not deleted."""
    world = _World([], [_row("c1", at=_QUIET)], unlisted_chats={"app:c1": "user-c1"})
    world.install(monkeypatch)

    assert _sync() == mod.SyncResult()
    assert world.forgotten == []


def test_an_unlisted_chat_now_another_users_is_forgotten(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World([], [_row("c1", at=_QUIET)], unlisted_chats={"app:c1": "user-after"})
    world.install(monkeypatch)

    assert _sync() == mod.SyncResult(forgotten=1)
    assert world.forgotten == ["row-c1"]


def test_deleted_chats_are_forgotten_before_any_chat_is_remembered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World([_chat("c1"), _chat("c2")], [_row("gone", at=_QUIET)])
    world.install(monkeypatch)

    assert _sync() == mod.SyncResult(remembered=2, forgotten=1)
    assert world.order == ["forget row-gone", "remember app:c1", "remember app:c2"]


def test_a_deleted_chat_whose_memory_is_busy_waits_without_failing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World([], [_row("gone", at=_QUIET)], busy_rows=("row-gone",))
    world.install(monkeypatch)

    assert _sync() == mod.SyncResult()


def test_uploaded_files_are_never_forgotten(monkeypatch: pytest.MonkeyPatch) -> None:
    world = _World([], [{**_row("file", at=_QUIET), "origin": "upload"}])
    world.install(monkeypatch)

    assert _sync() == mod.SyncResult()
    assert world.forgotten == []


def test_a_database_no_longer_in_the_catalog_is_not_brought_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World([_chat("c1", db="dropped")])
    world.install(monkeypatch)

    assert _sync() == mod.SyncResult()


def test_a_chat_that_fails_does_not_stop_the_others(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World([_chat("c1"), _chat("c2")], failing=("app:c1",))
    world.install(monkeypatch)

    assert _sync() == mod.SyncResult(remembered=1, failed=1)
    assert [entry[1] for entry in world.remembered] == ["app:c2"]


def test_with_the_flag_off_a_deleted_chat_is_still_forgotten(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World([_chat("kept")], [_row("gone", at=_QUIET)])
    world.install(monkeypatch)

    assert _sync(remember=False) == mod.SyncResult(forgotten=1)
    assert world.forgotten == ["row-gone"]
    assert world.remembered == []


def test_with_the_flag_off_and_no_app_memory_no_chat_is_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World([_chat("c1")])
    world.install(monkeypatch)

    assert _sync(remember=False) == mod.SyncResult()
    assert world.chats_read == 0


def test_the_flag_decides_whether_a_pass_remembers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[bool] = []
    monkeypatch.setattr(mod, "is_flag_enabled", lambda _key: False)
    monkeypatch.setattr(
        mod,
        "sync_app_chat_memory",
        lambda **kw: calls.append(kw["remember"]) or mod.SyncResult(),
    )

    asyncio.run(mod.AppChatMemoryScheduler()._run_once())

    assert calls == [False]


def test_remembering_a_chat_starts_its_graph_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    triggered: list[bool] = []
    monkeypatch.setattr(mod, "is_flag_enabled", lambda _key: True)
    monkeypatch.setattr(
        mod, "sync_app_chat_memory", lambda **_k: mod.SyncResult(remembered=2)
    )

    scheduler = mod.AppChatMemoryScheduler(on_remembered=lambda: triggered.append(True))
    asyncio.run(scheduler._run_once())

    assert triggered == [True]
