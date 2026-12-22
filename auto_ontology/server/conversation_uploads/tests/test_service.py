# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reading an uploaded transcript, naming its scope, and the ingest around it.

The store and the embedder are replaced: what is pinned here is what the
service decides -- which shapes are transcripts, what a file is called once
it is a scope, and that nothing is written for a file that is refused.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any

import pytest

from auto_ontology.server.conversation_uploads import service


@pytest.fixture(autouse=True)
def shared(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Each scope held against a reset, and ``/scope`` when released; nothing is locked."""
    scopes: list[str] = []

    @contextmanager
    def share(database_name: str) -> Iterator[None]:
        scopes.append(database_name)
        try:
            yield
        finally:
            scopes.append(f"/{database_name}")

    monkeypatch.setattr(service, "share_scope", share)
    monkeypatch.setattr(
        service.uploads_dal, "get_upload", lambda _id: {**HELD, "status": "ready"}
    )
    return scopes


CHAT = {
    "conversation_id": "1",
    "chat": [
        [
            {"role": "user", "content": "Plan the launch", "time_anchor": "March-1"},
            {"role": "assistant", "content": "Here is a plan"},
        ],
        [
            {"role": "user", "content": "Move it a week"},
            {"role": "assistant", "content": "Moved"},
        ],
    ],
}

MESSAGES = [
    {"role": "system", "content": "You are helpful"},
    {"role": "user", "content": "Hi"},
    {"role": "assistant", "content": "Hello"},
]


def _raw(payload: Any) -> bytes:
    return json.dumps(payload).encode()


# -- parse_transcript ---------------------------------------------------------


def test_chat_sessions_keep_their_session_and_number_across_them() -> None:
    turns = service.parse_transcript(_raw(CHAT))

    assert [(t.index, t.session_index) for t in turns] == [(0, 0), (1, 1)]
    assert turns[0].question == "Plan the launch"
    assert turns[0].time_anchor == "March-1"


@pytest.mark.parametrize("payload", [MESSAGES, {"messages": MESSAGES}])
def test_a_flat_message_list_is_read_with_or_without_its_key(payload: Any) -> None:
    turns = service.parse_transcript(_raw(payload))

    # The system message is not something either party said.
    assert [(t.question, t.answer) for t in turns] == [("Hi", "Hello")]


def test_an_empty_message_is_kept_beside_ones_with_text() -> None:
    turns = service.parse_transcript(
        _raw(
            [
                {"role": "user", "content": ""},
                {"role": "assistant", "content": "Still here"},
            ]
        )
    )

    assert [(t.question, t.answer) for t in turns] == [("", "Still here")]


def test_a_byte_order_mark_does_not_make_a_file_unreadable() -> None:
    assert service.parse_transcript(b"\xef\xbb\xbf" + _raw(MESSAGES))


@pytest.mark.parametrize(
    ("raw", "says"),
    [
        (b"\xff\xfe", "UTF-8"),
        (b"{not json", "not valid JSON"),
        (_raw({"chat": "hello"}), "'chat' must be a list of sessions"),
        (_raw({"chat": [[{"content": "no role"}]]}), "'chat' must be"),
        (_raw({"rows": []}), "Expected a 'chat' list"),
        (_raw("just a string"), "Expected a 'chat' list"),
        (_raw([{"role": "system", "content": "x"}]), "no user or assistant"),
        (_raw([{"role": "user"}]), "Expected a 'chat' list"),
        (_raw({"chat": [[{"role": "user"}]]}), "'chat' must be"),
        (
            _raw(
                [{"role": "user", "content": " "}, {"role": "assistant", "content": ""}]
            ),
            "Every user and assistant message is empty",
        ),
        (b"[" * 100_000 + b"]" * 100_000, "nested too deeply"),
        (b'{"n": ' + b"9" * 5000 + b"}", "nested too deeply"),
    ],
)
def test_a_file_that_is_not_a_transcript_says_why(raw: bytes, says: str) -> None:
    with pytest.raises(service.InvalidUploadError, match=says):
        service.parse_transcript(raw)


# -- names --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "name"),
    [
        ("Support Chat (June)", "support_chat_june"),
        ("already_ok_1", "already_ok_1"),
        ("  --Mixed__Case--  ", "mixed_case"),
        ("###", ""),
        ("a" * 70, "a" * 63),
    ],
)
def test_name_from(value: str, name: str) -> None:
    assert service.name_from(value) == name


def test_a_cut_name_does_not_end_on_a_separator() -> None:
    assert service.name_from("a" * 62 + " bc") == "a" * 62


@pytest.fixture
def databases(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The catalog's database names, matched as the DAL matches them."""
    names: list[str] = []

    def find(name: str) -> str | None:
        return next((n for n in names if n.lower() == name.strip().lower()), None)

    monkeypatch.setattr(service.uploads_dal, "find_database_name", find)
    return names


def test_the_scope_defaults_to_the_file_name(databases: list[str]) -> None:
    assert (
        service.resolve_scope(None, "Support Chat (June).json") == "support_chat_june"
    )


def test_a_picked_database_attaches_under_its_stored_spelling(
    databases: list[str],
) -> None:
    databases.append("Sales DB")

    assert service.resolve_scope("sales db", "x.json") == "Sales DB"


def test_a_file_named_like_an_existing_database_attaches_to_it(
    databases: list[str],
) -> None:
    databases.append("Sales_DB")

    assert service.resolve_scope("", "sales_db.json") == "Sales_DB"


def test_a_file_name_is_matched_before_it_is_normalised(
    databases: list[str],
) -> None:
    databases.append("Sales-DB")

    assert service.resolve_scope(None, "sales-db.json") == "Sales-DB"


def test_a_new_scope_name_is_normalised(databases: list[str]) -> None:
    assert service.resolve_scope("My New Scope!", "x.json") == "my_new_scope"


def test_a_name_with_nothing_usable_is_refused(databases: list[str]) -> None:
    with pytest.raises(service.InvalidUploadError, match="scope name"):
        service.resolve_scope("!!!", "x.json")


def test_the_conversation_id_defaults_to_the_file_name_without_its_path() -> None:
    assert service.resolve_conversation_id(None, "C:\\exports\\Chat 7.json") == "chat_7"
    assert service.resolve_conversation_id(" Given ", "ignored.json") == "given"


# -- upload_conversation ------------------------------------------------------


class _Store:
    """The DAL calls the service makes, recorded.

    ``start`` decides as the DAL does: a transcript that is there is refused
    unless replacing, and one that is ingesting is refused either way.
    """

    def __init__(
        self,
        *,
        exists: bool = False,
        in_progress: bool = False,
        discard_fails: bool = False,
        owners: dict[str, str | None] | None = None,
        uploaded: set[tuple[str, ...]] = frozenset(),
        files: dict[str, str] | None = None,
    ) -> None:
        self.exists = exists
        #: Who owns each transcript in the scope being uploaded to.
        self.owners = owners or {}
        #: ``(owner, scope, conversation_id[, file_name])`` of files uploaded
        #: anywhere; the file is the one :func:`_upload` sends unless named.
        self.uploaded = uploaded
        #: The file each of :attr:`owners`' transcripts was uploaded from, when
        #: not the one :func:`_upload` sends.
        self.files = files or {}
        self.in_progress = in_progress
        self.discard_fails = discard_fails
        self.calls: list[tuple[str, Any]] = []

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        dal = service.uploads_dal
        monkeypatch.setattr(dal, "find_database_name", lambda _name: None)
        monkeypatch.setattr(dal, "start_upload", self.start)
        monkeypatch.setattr(dal, "transcript_owners", self.owners_of)
        monkeypatch.setattr(dal, "uploader_files", self.files_of)
        monkeypatch.setattr(dal, "finish_ingest", self.finish)
        monkeypatch.setattr(dal, "fail_upload", self.fail)
        monkeypatch.setattr(dal, "delete_conversation_graph", self.drop_graph)
        monkeypatch.setattr(service, "_forget_vectors", self.forget)
        monkeypatch.setattr(service, "delete_conversation_upload", self.discard)
        monkeypatch.setattr(
            service.ingestion,
            "trigger_conversation_graph_build",
            lambda: self.calls.append(("trigger_build", None)),
        )

    def start(
        self, *, replace: bool, **values: Any
    ) -> service.uploads_dal.StartedUpload:
        scope, transcript = values["database_name"], values["conversation_id"]
        if self.owners.get(transcript, values["uploaded_by"]) not in (
            None,
            values["uploaded_by"],
        ):
            raise service.UploadConflictError(
                scope, transcript, in_progress=False, owned_by_another=True
            )
        if self.in_progress:
            raise service.UploadConflictError(scope, transcript, in_progress=True)
        if self.exists and not replace:
            raise service.UploadConflictError(scope, transcript, in_progress=False)
        self.calls.append(("start", values))
        return service.uploads_dal.StartedUpload(
            upload={"id": "u1", "status": "ingesting", **values},
            replacing=self.exists,
        )

    def owners_of(
        self, database_name: str, conversation_ids: list[str]
    ) -> dict[str, str | None]:
        return {i: self.owners[i] for i in conversation_ids if i in self.owners}

    def files_of(
        self,
        owner: str,
        conversation_ids: list[str],
        *,
        database_name: str | None = None,
    ) -> list[dict[str, str]]:
        found = []
        for who, scope, conversation_id, *file_name in self.uploaded:
            if (
                who == owner
                and conversation_id in conversation_ids
                and database_name in (None, scope)
            ):
                found.append(
                    {
                        "database_name": scope,
                        "conversation_id": conversation_id,
                        "file_name": file_name[0] if file_name else _FILE,
                    }
                )
        if database_name is not None:
            found.extend(
                {
                    "database_name": database_name,
                    "conversation_id": conversation_id,
                    "file_name": self.files.get(conversation_id, _FILE),
                }
                for conversation_id in conversation_ids
                if self.owners.get(conversation_id) == owner
            )
        return found

    def finish(self, upload: dict[str, Any], *, turns: int) -> dict[str, Any]:
        self.calls.append(("finish", turns))
        return {"id": upload["id"], "status": "ingested", "turns": turns}

    def fail(self, upload: dict[str, Any], *, error: str) -> dict[str, Any]:
        self.calls.append(("fail", error))
        return {"id": upload["id"], "status": "failed", "error": error}

    def discard(self, upload_id: str, *, attempt: dict[str, Any]) -> None:
        assert attempt["status"] == "failed"
        self.calls.append(("discard", upload_id))
        if self.discard_fails:
            raise service.VectorCleanupError("pgvector down")

    def drop_graph(self, database_name: str, conversation_id: str) -> int:
        self.calls.append(("drop_graph", (database_name, conversation_id)))
        return 3

    def forget(self, database_name: str, conversation_id: str, **kw: Any) -> None:
        self.calls.append(("forget", (database_name, conversation_id, kw)))

    def names(self) -> list[str]:
        return [name for name, _ in self.calls]


_FILE = "Launch Plan.json"


def _upload(**overrides: Any) -> dict[str, Any]:
    arguments: dict[str, Any] = {
        "raw": _raw(CHAT),
        "file_name": _FILE,
        "database_name": None,
        "conversation_id": None,
        "replace": False,
        "uploaded_by": "admin-1",
        **overrides,
    }
    return service.upload_conversation(**arguments)


def test_an_upload_is_recorded_ingested_and_marked_done(
    monkeypatch: pytest.MonkeyPatch, shared: list[str]
) -> None:
    store = _Store()
    store.install(monkeypatch)
    ingested: list[tuple[Any, str]] = []
    held_while_ingesting: list[str] = []

    def ingest(conversation: Any, *, database_name: str) -> int:
        ingested.append((conversation, database_name))
        held_while_ingesting.extend(shared)
        return len(conversation.turns)

    monkeypatch.setattr(service, "run_conversation_ingest", ingest)

    upload = _upload()

    assert upload == {"id": "u1", "status": "ingested", "turns": 2}
    assert store.names() == ["start", "finish", "trigger_build"]
    assert held_while_ingesting == ["launch_plan"]
    assert shared == ["launch_plan", "/launch_plan"]
    start = store.calls[0][1]
    assert start["database_name"] == "launch_plan"
    assert start["conversation_id"] == "launch_plan"
    assert start["uploaded_by"] == "admin-1"
    conversation, scope = ingested[0]
    assert scope == "launch_plan"
    assert conversation.conversation_id == "launch_plan"
    assert conversation.source == "chat"
    assert len(conversation.turns) == 2


@pytest.mark.parametrize(
    ("uploaded", "overrides", "expected"),
    [
        # First uploaded into a scope picked then, which its name doesn't give.
        ({("admin-1", "sales", "launch_plan")}, {}, ("sales", "launch_plan")),
        # Only the uploader's own file leads back to its scope.
        ({("admin-2", "sales", "launch_plan")}, {}, ("launch_plan", "launch_plan")),
        # Another of their files, whose name the suffix happens to give.
        (
            {("admin-1", "sales", "launch_plan_2", "launch_plan_2.json")},
            {},
            ("launch_plan", "launch_plan"),
        ),
        # The same file, sent from another folder.
        (
            {("admin-1", "sales", "launch_plan", "C:\\exports\\Launch Plan.json")},
            {},
            ("sales", "launch_plan"),
        ),
        # A scope asked for is the scope used.
        (
            {("admin-1", "sales", "launch_plan")},
            {"database_name": "ops"},
            ("ops", "launch_plan"),
        ),
        # A conversation id asked for is looked up as given.
        (
            {("admin-1", "sales", "notes")},
            {"conversation_id": "notes"},
            ("sales", "notes"),
        ),
    ],
)
def test_a_file_sent_again_without_a_scope_goes_back_to_its_own(
    monkeypatch: pytest.MonkeyPatch,
    uploaded: set[tuple[str, str, str]],
    overrides: dict[str, Any],
    expected: tuple[str, str],
) -> None:
    """Replacing must reach the stored copy, not write a second one elsewhere."""
    store = _Store(uploaded=uploaded)
    store.install(monkeypatch)
    monkeypatch.setattr(service, "run_conversation_ingest", lambda c, **_: len(c.turns))

    _upload(**overrides)

    start = store.calls[0][1]
    assert (start["database_name"], start["conversation_id"]) == expected


def test_a_file_in_several_scopes_is_refused_without_one_named(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Writing to the file's own scope would add a third copy, not replace one."""
    store = _Store(
        uploaded={
            ("admin-1", "sales", "launch_plan"),
            ("admin-1", "ops", "launch_plan"),
        }
    )
    store.install(monkeypatch)
    monkeypatch.setattr(service, "run_conversation_ingest", lambda *_a, **_k: 2)

    with pytest.raises(service.AmbiguousScopeError, match="'ops', 'sales'"):
        _upload(replace=True)
    assert store.calls == []

    _upload(database_name="ops", replace=True)
    start = store.calls[0][1]
    assert (start["database_name"], start["conversation_id"]) == ("ops", "launch_plan")


def test_a_file_sent_again_finds_its_scope_under_a_name_moved_past_another(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _Store(
        uploaded={("admin-1", "sales", "launch_plan_2")},
        owners={"launch_plan": "admin-2", "launch_plan_2": "admin-1"},
    )
    store.install(monkeypatch)
    monkeypatch.setattr(service, "run_conversation_ingest", lambda c, **_: len(c.turns))

    _upload()

    start = store.calls[0][1]
    assert (start["database_name"], start["conversation_id"]) == (
        "sales",
        "launch_plan_2",
    )


@pytest.mark.parametrize(
    ("owners", "expected"),
    [
        ({"launch_plan": "admin-2"}, "launch_plan_2"),
        ({"launch_plan": "admin-2", "launch_plan_2": "admin-3"}, "launch_plan_3"),
        ({"launch_plan": "admin-2", "launch_plan_2": "admin-1"}, "launch_plan_2"),
        ({"launch_plan": "admin-1"}, "launch_plan"),
        ({"launch_plan": None}, "launch_plan"),
        # The name before theirs was deleted since: still their own.
        ({"launch_plan_2": "admin-1"}, "launch_plan_2"),
        ({"launch_plan": None, "launch_plan_3": "admin-1"}, "launch_plan_3"),
    ],
)
def test_a_file_named_like_another_users_transcript_gets_its_own(
    monkeypatch: pytest.MonkeyPatch,
    owners: dict[str, str | None],
    expected: str,
) -> None:
    """Two users' ``launch_plan.json`` are two transcripts, and each user's next
    upload of the file lands on their own again."""
    store = _Store(owners=owners)
    store.install(monkeypatch)
    monkeypatch.setattr(service, "run_conversation_ingest", lambda c, **_: len(c.turns))

    _upload()

    assert store.calls[0][1]["conversation_id"] == expected


@pytest.mark.parametrize(
    ("owners", "expected"),
    [
        # Their own launch_plan_2.json, not a copy of this file moved past a name.
        ({"launch_plan_2": "admin-1"}, "launch_plan"),
        ({"launch_plan": "admin-2", "launch_plan_2": "admin-1"}, "launch_plan_3"),
    ],
)
def test_another_of_the_uploaders_files_is_not_taken_for_this_one(
    monkeypatch: pytest.MonkeyPatch,
    owners: dict[str, str | None],
    expected: str,
) -> None:
    """Replacing ``launch_plan_2`` with ``Launch Plan.json`` would lose a file."""
    store = _Store(owners=owners, files={"launch_plan_2": "launch_plan_2.json"})
    store.install(monkeypatch)
    monkeypatch.setattr(service, "run_conversation_ingest", lambda c, **_: len(c.turns))

    _upload()

    assert store.calls[0][1]["conversation_id"] == expected


def test_a_requested_id_another_user_owns_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _Store(owners={"plan": "admin-2"})
    store.install(monkeypatch)

    with pytest.raises(service.ConversationOwnedError):
        _upload(conversation_id="plan", replace=True)

    assert store.calls == []


def test_an_unreadable_file_writes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    store = _Store()
    store.install(monkeypatch)

    with pytest.raises(service.InvalidUploadError):
        _upload(raw=b"[]")

    assert store.calls == []


def test_an_existing_conversation_is_not_replaced_unasked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _Store(exists=True)
    store.install(monkeypatch)

    with pytest.raises(service.ConversationExistsError, match="replace=true"):
        _upload()

    assert store.calls == []


@pytest.mark.parametrize("replace", [False, True])
def test_a_conversation_still_ingesting_is_not_taken_over(
    monkeypatch: pytest.MonkeyPatch, replace: bool
) -> None:
    store = _Store(exists=True, in_progress=True)
    store.install(monkeypatch)

    with pytest.raises(service.UploadInProgressError, match="still being ingested"):
        _upload(replace=replace)

    assert store.calls == []


def test_replacing_drops_the_old_graph_before_the_turns_are_renumbered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _Store(exists=True)
    store.install(monkeypatch)

    def ingest(conversation: Any, **_k: Any) -> int:
        store.calls.append(("ingest", None))
        return len(conversation.turns)

    monkeypatch.setattr(service, "run_conversation_ingest", ingest)

    _upload(replace=True)

    assert store.names() == [
        "start",
        "drop_graph",
        "forget",
        "ingest",
        "finish",
        "trigger_build",
    ]
    assert store.calls[2][1] == (
        "launch_plan",
        "launch_plan",
        {"include_turns": False},
    )


@pytest.mark.parametrize("discard_fails", [False, True])
def test_a_failed_ingest_is_told_and_not_kept(
    monkeypatch: pytest.MonkeyPatch, discard_fails: bool
) -> None:
    store = _Store(discard_fails=discard_fails)
    store.install(monkeypatch)

    def explode(*_a: Any, **_k: Any) -> None:
        raise RuntimeError("embedding endpoint returned 401 " + "x" * 1000)

    monkeypatch.setattr(service, "run_conversation_ingest", explode)

    with pytest.raises(service.IngestFailedError) as caught:
        _upload()

    assert store.names() == ["start", "fail", "discard"]
    assert store.calls[2][1] == "u1"
    assert caught.value.upload["status"] == "failed"
    assert str(caught.value).startswith("embedding endpoint returned 401")
    assert len(store.calls[1][1]) == 500


def test_a_failed_ingest_whose_row_was_taken_deletes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _Store()
    store.install(monkeypatch)
    monkeypatch.setattr(service.uploads_dal, "fail_upload", lambda *_a, **_k: None)

    def explode(*_a: Any, **_k: Any) -> None:
        raise RuntimeError("embedding endpoint down")

    monkeypatch.setattr(service, "run_conversation_ingest", explode)

    with pytest.raises(service.IngestFailedError, match="embedding endpoint down"):
        _upload()

    assert "discard" not in store.names()


@pytest.mark.parametrize(("embedded", "fails"), [(0, True), (1, True), (2, False)])
def test_turns_left_without_vectors_fail_the_upload(
    monkeypatch: pytest.MonkeyPatch, embedded: int, fails: bool
) -> None:
    store = _Store()
    store.install(monkeypatch)
    monkeypatch.setattr(service, "run_conversation_ingest", lambda *_a, **_k: embedded)

    if fails:
        with pytest.raises(service.IngestFailedError, match=f"Only {embedded} of 2"):
            _upload()
        assert store.names() == ["start", "fail", "discard"]
    else:
        assert _upload()["status"] == "ingested"


def test_a_turn_with_nothing_said_is_not_expected_to_have_a_vector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _Store()
    store.install(monkeypatch)
    monkeypatch.setattr(service, "run_conversation_ingest", lambda *_a, **_k: 1)
    blank_then_said = [
        {"role": "user", "content": ""},
        {"role": "assistant", "content": ""},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
    ]

    assert _upload(raw=_raw(blank_then_said))["turns"] == 2


@pytest.mark.parametrize(
    ("queued", "triggers"), [({"id": "u1", "status": "ingested"}, 1), (None, 0)]
)
def test_a_rebuild_is_queued_and_the_builder_nudged(
    monkeypatch: pytest.MonkeyPatch, queued: Any, triggers: int
) -> None:
    nudged: list[None] = []
    monkeypatch.setattr(service.uploads_dal, "request_rebuild", lambda _id: queued)
    monkeypatch.setattr(
        service.ingestion,
        "trigger_conversation_graph_build",
        lambda: nudged.append(None),
    )

    assert service.rebuild_conversation_graph("u1") == queued
    assert len(nudged) == triggers


def test_a_rebuild_while_building_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    def busy(_id: str) -> None:
        raise service.UploadConflictError("scope", "c1", in_progress=True)

    monkeypatch.setattr(service.uploads_dal, "request_rebuild", busy)

    with pytest.raises(service.UploadInProgressError):
        service.rebuild_conversation_graph("u1")


def test_an_upload_taken_away_while_ingesting_is_not_reported_done(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _Store()
    store.install(monkeypatch)
    monkeypatch.setattr(service, "run_conversation_ingest", lambda *_a, **_k: 2)
    monkeypatch.setattr(service.uploads_dal, "finish_ingest", lambda *_a, **_k: None)

    with pytest.raises(service.UploadLostError, match="replaced, deleted or reset"):
        _upload()


HELD = {
    "id": "u1",
    "database_name": "scope",
    "conversation_id": "c1",
    "status": "deleting",
}


def _held(
    monkeypatch: pytest.MonkeyPatch,
    order: list[str] | None = None,
    *,
    still_held: bool = True,
) -> None:
    def hold(upload_id: str, **_k: Any) -> dict[str, Any]:
        if order is not None:
            order.append(f"hold:{upload_id}")
        return HELD

    @contextmanager
    def holding(held: dict[str, Any]) -> Iterator[bool]:
        if order is not None:
            order.append(f"lock:{held['id']}")
        yield still_held
        if order is not None:
            order.append(f"unlock:{held['id']}")

    monkeypatch.setattr(service.uploads_dal, "hold_for_delete", hold)
    monkeypatch.setattr(service.uploads_dal, "holding_delete", holding)


def test_deleting_holds_the_row_then_clears_the_vectors_then_the_rows(
    monkeypatch: pytest.MonkeyPatch, shared: list[str]
) -> None:
    order: list[str] = []
    _held(monkeypatch, order)
    deleted = service.DeletedUpload(
        database_name="scope", conversation_id="c1", scope_removed=True
    )

    def delete_rows(held: dict[str, Any]) -> service.DeletedUpload:
        order.append(f"rows:{held['id']}")
        return deleted

    monkeypatch.setattr(service.uploads_dal, "delete_upload", delete_rows)
    monkeypatch.setattr(
        service,
        "_forget_vectors",
        lambda db, conv, *, include_turns: order.append(
            f"vectors:{db}/{conv}:{include_turns}"
        ),
    )

    assert service.delete_conversation_upload("u1") is deleted
    # Under the row's lock: a replacement taking over a lapsed hold waits, so
    # the vectors cleared are this upload's, not the replacement's.
    assert order == [
        "hold:u1",
        "lock:u1",
        "vectors:scope/c1:True",
        "rows:u1",
        "unlock:u1",
    ]
    assert shared == ["scope", "/scope"]


def test_a_hold_lost_before_the_vectors_clears_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A replacement took the row over: the transcript's vectors are its now."""
    _held(monkeypatch, still_held=False)
    monkeypatch.setattr(
        service, "_forget_vectors", lambda *_a, **_k: pytest.fail("vectors touched")
    )
    monkeypatch.setattr(
        service.uploads_dal, "delete_upload", lambda _held: pytest.fail("rows deleted")
    )

    with pytest.raises(service.UploadInProgressError):
        service.delete_conversation_upload("u1")


def test_a_failed_vector_cleanup_keeps_the_rows_for_a_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _held(monkeypatch)
    failed: list[str] = []

    def broken(*_a: Any, **_k: Any) -> None:
        raise service.VectorCleanupError("pgvector down")

    monkeypatch.setattr(service, "_forget_vectors", broken)
    monkeypatch.setattr(
        service.uploads_dal,
        "fail_delete",
        lambda held, *, error: failed.append(error),
    )
    monkeypatch.setattr(
        service.uploads_dal, "delete_upload", lambda _held: pytest.fail("rows deleted")
    )

    with pytest.raises(service.VectorCleanupError):
        service.delete_conversation_upload("u1")
    assert failed == ["pgvector down"]


def test_an_upload_still_held_is_not_deleted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def taken(_upload_id: str, **_k: Any) -> None:
        raise service.UploadConflictError("scope", "c1", in_progress=True)

    monkeypatch.setattr(service.uploads_dal, "hold_for_delete", taken)
    monkeypatch.setattr(
        service, "_forget_vectors", lambda *_a, **_k: pytest.fail("vectors touched")
    )

    with pytest.raises(service.UploadInProgressError):
        service.delete_conversation_upload("u1")


def test_a_hold_lost_before_the_rows_are_deleted_is_a_conflict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _held(monkeypatch)
    monkeypatch.setattr(service, "_forget_vectors", lambda *_a, **_k: None)
    monkeypatch.setattr(service.uploads_dal, "delete_upload", lambda _held: None)

    with pytest.raises(service.UploadInProgressError):
        service.delete_conversation_upload("u1")


@pytest.mark.parametrize("gone", ["before", "at_hold"])
def test_deleting_a_missing_upload_touches_no_vectors(
    monkeypatch: pytest.MonkeyPatch, gone: str
) -> None:
    if gone == "before":
        monkeypatch.setattr(service.uploads_dal, "get_upload", lambda _id: None)
    monkeypatch.setattr(service.uploads_dal, "hold_for_delete", lambda _id, **_k: None)
    monkeypatch.setattr(
        service, "_forget_vectors", lambda *_a, **_k: pytest.fail("vectors touched")
    )

    assert service.delete_conversation_upload("missing") is None


def test_every_collection_is_tried_and_a_failure_is_raised(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import auto_ontology.vdb as vdb

    tried: list[str] = []

    class Broken:
        def __init__(self, name: str) -> None:
            self.name = name

        def delete_by_conversation(self, *_: str) -> int:
            tried.append(self.name)
            raise ConnectionError("pgvector down")

    for factory in (
        "get_conversation_vdb",
        "get_conversation_semantic_vdb",
        "get_one_hop_path_vdb",
    ):
        monkeypatch.setattr(vdb, factory, lambda name=factory: Broken(name))

    with pytest.raises(service.VectorCleanupError, match="turn, graph, path vectors"):
        service._forget_vectors("scope", "c1", include_turns=True)

    assert tried == [
        "get_conversation_vdb",
        "get_conversation_semantic_vdb",
        "get_one_hop_path_vdb",
    ]


def test_invalid_embedding_dimensions_do_not_block_transcript_vector_cleanup(
    monkeypatch: pytest.MonkeyPatch, shared: list[str]
) -> None:
    """Metadata-only deletes remain retryable when embedding config is broken."""
    import auto_ontology.vdb as vdb
    import auto_ontology.vdb.postgres as postgres

    monkeypatch.setenv("EMBEDDING_DIMENSIONS", "invalid")
    monkeypatch.setattr(
        vdb, "get_postgres_connection_string", lambda: "postgresql://test/db"
    )
    order: list[str] = []
    queries: list[object] = []
    _held(monkeypatch, order)
    monkeypatch.setattr(
        service.uploads_dal,
        "delete_upload",
        lambda held: (
            order.append(f"rows:{held['id']}")
            or service.DeletedUpload(
                database_name="scope", conversation_id="c1", scope_removed=False
            )
        ),
    )

    original_delete = postgres.PostgresVDB.delete_by_conversation

    def record_delete(
        store: postgres.PostgresVDB, database_name: str, conversation_id: str
    ) -> int:
        order.append(f"vectors:{store.collection_name}")
        return original_delete(store, database_name, conversation_id)

    monkeypatch.setattr(postgres.PostgresVDB, "delete_by_conversation", record_delete)

    class Cursor:
        rowcount = 1

        def __enter__(self) -> "Cursor":
            return self

        def __exit__(self, *_: object) -> None:
            return None

        def execute(self, *_: object) -> None:
            queries.append(_[0])

        def fetchone(self) -> tuple[int]:
            return (1,)

    class Connection:
        def __enter__(self) -> "Connection":
            return self

        def __exit__(self, *_: object) -> None:
            return None

        def cursor(self) -> Cursor:
            return Cursor()

    def connect(_connection_string: str) -> Connection:
        return Connection()

    monkeypatch.setattr(postgres.psycopg, "connect", connect)

    deleted = service.delete_conversation_upload("u1")

    assert deleted is not None
    assert order == [
        "hold:u1",
        "lock:u1",
        "vectors:conversation",
        "vectors:conversation_semantic",
        "vectors:1hop_pathes",
        "rows:u1",
        "unlock:u1",
    ]
    assert len(queries) == 6
    assert shared == ["scope", "/scope"]


_VERSION = datetime(2026, 12, 1, 9, 30, tzinfo=timezone.utc)


def test_an_older_copy_of_an_app_chat_is_refused_as_superseded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def newer(**_values: Any) -> None:
        raise service.UploadConflictError(
            "sales", "app:c1", in_progress=False, superseded=True
        )

    monkeypatch.setattr(service.uploads_dal, "start_upload", newer)

    with pytest.raises(service.UploadSupersededError, match="newer version"):
        service.remember_conversation(
            [service.Turn(question="q", answer="a", index=0)],
            scope="sales",
            transcript="app:c1",
            label="Orders",
            origin="app",
            owner="user-7",
            source_version=_VERSION,
        )


def test_an_app_chat_is_remembered_over_its_last_copy(
    monkeypatch: pytest.MonkeyPatch, shared: list[str]
) -> None:
    store = _Store(exists=True)
    store.install(monkeypatch)
    monkeypatch.setattr(service, "run_conversation_ingest", lambda *_a, **_k: 2)
    turns = [
        service.Turn(question="How many orders?", answer="12", index=0),
        service.Turn(question="And last week?", answer="9", index=1),
    ]

    row = service.remember_conversation(
        turns,
        scope="sales",
        transcript="app:c1",
        label="Orders",
        origin="app",
        owner="user-7",
        source_version=_VERSION,
    )

    assert row["status"] == "ingested"
    start = dict(store.calls)["start"]
    assert (
        start["file_name"],
        start["origin"],
        start["uploaded_by"],
        start["source_version"],
    ) == ("Orders", "app", "user-7", _VERSION)
    assert "trigger_build" not in store.names()
    assert shared == ["sales", "/sales"]
