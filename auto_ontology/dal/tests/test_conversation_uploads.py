# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Uploaded transcripts on Postgres: the row, its scope, and what a delete takes.

Concentrated on the places this module decides something a plain row does
not.

The first is a second upload of the same transcript. Unasked, it is refused
and writes nothing; asked to replace, it takes over the row, and the row it
leaves describes the new file -- a status, error and turn count carried over
from the previous attempt would report that attempt's outcome as this one's.
An attempt still ingesting holds the transcript against both, and one whose
lease ran out cannot write its outcome onto the row that replaced it.

The second is the scope. Removing an upload removes its turns and graph, and
the scope's database with them when nothing else needs it. "Nothing else" is
pinned case by case, because each is a way to lose something that was not
uploaded: another transcript in the scope, an ingested schema, a zone, a
connection stored on the row, and a connection held in Vault, which leaves the
row's ``connection`` null and so looks exactly like a scope made for an
upload -- as does a Vault that cannot be asked.

Needs a migrated database and skips without one.
"""

from __future__ import annotations

import logging
import os
import threading
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

pytest.importorskip("sqlalchemy")

from sqlalchemy import Table, func, select  # noqa: E402

from auto_ontology.dal import conversation_uploads as dal  # noqa: E402
from auto_ontology.dal import schema as s  # noqa: E402
from auto_ontology.dal import slack as slack_dal  # noqa: E402
from auto_ontology.dal.session import store, write_transaction  # noqa: E402

logger = logging.getLogger(__name__)


@pytest.fixture(scope="module", autouse=True)
def require_schema() -> None:
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set")
    try:
        store().query_read("SELECT 1 FROM conversation_upload LIMIT 1")
    except Exception as exc:  # noqa: BLE001
        logger.exception("The conversation_upload schema probe failed")
        pytest.skip(f"auto_ontology schema unavailable (alembic upgrade head): {exc}")


@pytest.fixture(autouse=True)
def no_vault(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dal, "has_secret", lambda _name: False)


@pytest.fixture
def scope() -> Iterator[str]:
    """A scope name unique to this test; every database it names is removed after."""
    value = f"cu_{uuid.uuid4().hex[:8]}"
    yield value
    store().query_write(s.zone.delete().where(s.zone.c.name == value))
    store().query_write(
        s.catalog_database.delete().where(s.catalog_database.c.name.like(f"{value}%"))
    )


def _start(scope: str, conversation_id: str = "c1", **values: Any) -> dict[str, Any]:
    return _started(scope, conversation_id, **values).upload


def _started(
    scope: str, conversation_id: str = "c1", *, replace: bool = False, **values: Any
) -> dal.StartedUpload:
    return dal.start_upload(
        database_name=scope,
        conversation_id=conversation_id,
        file_name=values.get("file_name", f"{conversation_id}.json"),
        size_bytes=values.get("size_bytes", 10),
        uploaded_by=values.get("uploaded_by", "admin-1"),
        replace=replace,
        origin=values.get("origin", "upload"),
        source_version=values.get("source_version"),
    )


def _ingested(scope: str, conversation_id: str = "c1") -> dict[str, Any]:
    """An upload whose attempt is over, so it can be replaced or deleted."""
    upload = dal.finish_ingest(_start(scope, conversation_id), turns=1)
    assert upload is not None
    return upload


def _delete(upload_id: str) -> dal.DeletedUpload | None:
    """Delete as the service does: hold the row, then delete it."""
    held = dal.hold_for_delete(upload_id)
    assert held is not None
    return dal.delete_upload(held)


def _backdate(upload: dict[str, Any], by: timedelta) -> dict[str, Any]:
    """*upload* as an attempt started *by* ago."""
    store().query_write(
        s.conversation_upload.update()
        .where(s.conversation_upload.c.id == upload["id"])
        .values(uploaded_at=upload["uploaded_at"] - by)
    )
    return dal.get_upload(upload["id"])


def _database_id(name: str) -> str | None:
    rows = store().query_read(
        select(s.catalog_database.c.id).where(s.catalog_database.c.name == name)
    )
    return str(rows[0]["id"]) if rows else None


def _add_turn(scope: str, conversation_id: str, index: int = 0) -> None:
    store().query_write(
        s.conversation.insert().values(
            database_id=_database_id(scope),
            conversation_id=conversation_id,
            source="chat",
            turn_index=index,
            question="q",
            answer="a",
        )
    )


def _add_graph(scope: str, conversation_id: str) -> None:
    """Two nodes and an edge between them."""
    database_id = _database_id(scope)
    ids = [
        store().query_write(
            s.conversation_node.insert()
            .values(
                database_id=database_id,
                conversation_id=conversation_id,
                name=name,
                normalized_name=name,
                type="Thing",
                kinds=["object"],
            )
            .returning(s.conversation_node.c.id)
        )[0]["id"]
        for name in ("alpha", "beta")
    ]
    store().query_write(
        s.conversation_edge.insert().values(
            source_id=ids[0], target_id=ids[1], type="knowledge", role="uses"
        )
    )


def _add_note(scope: str, conversation_id: str) -> None:
    store().query_write(
        s.conversation_digest.insert().values(
            database_id=_database_id(scope),
            conversation_id=conversation_id,
            first_turn=0,
            last_turn=0,
            note="[0] User said something.",
        )
    )


def _count(table: Table, scope: str, conversation_id: str | None = None) -> int:
    query = (
        select(func.count().label("n"))
        .select_from(table)
        .where(table.c.database_id == _database_id(scope))
    )
    if conversation_id is not None:
        query = query.where(table.c.conversation_id == conversation_id)
    return int(store().query_read(query)[0]["n"])


def _edges(scope: str) -> int:
    nodes = select(s.conversation_node.c.id).where(
        s.conversation_node.c.database_id == _database_id(scope)
    )
    return int(
        store().query_read(
            select(func.count().label("n"))
            .select_from(s.conversation_edge)
            .where(s.conversation_edge.c.source_id.in_(nodes))
        )[0]["n"]
    )


# -- the row ------------------------------------------------------------------


def test_an_upload_creates_its_scope_and_starts_ingesting(scope: str) -> None:
    upload = _start(scope)

    assert _database_id(scope) is not None
    assert upload["database_name"] == scope
    assert upload["status"] == "ingesting"
    assert upload["turns"] == 0
    assert upload["uploaded_by"] == "admin-1"
    assert dal.get_upload(upload["id"]) == upload


def test_an_upload_into_an_existing_database_reuses_it(scope: str) -> None:
    store().query_write(s.catalog_database.insert().values(name=scope))
    before = _database_id(scope)

    _start(scope)

    assert _database_id(scope) == before


def test_a_replace_takes_over_the_row_and_describes_the_new_file(
    scope: str,
) -> None:
    first = _start(scope, file_name="old.json", size_bytes=10)
    dal.fail_upload(first, error="embedding failed")

    started = _started(scope, file_name="new.json", size_bytes=99, replace=True)
    second = started.upload

    assert started.replacing
    assert second["id"] == first["id"]
    assert second["file_name"] == "new.json"
    assert second["size_bytes"] == 99
    assert second["uploaded_by"] == "admin-1"
    assert second["status"] == "ingesting"
    assert second["error"] is None
    assert second["uploaded_at"] > first["uploaded_at"]


def test_another_users_transcript_is_refused_even_with_replace(scope: str) -> None:
    """Taking the row over would hand the new uploader the owner's memory."""
    first = _ingested(scope)

    with pytest.raises(dal.UploadConflictError) as caught:
        _started(scope, file_name="new.json", uploaded_by="admin-2", replace=True)

    assert caught.value.owned_by_another
    assert dal.get_upload(first["id"]) == first


def test_a_transcript_with_no_owner_is_claimed_by_a_replace(scope: str) -> None:
    first = dal.finish_ingest(_start(scope, uploaded_by=None), turns=1)
    assert first is not None

    started = _started(scope, uploaded_by="admin-2", replace=True)

    assert started.upload["id"] == first["id"]
    assert started.upload["uploaded_by"] == "admin-2"


def test_transcript_owners_names_who_holds_each_id(scope: str) -> None:
    _start(scope, "mine")
    _start(scope, "nobodys", uploaded_by=None)

    assert dal.transcript_owners(scope, ["mine", "nobodys", "free"]) == {
        "mine": "admin-1",
        "nobodys": None,
    }
    assert dal.transcript_owners(f"{scope}-other", ["mine"]) == {}
    assert dal.transcript_owners(scope, []) == {}


def test_uploader_files_names_the_uploaders_files_and_where_they_are(
    scope: str,
) -> None:
    _start(scope, "mine", file_name="Mine.json")
    _start(scope, "theirs", uploaded_by="admin-2")
    _start(scope, "app:chat", origin="app")
    _start(f"{scope}-b", "mine", file_name="Mine.json")
    mine = [
        {"database_name": scope, "conversation_id": "mine", "file_name": "Mine.json"},
        {
            "database_name": f"{scope}-b",
            "conversation_id": "mine",
            "file_name": "Mine.json",
        },
    ]

    assert dal.uploader_files("admin-1", ["mine", "theirs"]) == mine
    assert dal.uploader_files("admin-1", ["mine"], database_name=scope) == mine[:1]
    assert dal.uploader_files("admin-1", ["theirs", "app:chat"]) == []
    assert dal.uploader_files("admin-1", []) == []


def test_a_new_transcript_is_not_a_replacement(scope: str) -> None:
    assert not _started(scope).replacing


def test_an_upload_already_there_is_refused_unasked_and_left_as_it_was(
    scope: str,
) -> None:
    first = _ingested(scope)

    with pytest.raises(dal.UploadConflictError) as caught:
        _start(scope, file_name="other.json")

    assert not caught.value.in_progress
    assert dal.get_upload(first["id"]) == first


def test_turns_ingested_outside_the_app_are_refused_unasked(scope: str) -> None:
    store().query_write(s.catalog_database.insert().values(name=scope))
    _add_turn(scope, "from_cli")

    with pytest.raises(dal.UploadConflictError):
        _start(scope, "from_cli")

    assert _count(s.conversation_upload, scope) == 0
    assert _started(scope, "from_cli", replace=True).replacing


def test_a_refused_upload_to_a_new_scope_leaves_no_scope(
    scope: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(dal, "_has_turns", lambda *_: True)

    with pytest.raises(dal.UploadConflictError):
        _start(scope)

    assert _database_id(scope) is None


@pytest.mark.parametrize("replace", [False, True])
def test_a_transcript_still_ingesting_is_held(scope: str, replace: bool) -> None:
    first = _start(scope)

    with pytest.raises(dal.UploadConflictError) as caught:
        _started(scope, file_name="other.json", replace=replace)

    assert caught.value.in_progress
    assert dal.get_upload(first["id"]) == first


def test_an_attempt_past_its_lease_can_be_replaced_and_not_overwrite_it(
    scope: str,
) -> None:
    stale = _backdate(_start(scope), dal.INGEST_LEASE + timedelta(minutes=1))

    current = _started(scope, file_name="new.json", replace=True).upload

    # Same upload ID, owner and ingesting status; only the attempt differs.
    with write_transaction(), pytest.raises(dal.LostIngestAttempt):
        dal.lock_ingest_attempt(stale)
    assert dal.finish_ingest(stale, turns=99) is None
    assert dal.fail_upload(stale, error="late") is None
    assert dal.get_upload(current["id"]) == current
    assert dal.finish_ingest(current, turns=3)["turns"] == 3


def test_status_moves_to_ingested_or_failed(scope: str) -> None:
    upload = _start(scope)

    failed = dal.fail_upload(upload, error="boom")
    assert (failed["status"], failed["error"]) == ("failed", "boom")

    done = dal.finish_ingest(upload, turns=7)
    assert (done["status"], done["turns"], done["error"]) == ("ingested", 7, None)


def test_only_a_live_ingesting_attempt_is_in_progress(scope: str) -> None:
    upload = _start(scope)
    assert dal.in_progress(upload)
    assert not dal.in_progress(
        _backdate(upload, dal.INGEST_LEASE + timedelta(minutes=1))
    )
    assert not dal.in_progress(dal.finish_ingest(dal.get_upload(upload["id"]), turns=1))


# -- the graph build queue ----------------------------------------------------

#: Far enough back that the test's rows are the oldest waiting, whatever else
#: the database holds: the queue is global, oldest first.
_LONG_AGO = timedelta(days=10_000)


def _waiting(scope: str, conversation_id: str = "c1", *, age: int = 0) -> dict:
    """An ingested upload, older than anything else in the queue by *age* days."""
    return _backdate(_ingested(scope, conversation_id), _LONG_AGO + timedelta(days=age))


def _claim() -> dict:
    claimed = dal.claim_next_build()
    assert claimed is not None
    return claimed


def _lapse(upload: dict) -> dict:
    store().query_write(
        s.conversation_upload.update()
        .where(s.conversation_upload.c.id == upload["id"])
        .values(build_heartbeat_at=func.now() - dal.BUILD_LEASE - timedelta(minutes=1))
    )
    return dal.get_upload(upload["id"])


def test_the_oldest_waiting_upload_is_claimed_first_as_building(scope: str) -> None:
    newer = _waiting(scope, "c1")
    older = _waiting(scope, "c2", age=1)

    first = _claim()
    second = _claim()

    assert [first["id"], second["id"]] == [older["id"], newer["id"]]
    assert first["status"] == "building"
    assert first["build_heartbeat_at"] is not None
    assert dal.in_progress(first)


def test_builds_claimed_at_once_are_each_a_different_upload(scope: str) -> None:
    waiting = {_waiting(scope, f"c{i}", age=i)["id"] for i in range(4)}
    start = threading.Barrier(4)

    def claim() -> dict:
        start.wait()
        return _claim()

    with ThreadPoolExecutor(max_workers=4) as pool:
        claimed = [future.result() for future in [pool.submit(claim) for _ in range(4)]]

    assert {upload["id"] for upload in claimed} == waiting


def test_a_build_is_claimed_again_only_once_its_heartbeat_lapses(scope: str) -> None:
    upload = _waiting(scope, age=1)
    # The next claim takes this one, never a real upload in the database.
    other = _waiting(scope, "c2")
    building = _claim()
    assert building["id"] == upload["id"]

    assert _claim()["id"] == other["id"]

    assert not dal.in_progress(_lapse(building))
    assert _claim()["id"] == upload["id"]


def test_a_build_taken_over_while_it_ran_writes_nothing_more(scope: str) -> None:
    _waiting(scope)
    first = _claim()
    assert dal.heartbeat_build(first)

    _lapse(first)
    second = _claim()
    assert second["id"] == first["id"]
    assert second["build_claimed_at"] != first["build_claimed_at"]

    assert not dal.heartbeat_build(first)
    assert dal.finish_build(first) is None
    assert dal.fail_build(first, error="late") is None
    assert dal.heartbeat_build(second)
    assert dal.finish_build(second)["status"] == "ready"


def test_only_the_build_holding_the_claim_holds_the_build(scope: str) -> None:
    _waiting(scope)
    first = _claim()
    assert _holds(first)

    second = _claim_after(_lapse(first))

    assert not _holds(first)
    assert _holds(second)
    dal.finish_build(second)
    assert not _holds(second)


def _holds(upload: dict[str, Any]) -> bool:
    with write_transaction():
        return dal.holds_build(upload)


def test_whether_a_build_holds_its_claim_is_asked_inside_a_transaction(
    scope: str,
) -> None:
    _waiting(scope)

    with pytest.raises(RuntimeError, match="write_transaction"):
        dal.holds_build(_claim())


def _claim_after(lapsed: dict) -> dict:
    claimed = _claim()
    assert claimed["id"] == lapsed["id"]
    return claimed


def test_a_claim_held_in_a_transaction_cannot_be_taken_until_it_ends(
    scope: str,
) -> None:
    upload = _waiting(scope, age=1)
    building = _lapse(_claim())
    assert building["id"] == upload["id"]

    with ThreadPoolExecutor(max_workers=1) as other:
        with write_transaction():
            assert dal.holds_build(building)
            taken = other.submit(dal.claim_next_build).result(timeout=10)
            assert taken is None or taken["id"] != upload["id"]
        assert other.submit(_claim).result(timeout=10)["id"] == upload["id"]


def test_a_build_whose_row_was_held_for_delete_writes_nothing(scope: str) -> None:
    _waiting(scope)
    building = _lapse(_claim())

    held = dal.hold_for_delete(building["id"])

    assert held["status"] == "deleting"
    assert not dal.heartbeat_build(building)
    assert dal.finish_build(building) is None
    assert dal.get_upload(building["id"])["status"] == "deleting"


def test_a_finished_build_is_ready(scope: str) -> None:
    _waiting(scope)

    ready = dal.finish_build(_claim())

    assert ready["status"] == "ready"
    assert ready["graph_built_at"] is not None
    assert ready["build_heartbeat_at"] is None
    assert not dal.in_progress(ready)


def test_a_build_in_progress_holds_the_transcript(scope: str) -> None:
    _waiting(scope)
    building = _claim()

    with pytest.raises(dal.UploadConflictError) as replaced:
        _started(scope, file_name="new.json", replace=True)
    with pytest.raises(dal.UploadConflictError) as deleted:
        dal.hold_for_delete(building["id"])

    assert replaced.value.in_progress and deleted.value.in_progress


# -- rebuild ------------------------------------------------------------------


def test_a_built_graph_can_be_queued_again(scope: str) -> None:
    _waiting(scope)
    ready = dal.finish_build(_claim())

    queued = dal.request_rebuild(ready["id"])

    assert queued["status"] == "ingested"
    assert queued["graph_built_at"] == ready["graph_built_at"]


def test_a_failed_build_is_queued_again_without_its_error(scope: str) -> None:
    _waiting(scope)
    failed = dal.fail_build(_claim(), error="429 Too Many Requests")

    queued = dal.request_rebuild(failed["id"])

    assert (queued["status"], queued["error"], queued["turns"]) == ("ingested", None, 1)
    assert queued["build_claimed_at"] is None


def test_a_delete_that_stopped_part_way_is_not_rebuilt(scope: str) -> None:
    upload = _ingested(scope)
    held = dal.hold_for_delete(upload["id"])
    _backdate(held, dal.DELETE_LEASE + timedelta(minutes=1))

    with pytest.raises(dal.NotBuildableError, match="delete it again"):
        dal.request_rebuild(upload["id"])

    assert dal.get_upload(upload["id"])["status"] == "deleting"


def test_a_hold_for_one_attempt_leaves_a_later_one_alone(scope: str) -> None:
    upload = _ingested(scope)
    failed = dal.fail_upload(upload, error="embedding down")
    replaced = _backdate(failed, timedelta(seconds=-1))

    assert dal.hold_for_delete(upload["id"], attempt=failed) is None
    assert dal.get_upload(upload["id"])["uploaded_at"] == replaced["uploaded_at"]
    assert dal.hold_for_delete(upload["id"], attempt=replaced)["status"] == "deleting"


def test_a_delete_that_failed_is_kept_to_be_deleted_again_at_once(scope: str) -> None:
    upload = _ingested(scope)
    held = dal.hold_for_delete(upload["id"])

    stopped = dal.fail_delete(held, error="pgvector down")

    assert (stopped["status"], stopped["error"]) == ("deleting", "pgvector down")
    assert not dal.in_progress(stopped)
    with pytest.raises(dal.NotBuildableError, match="delete it again"):
        dal.request_rebuild(upload["id"])
    again = dal.hold_for_delete(upload["id"])
    assert (again["status"], again["error"]) == ("deleting", None)
    assert dal.in_progress(again)


def test_a_build_left_by_a_dead_worker_can_be_queued_again(scope: str) -> None:
    _waiting(scope)
    dead = _lapse(_claim())

    assert dal.request_rebuild(dead["id"])["status"] == "ingested"


def test_a_failed_ingest_has_nothing_to_rebuild(scope: str) -> None:
    failed = dal.fail_upload(_start(scope), error="embedding endpoint down")

    with pytest.raises(dal.NotBuildableError, match="upload it again"):
        dal.request_rebuild(failed["id"])

    assert dal.get_upload(failed["id"])["status"] == "failed"


def test_a_live_build_is_not_rebuilt(scope: str) -> None:
    _waiting(scope)
    building = _claim()

    with pytest.raises(dal.UploadConflictError):
        dal.request_rebuild(building["id"])


def test_a_waiting_upload_is_left_as_it_is(scope: str) -> None:
    upload = _ingested(scope)

    assert dal.request_rebuild(upload["id"]) == upload


def test_rebuilding_a_missing_upload_returns_none() -> None:
    assert dal.request_rebuild(str(uuid.uuid4())) is None


def test_uploads_are_listed_newest_first(scope: str) -> None:
    first = _start(scope, "c1")
    second = _start(scope, "c2")

    listed = [u["id"] for u in dal.list_uploads() if u["database_name"] == scope]

    assert listed == [second["id"], first["id"]]


def test_a_database_name_is_found_ignoring_case(scope: str) -> None:
    store().query_write(s.catalog_database.insert().values(name=f"{scope}_Sales"))

    assert dal.find_database_name(f"  {scope.upper()}_SALES ") == f"{scope}_Sales"
    assert dal.find_database_name(f"{scope}_missing") is None


def test_dropping_a_graph_leaves_other_transcripts_and_the_turns(scope: str) -> None:
    _start(scope, "c1")
    _add_turn(scope, "c1")
    _add_graph(scope, "c1")
    _add_graph(scope, "c2")
    _add_note(scope, "c1")
    _add_note(scope, "c2")

    assert dal.delete_conversation_graph(scope, "c1") == 2

    assert _count(s.conversation_node, scope, "c1") == 0
    assert _count(s.conversation_node, scope, "c2") == 2
    assert _edges(scope) == 1
    assert _count(s.conversation, scope, "c1") == 1
    assert _count(s.conversation_digest, scope, "c1") == 0
    assert _count(s.conversation_digest, scope, "c2") == 1


# -- notes --------------------------------------------------------------------


def _note(conversation_id: str, first: int = 0, level: int = 0) -> Any:
    from auto_ontology.conversations.semantic.digest import Digest

    return Digest(conversation_id, 0, first, first, None, "[0] new", level=level)


def test_writing_one_conversations_notes_leaves_the_others(scope: str) -> None:
    from auto_ontology.conversations.semantic import digest

    _start(scope, "c1")
    _add_note(scope, "c1")
    _add_note(scope, "c2")

    digest._store(_database_id(scope), scope, [_note("c1", 5), _note("c1", 9, 1)])

    assert _count(s.conversation_digest, scope, "c1") == 2
    assert _count(s.conversation_digest, scope, "c2") == 1


def test_levels_from_one_up_keep_the_notes_on_turns(scope: str) -> None:
    from auto_ontology.conversations.semantic import digest

    _start(scope, "c1")
    _add_note(scope, "c1")
    database_id = _database_id(scope)
    digest._store(database_id, scope, [_note("c1", 0, 1)], from_level=1)
    digest._store(database_id, scope, [], from_level=1, everything=True)

    assert _count(s.conversation_digest, scope, "c1") == 1


def test_a_full_rebuild_clears_conversations_it_has_no_notes_for(scope: str) -> None:
    from auto_ontology.conversations.semantic import digest

    _start(scope, "c1")
    _add_note(scope, "gone")

    digest._store(_database_id(scope), scope, [_note("c1")], everything=True)

    assert _count(s.conversation_digest, scope, "gone") == 0
    assert _count(s.conversation_digest, scope, "c1") == 1


def test_a_superseded_build_writes_no_notes(scope: str) -> None:
    from auto_ontology.conversations.semantic import digest

    _start(scope, "c1")
    _add_note(scope, "c1")

    wrote = digest._store(
        _database_id(scope), scope, [_note("c1", 5)], still_ours=lambda: False
    )

    assert wrote is False
    assert _count(s.conversation_digest, scope, "c1") == 1


def test_notes_are_not_written_to_a_database_renamed_meanwhile(scope: str) -> None:
    from auto_ontology.conversations.semantic import digest

    _start(scope, "c1")
    database_id = _database_id(scope)

    with pytest.raises(ValueError, match="renamed or replaced"):
        digest._store(database_id, f"{scope}_other", [_note("c1")])


# -- delete -------------------------------------------------------------------


def test_deleting_the_last_upload_removes_its_turns_graph_and_scope(
    scope: str,
) -> None:
    upload = _ingested(scope)
    _add_turn(scope, "c1")
    _add_graph(scope, "c1")

    deleted = _delete(upload["id"])

    assert deleted == dal.DeletedUpload(
        database_name=scope, conversation_id="c1", scope_removed=True
    )
    assert _database_id(scope) is None
    assert dal.get_upload(upload["id"]) is None


def test_a_scope_with_another_transcript_is_kept(scope: str) -> None:
    upload = _ingested(scope, "c1")
    _add_turn(scope, "c1")
    _add_graph(scope, "c1")
    _add_note(scope, "c1")
    _add_turn(scope, "c2")
    _add_note(scope, "c2")

    deleted = _delete(upload["id"])

    assert deleted is not None and not deleted.scope_removed
    assert _count(s.conversation, scope, "c1") == 0
    assert _count(s.conversation_node, scope, "c1") == 0
    assert _count(s.conversation_digest, scope, "c1") == 0
    assert _edges(scope) == 0
    assert _count(s.conversation, scope, "c2") == 1
    assert _count(s.conversation_digest, scope, "c2") == 1


def test_a_database_with_a_schema_is_kept(scope: str) -> None:
    upload = _ingested(scope)
    store().query_write(
        s.catalog_schema.insert().values(database_id=_database_id(scope), name="public")
    )

    assert not _delete(upload["id"]).scope_removed
    assert _database_id(scope) is not None


def test_a_database_with_a_stored_connection_is_kept(scope: str) -> None:
    upload = _ingested(scope)
    store().query_write(
        s.catalog_database.update()
        .where(s.catalog_database.c.name == scope)
        .values(connection={"type": "postgres"})
    )

    assert not _delete(upload["id"]).scope_removed
    assert _database_id(scope) is not None


def test_a_database_whose_connection_is_in_vault_is_kept(
    scope: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    upload = _ingested(scope)
    monkeypatch.setattr(dal, "has_secret", lambda name: name == scope)

    assert not _delete(upload["id"]).scope_removed
    assert _database_id(scope) is not None


def test_a_database_is_kept_when_vault_cannot_be_asked(
    scope: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    upload = _ingested(scope)

    def unreachable(_name: str) -> bool:
        raise ConnectionError("vault down")

    monkeypatch.setattr(dal, "has_secret", unreachable)

    assert not _delete(upload["id"]).scope_removed
    assert _database_id(scope) is not None


def test_a_database_in_a_zone_is_kept(scope: str) -> None:
    upload = _ingested(scope)
    zone_id = store().query_write(
        s.zone.insert().values(name=scope).returning(s.zone.c.id)
    )[0]["id"]
    store().query_write(
        s.zone_target.insert().values(zone_id=zone_id, database_id=_database_id(scope))
    )

    assert not _delete(upload["id"]).scope_removed
    assert _count(s.zone_target, scope) == 1


def test_a_database_a_slack_channel_is_filed_under_is_kept(scope: str) -> None:
    upload = _ingested(scope)
    connection = slack_dal.add_connection(
        name=scope,
        team_id=f"T-{scope}",
        team_name="",
        bot_user_id="",
        workspace_url="",
        created_by=None,
    )
    try:
        channel = slack_dal.add_channel(
            connection_id=connection["id"],
            channel_id="C1",
            channel_name="general",
            is_private=False,
            database_id=_database_id(scope),
            created_by="user-1",
        )
        assert not _delete(upload["id"]).scope_removed
        assert slack_dal.get_channel(channel["id"]) is not None
    finally:
        slack_dal.delete_connection(connection["id"])


def test_an_upload_still_ingesting_is_not_deleted(scope: str) -> None:
    upload = _start(scope)
    _add_turn(scope, "c1")

    with pytest.raises(dal.UploadConflictError) as caught:
        dal.hold_for_delete(upload["id"])

    assert caught.value.in_progress
    assert dal.get_upload(upload["id"]) == upload
    assert _count(s.conversation, scope, "c1") == 1


def test_deleting_a_missing_upload_returns_none() -> None:
    assert dal.hold_for_delete(str(uuid.uuid4())) is None


def test_a_database_with_a_curated_description_is_kept(scope: str) -> None:
    upload = _ingested(scope)
    store().query_write(
        s.catalog_database.update()
        .where(s.catalog_database.c.name == scope)
        .values(description="Sales conversations, curated")
    )

    assert not _delete(upload["id"]).scope_removed
    assert _database_id(scope) is not None


def test_a_transcript_being_deleted_cannot_be_replaced(scope: str) -> None:
    upload = _ingested(scope)
    held = dal.hold_for_delete(upload["id"])

    assert held["status"] == "deleting"
    with pytest.raises(dal.UploadConflictError) as caught:
        _started(scope, file_name="new.json", replace=True)
    assert caught.value.in_progress
    with pytest.raises(dal.UploadConflictError):
        dal.hold_for_delete(upload["id"])


def test_a_hold_taken_over_after_its_lease_deletes_nothing(scope: str) -> None:
    upload = _ingested(scope)
    _add_turn(scope, "c1")
    held = _backdate(
        dal.hold_for_delete(upload["id"]), dal.DELETE_LEASE + timedelta(minutes=1)
    )
    replacement = _started(scope, file_name="new.json", replace=True).upload

    assert dal.delete_upload(held) is None
    assert dal.get_upload(replacement["id"]) == replacement
    assert _count(s.conversation, scope, "c1") == 1


def test_a_replacement_waits_while_a_delete_clears_the_transcript(scope: str) -> None:
    """Even past its lease, the hold is not taken over while the vectors are
    being cleared: those would otherwise be the replacement's."""
    upload = _ingested(scope)
    held = _backdate(
        dal.hold_for_delete(upload["id"]), dal.DELETE_LEASE + timedelta(minutes=1)
    )

    with ThreadPoolExecutor(max_workers=1) as other:
        with dal.holding_delete(held) as still_held:
            assert still_held
            replacing = other.submit(
                _started, scope, file_name="new.json", replace=True
            )
            assert not wait([replacing], timeout=1).done
            assert dal.delete_upload(held) is not None
        assert replacing.result(timeout=10).upload["file_name"] == "new.json"


def test_a_request_meeting_a_long_delete_is_told_it_is_busy(
    scope: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not held for as long as the vectors take: a busy transcript is a 409."""
    monkeypatch.setattr(dal, "_LOCK_WAIT_MS", 200)
    upload = _ingested(scope)
    held = _backdate(
        dal.hold_for_delete(upload["id"]), dal.DELETE_LEASE + timedelta(minutes=1)
    )

    with ThreadPoolExecutor(max_workers=1) as other:
        with dal.holding_delete(held) as still_held:
            assert still_held
            replacing = other.submit(
                _started, scope, file_name="new.json", replace=True
            )
            with pytest.raises(dal.UploadConflictError) as caught:
                replacing.result(timeout=10)
            assert caught.value.in_progress
            deleting = other.submit(dal.hold_for_delete, upload["id"])
            with pytest.raises(dal.UploadConflictError) as caught:
                deleting.result(timeout=10)
            assert caught.value.in_progress
            assert caught.value.conversation_id == "c1"

    assert dal.get_upload(upload["id"])["uploaded_at"] == held["uploaded_at"]


def test_a_reserve_meeting_a_delete_not_yet_committed_is_told_it_is_busy(
    scope: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its inserts would wait on the rows being deleted, not only its lock."""
    monkeypatch.setattr(dal, "_LOCK_WAIT_MS", 200)
    upload = _ingested(scope)
    held = dal.hold_for_delete(upload["id"])

    with ThreadPoolExecutor(max_workers=1) as other:
        with dal.holding_delete(held) as still_held:
            assert still_held
            assert dal.delete_upload(held).scope_removed
            replacing = other.submit(
                _started, scope, file_name="new.json", replace=True
            )
            with pytest.raises(dal.UploadConflictError) as caught:
                replacing.result(timeout=10)
            assert caught.value.in_progress

    assert _database_id(scope) is None


def test_a_delete_whose_hold_was_taken_over_holds_nothing(scope: str) -> None:
    upload = _ingested(scope)
    held = _backdate(
        dal.hold_for_delete(upload["id"]), dal.DELETE_LEASE + timedelta(minutes=1)
    )
    replacement = _started(scope, file_name="new.json", replace=True).upload

    with dal.holding_delete(held) as still_held:
        assert not still_held
    assert dal.get_upload(replacement["id"]) == replacement


_READ = datetime(2026, 12, 1, 9, 30, tzinfo=timezone.utc)


@pytest.mark.parametrize(
    "version", [_READ, _READ + timedelta(seconds=1), None], ids=str
)
def test_a_copy_as_new_as_the_one_held_is_written(
    scope: str, version: datetime | None
) -> None:
    dal.finish_ingest(_start(scope, origin="app", source_version=_READ), turns=1)

    again = _started(scope, origin="app", replace=True, source_version=version)

    assert again.upload["source_version"] == version


def test_an_older_copy_than_the_one_held_is_refused(scope: str) -> None:
    """A pass that read the chat before the last one wrote it must not undo it."""
    held = dal.finish_ingest(_start(scope, origin="app", source_version=_READ), turns=1)

    with pytest.raises(dal.UploadConflictError) as caught:
        _started(
            scope,
            origin="app",
            replace=True,
            source_version=_READ - timedelta(seconds=1),
        )

    assert caught.value.superseded
    assert not caught.value.in_progress
    assert dal.get_upload(held["id"]) == held


def test_a_failed_delete_leaves_a_row_that_can_be_deleted_again(scope: str) -> None:
    upload = _ingested(scope)
    held = dal.hold_for_delete(upload["id"])

    failed = dal.fail_upload(held, error="pgvector down")

    assert (failed["status"], failed["error"]) == ("failed", "pgvector down")
    assert _delete(upload["id"]).scope_removed


def test_an_outcome_for_a_row_that_is_gone_is_not_recorded(scope: str) -> None:
    upload = _start(scope)
    store().query_write(
        s.catalog_database.delete().where(s.catalog_database.c.name == scope)
    )

    assert dal.finish_ingest(upload, turns=1) is None


def test_a_row_deleted_between_the_conflict_and_the_lock_is_reserved_again(
    scope: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ingested(scope)
    lock = dal._lock_upload
    calls: list[int] = []

    def vanished_once(database_id: str, conversation_id: str) -> dict[str, Any] | None:
        calls.append(1)
        return None if len(calls) == 1 else lock(database_id, conversation_id)

    monkeypatch.setattr(dal, "_lock_upload", vanished_once)

    started = _started(scope, file_name="new.json", replace=True)

    assert len(calls) == 2
    assert started.upload["file_name"] == "new.json"


def test_an_upload_records_where_it_came_from(scope: str) -> None:
    file = _start(scope, "c1")
    chat = dal.start_upload(
        database_name=scope,
        conversation_id="app:c2",
        file_name="Orders",
        size_bytes=10,
        uploaded_by=None,
        replace=False,
        origin="app",
    ).upload

    assert (file["origin"], chat["origin"]) == ("upload", "app")
    assert {
        row["origin"] for row in dal.list_uploads() if row["database_name"] == scope
    } == {
        "upload",
        "app",
    }


def _page(scope: str, **kw: Any) -> list[str]:
    """The file names a page of *scope*'s files reads, in order."""
    return [row["file_name"] for row in dal.page_uploads(search=scope, **kw)]


def test_the_page_filters_uploaded_files_by_type_and_state(scope: str) -> None:
    dal.finish_ingest(_start(scope, "a", file_name=f"{scope}_a.csv"), turns=1)
    _start(scope, "b", file_name=f"{scope}_b.CSV")
    _backdate(
        _start(scope, "c", file_name=f".{scope}"),
        dal.INGEST_LEASE + timedelta(minutes=1),
    )
    dal.fail_upload(_start(scope, "d", file_name=f"{scope}_d.json"), error="bad")
    _start(scope, "app:e", file_name=f"{scope} chat", origin="app")

    assert sorted(_page(scope)) == sorted(
        [f"{scope}_a.csv", f"{scope}_b.CSV", f".{scope}", f"{scope}_d.json"]
    )
    assert sorted(_page(scope, file_types=["CSV"])) == [
        f"{scope}_a.csv",
        f"{scope}_b.CSV",
    ]
    assert _page(scope, file_types=[dal.NO_FILE_TYPE]) == [f".{scope}"]
    assert _page(scope, states=["ingest_stalled"]) == [f".{scope}"]
    assert _page(scope, states=["ingest_failed"]) == [f"{scope}_d.json"]
    assert dal.count_uploads(search=scope, states=["ingesting", "ingested"]) == 2


def test_the_page_is_ordered_before_it_is_cut(scope: str) -> None:
    for conversation_id, name, size in (("x", "b.json", 30), ("y", "a.csv", 10)):
        _start(scope, conversation_id, file_name=f"{scope}_{name}", size_bytes=size)
    _start(scope, "z", file_name=f"{scope}_c.txt", size_bytes=20)

    assert _page(scope, sort_by="name", descending=False) == [
        f"{scope}_a.csv",
        f"{scope}_b.json",
        f"{scope}_c.txt",
    ]
    assert _page(scope, sort_by="size") == [
        f"{scope}_b.json",
        f"{scope}_c.txt",
        f"{scope}_a.csv",
    ]
    assert _page(scope, sort_by="size", skip=1, limit=1) == [f"{scope}_c.txt"]
    assert dal.count_uploads(search=scope) == 3


def test_the_summary_offers_what_the_files_have(scope: str) -> None:
    before = dal.upload_summary()["processing"]
    _start(scope, "a", file_name=f"{scope}.tsv")
    dal.fail_upload(_start(scope, "b", file_name=f".{scope}"), error="bad")

    summary = dal.upload_summary()

    assert {"TSV", dal.NO_FILE_TYPE} <= set(summary["file_types"])
    assert {"ingesting", "ingest_failed"} <= set(summary["states"])
    assert summary["states"] == [
        state for state in dal.UPLOAD_STATES if state in summary["states"]
    ]
    assert summary["processing"] == before + 1


def test_a_type_a_filter_could_not_carry_is_no_type(scope: str) -> None:
    _start(scope, "a", file_name=f"{scope}.data,old")
    _start(scope, "b", file_name=f"{scope}. txt")

    assert sorted(_page(scope, file_types=[dal.NO_FILE_TYPE])) == [
        f"{scope}. txt",
        f"{scope}.data,old",
    ]
