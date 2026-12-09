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
import uuid
from collections.abc import Iterator
from datetime import timedelta
from typing import Any

import pytest

pytest.importorskip("sqlalchemy")

from sqlalchemy import Table, func, null, select  # noqa: E402

from auto_ontology.dal import conversation_uploads as dal  # noqa: E402
from auto_ontology.dal import schema as s  # noqa: E402
from auto_ontology.dal.session import store  # noqa: E402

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

    started = _started(
        scope, file_name="new.json", size_bytes=99, uploaded_by="admin-2", replace=True
    )
    second = started.upload

    assert started.replacing
    assert second["id"] == first["id"]
    assert second["file_name"] == "new.json"
    assert second["size_bytes"] == 99
    assert second["uploaded_by"] == "admin-2"
    assert second["status"] == "ingesting"
    assert second["error"] is None
    assert second["uploaded_at"] > first["uploaded_at"]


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

    assert dal.delete_conversation_graph(scope, "c1") == 2

    assert _count(s.conversation_node, scope, "c1") == 0
    assert _count(s.conversation_node, scope, "c2") == 2
    assert _edges(scope) == 1
    assert _count(s.conversation, scope, "c1") == 1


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
    _add_turn(scope, "c2")

    deleted = _delete(upload["id"])

    assert deleted is not None and not deleted.scope_removed
    assert _count(s.conversation, scope, "c1") == 0
    assert _count(s.conversation_node, scope, "c1") == 0
    assert _edges(scope) == 0
    assert _count(s.conversation, scope, "c2") == 1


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


@pytest.mark.parametrize("replace", [False, True])
def test_pending_removal_refuses_new_reservations_and_keeps_its_scope(
    scope: str,
    replace: bool,
) -> None:
    from auto_ontology.dal import connections
    from auto_ontology.infra.connection_work import ConnectionWorkBusy

    original = _start(scope)
    connections.clear_connection(database_name=scope)
    with pytest.raises(ConnectionWorkBusy, match="Retry the upload after cleanup"):
        _started(scope, "different" if not replace else "c1", replace=replace)
    assert dal.finish_ingest(original, turns=1) is not None
    assert not _delete(original["id"]).scope_removed
    assert connections.connection_removal_state(scope) == "detached"
    assert not any(upload["database_name"] == scope for upload in dal.list_uploads())


def test_vault_save_during_last_transcript_deletion_preserves_its_connection(
    scope: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology.dal import connections

    upload = _ingested(scope)
    changed = []

    def stale_lookup(name: str) -> bool:
        # A Vault-only writer can update the row while leaving its settings
        # SQL NULL. Only the changed row version distinguishes the new owner.
        changed.extend(
            store().query_write(
                s.catalog_database.update()
                .where(s.catalog_database.c.name == name)
                .values(connection=null())
                .returning(s.catalog_database.c.connection.is_(None).label("sql_null"))
            )
        )
        return False

    monkeypatch.setattr(dal, "has_secret", stale_lookup)
    assert not _delete(upload["id"]).scope_removed
    assert changed == [{"sql_null": True}]
    assert connections.connection_removal_state(scope) == "present"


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
