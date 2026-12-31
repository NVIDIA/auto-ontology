# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Uploaded documents on Postgres: the queue, the versions and the delete.

Mostly about who may write to a row. An attempt that lost it -- its heartbeat
lapsed, or the document was deleted under it -- must change nothing, and an
update must leave the version it replaces alone until the moment it is ready.

Needs a migrated database and skips without one.
"""

from __future__ import annotations

import logging
import os
import threading
import uuid
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor, wait
from datetime import timedelta
from typing import Any

import pytest

pytest.importorskip("sqlalchemy")

from sqlalchemy import select  # noqa: E402
from sqlalchemy.exc import IntegrityError  # noqa: E402

from auto_ontology.dal import conversation_uploads as uploads  # noqa: E402
from auto_ontology.dal import documents as dal  # noqa: E402
from auto_ontology.dal import schema as s  # noqa: E402
from auto_ontology.dal.scope_lock import hold_scope  # noqa: E402
from auto_ontology.dal.session import store, write_transaction  # noqa: E402
from auto_ontology.documents.model import Chunk, ChunkKind, Locator  # noqa: E402

logger = logging.getLogger(__name__)

STALE = 60


@pytest.fixture(scope="module", autouse=True)
def require_schema() -> None:
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set")
    try:
        store().query_read("SELECT 1 FROM document LIMIT 1")
    except Exception as exc:  # noqa: BLE001
        logger.exception("The document schema probe failed")
        pytest.skip(f"auto_ontology schema unavailable (alembic upgrade head): {exc}")


@pytest.fixture(autouse=True)
def no_vault(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(uploads, "has_secret", lambda _name: False)


@pytest.fixture
def scope() -> Iterator[str]:
    """A scope name unique to this test; the database it names is removed after."""
    value = f"doc_{uuid.uuid4().hex[:8]}"
    yield value
    store().query_write(
        s.catalog_database.delete().where(s.catalog_database.c.name == value)
    )


def _create(
    scope: str,
    name: str = "report",
    *,
    sha256: str = "a",
    replace: bool = False,
    file_type: str = "pdf",
) -> dict[str, Any]:
    return dal.create_document(
        document_id=str(uuid.uuid4()),
        database_name=scope,
        name=name,
        file_name=f"{name}.{file_type}",
        file_type=file_type,
        size_bytes=10,
        sha256=sha256,
        uploaded_by="user-1",
        replace=replace,
    )


def _claim(document: dict[str, Any]) -> dict[str, Any]:
    claimed = dal.claim_next_document(stale_after_seconds=STALE)
    assert claimed is not None and claimed["id"] == document["id"]
    return claimed


def _chunks(*texts: str) -> list[tuple[str, Chunk]]:
    return [
        (
            str(uuid.uuid4()),
            Chunk(
                ordinal=ordinal,
                kind=ChunkKind.TEXT,
                content=text,
                locator=Locator(page=ordinal + 1, section_path=("Intro",)),
                content_hash=f"hash of {text}",
            ),
        )
        for ordinal, text in enumerate(texts)
    ]


def _finish(attempt: dict[str, Any]) -> dal.FinishedDocument | None:
    return dal.finish_document(
        attempt, embedding_model="embedder", chunk_count=1, chunks_reused=0
    )


def _embedding(attempt: dict[str, Any]) -> dict[str, Any] | None:
    return dal.set_embedding(
        attempt,
        parser="docling",
        parser_version="2",
        page_count=3,
        picture_count=2,
        pictures_read=1,
        pictures_skipped=1,
    )


def _ready(
    scope: str, name: str = "report", *, sha256: str = "a", replace: bool = False
) -> tuple[dict[str, Any], list[str]]:
    """A document processed to the end, and its chunk ids."""
    attempt = _claim(_create(scope, name, sha256=sha256, replace=replace))
    chunks = _chunks(f"{name} {sha256}")
    assert dal.store_chunks(attempt, chunks)
    finished = _finish(attempt)
    assert finished is not None
    return finished.document, [chunk_id for chunk_id, _ in chunks]


def _failed(document: dict[str, Any]) -> dict[str, Any]:
    failed = dal.fail_document(_claim(document), error="broken file")
    assert failed is not None
    return failed.document


def _set(document: dict[str, Any], **values: Any) -> None:
    store().query_write(
        s.document.update().where(s.document.c.id == document["id"]).values(**values)
    )


def _lapse(attempt: dict[str, Any]) -> None:
    _set(attempt, heartbeat_at=attempt["heartbeat_at"] - timedelta(seconds=STALE + 1))


def _versions(scope: str) -> list[dict[str, Any]]:
    return [row for row in dal.list_documents() if row["database_name"] == scope]


def _database_exists(name: str) -> bool:
    return bool(
        store().query_read(
            select(s.catalog_database.c.id).where(s.catalog_database.c.name == name)
        )
    )


def _at_once(count: int, call: Callable[[], Any]) -> list[Any]:
    """*call* run by *count* threads together; each result, or what it raised."""
    start = threading.Barrier(count)

    def run() -> Any:
        start.wait(timeout=10)
        try:
            return call()
        except Exception as exc:  # noqa: BLE001 -- the outcome under test
            return exc

    with ThreadPoolExecutor(max_workers=count) as pool:
        futures = [pool.submit(run) for _ in range(count)]
        return [future.result(timeout=30) for future in futures]


# -- upload -------------------------------------------------------------------


def test_an_upload_creates_its_scope_and_waits(scope: str) -> None:
    document = _create(scope)

    assert document["database_name"] == scope
    assert document["status"] == "queued"
    assert document["replaces_id"] is None
    assert document["document_key"] not in (None, document["id"])
    assert document["id"] in dal.processing_document_ids()


def test_a_name_already_there_is_refused_unasked(scope: str) -> None:
    current, _ = _ready(scope)

    with pytest.raises(dal.DocumentExistsError):
        _create(scope, sha256="b")

    assert _versions(scope) == [current]


def test_the_same_file_again_is_the_document_already_there(scope: str) -> None:
    current, _ = _ready(scope)

    assert _create(scope) == current
    assert _versions(scope) == [current]


def test_the_same_file_is_read_again_when_asked_to_replace(scope: str) -> None:
    current, _ = _ready(scope)

    again = _create(scope, replace=True)

    assert (again["status"], again["replaces_id"]) == ("queued", current["id"])
    assert again["document_key"] == current["document_key"]


@pytest.mark.parametrize("replace", [False, True])
def test_a_document_being_processed_is_not_uploaded_over(
    scope: str, replace: bool
) -> None:
    waiting = _create(scope)
    with pytest.raises(dal.DocumentInProgressError):
        _create(scope, sha256="b", replace=replace)

    _claim(waiting)
    with pytest.raises(dal.DocumentInProgressError):
        _create(scope, sha256="b", replace=replace)


def test_one_update_at_a_time_and_one_current_version_per_name(scope: str) -> None:
    current, _ = _ready(scope)
    pending = _create(scope, sha256="b", replace=True)

    assert pending["replaces_id"] == current["id"]
    assert pending["document_key"] == current["document_key"]
    with pytest.raises(dal.DocumentInProgressError):
        _create(scope, sha256="c", replace=True)
    # Not "nothing to do": the pending update would then take over from it.
    with pytest.raises(dal.DocumentInProgressError):
        _create(scope, sha256="a", replace=True)
    assert {row["id"] for row in _versions(scope)} == {current["id"], pending["id"]}

    with pytest.raises(IntegrityError):
        store().query_write(
            s.document.insert().values(
                database_id=current["database_id"],
                name=current["name"],
                file_name="x.pdf",
                file_type="pdf",
                size_bytes=1,
                sha256="x",
                status="queued",
            )
        )


def test_the_same_name_in_two_scopes_is_two_documents(scope: str) -> None:
    other = f"{scope}_b"
    try:
        assert _create(scope)["document_key"] != _create(other)["document_key"]
    finally:
        store().query_write(
            s.catalog_database.delete().where(s.catalog_database.c.name == other)
        )


def test_a_refused_upload_leaves_no_scope(
    scope: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(dal, "_create", lambda *_args, **_kw: None)
    with pytest.raises(RuntimeError):
        _create(scope)
    assert not _database_exists(scope)


def test_of_uploads_at_once_exactly_one_is_queued(scope: str) -> None:
    results = _at_once(4, lambda: _create(scope))

    assert sum(isinstance(result, dict) for result in results) == 1
    assert sum(isinstance(r, dal.DocumentInProgressError) for r in results) == 3
    assert len(_versions(scope)) == 1


def test_of_updates_at_once_exactly_one_is_queued(scope: str) -> None:
    _ready(scope)

    results = _at_once(4, lambda: _create(scope, sha256="b", replace=True))

    assert sum(isinstance(result, dict) for result in results) == 1
    assert sum(isinstance(r, dal.DocumentInProgressError) for r in results) == 3
    assert len(_versions(scope)) == 2


# -- processing ---------------------------------------------------------------


def test_the_oldest_document_is_claimed_first(scope: str) -> None:
    first, second = _create(scope, "one"), _create(scope, "two")

    claimed = _claim(first)

    assert claimed["status"] == "parsing"
    assert claimed["stale_chunk_ids"] == []
    _claim(second)
    assert dal.claim_next_document(stale_after_seconds=STALE) is None


def test_a_worker_takes_only_its_file_types(scope: str) -> None:
    pdf = _create(scope, "one")
    text = _create(scope, "two", file_type="txt")

    def claim(*file_types: str) -> str | None:
        claimed = dal.claim_next_document(
            stale_after_seconds=STALE, file_types=file_types
        )
        return claimed and claimed["id"]

    assert claim("txt", "md") == text["id"]
    assert claim("txt", "md") is None
    assert claim("pdf") == pdf["id"]


def test_workers_claiming_at_once_take_different_documents(scope: str) -> None:
    ids = {_create(scope, name)["id"] for name in ("one", "two", "three")}

    claimed = _at_once(4, lambda: dal.claim_next_document(stale_after_seconds=STALE))

    taken = [document["id"] for document in claimed if document is not None]
    assert sorted(taken) == sorted(ids)


def test_a_document_another_worker_is_claiming_is_passed_over(scope: str) -> None:
    """Not waited for: one slow claim would hold up every worker."""
    first, second = _create(scope, "one"), _create(scope, "two")

    with ThreadPoolExecutor(max_workers=1) as other:
        with write_transaction():
            _claim(first)
            claiming = other.submit(dal.claim_next_document, stale_after_seconds=STALE)
            assert wait([claiming], timeout=5).done, "the claim waited for the row"
        claimed = claiming.result()

    assert claimed is not None and claimed["id"] == second["id"]


def test_a_document_goes_from_queued_to_ready(scope: str) -> None:
    attempt = _claim(_create(scope))
    embedding = _embedding(attempt)
    assert embedding is not None
    assert (embedding["status"], embedding["parser"]) == ("embedding", "docling")
    assert (embedding["page_count"], embedding["pictures_read"]) == (3, 1)

    chunks = _chunks("alpha", "beta", "alpha")
    assert dal.store_chunks(embedding, chunks)
    finished = dal.finish_document(
        embedding, embedding_model="embedder", chunk_count=3, chunks_reused=1
    )

    assert finished is not None and finished.replaced_chunk_ids == []
    document = finished.document
    assert (document["status"], document["chunk_count"]) == ("ready", 3)
    assert (document["embedding_model"], document["chunks_reused"]) == ("embedder", 1)
    assert document["id"] not in dal.processing_document_ids()
    assert dal.get_current_by_key(document["document_key"]) == document

    ids = [chunk_id for chunk_id, _ in chunks]
    stored = dal.get_chunks(document["id"])
    assert [row["id"] for row in stored] == ids
    assert Locator.from_json(stored[1]["locator"]) == chunks[1][1].locator
    assert dal.find_chunk(document["id"], "hash of alpha")["ordinal"] == 0
    assert dal.find_chunk(document["id"], "hash of gamma") is None
    assert dal.get_chunk_at(document["id"], 1)["content"] == "beta"
    assert dal.get_chunk_at(document["id"], 9) is None
    asked = [ids[2], "missing", ids[0]]
    assert [row["id"] for row in dal.get_chunks_by_ids(asked)] == [ids[2], ids[0]]
    assert dal.get_chunks_by_ids([]) == []


def test_a_document_is_claimed_again_only_once_its_heartbeat_lapses(
    scope: str,
) -> None:
    attempt = _claim(_create(scope))
    assert dal.claim_next_document(stale_after_seconds=STALE) is None

    _lapse(attempt)
    assert dal.heartbeat_document(attempt)
    assert dal.claim_next_document(stale_after_seconds=STALE) is None

    embedding = _embedding(attempt)
    _lapse(embedding)
    assert _claim(attempt)["claimed_at"] > attempt["claimed_at"]


def test_every_start_is_counted_and_an_update_starts_from_none(scope: str) -> None:
    first = _claim(_create(scope))
    _lapse(first)
    second = _claim(first)
    assert (first["attempts"], second["attempts"]) == (1, 2)
    assert _finish(second)

    assert _create(scope, sha256="b", replace=True)["attempts"] == 0


@pytest.mark.parametrize(
    "write",
    [
        dal.heartbeat_document,
        lambda attempt: _embedding(attempt),
        lambda attempt: dal.store_chunks(attempt, []),
    ],
    ids=["heartbeat", "set_embedding", "store_chunks"],
)
def test_a_heartbeat_that_waited_is_stored_with_the_time_it_was_written(
    scope: str, write: Callable[[dict[str, Any]], Any]
) -> None:
    """Else one that waited longer than the limit would be stale on arrival."""
    attempt = _claim(_create(scope))

    with ThreadPoolExecutor(max_workers=1) as other:
        with write_transaction():
            assert dal.holds_document(attempt)
            writing = other.submit(write, attempt)
            _assert_waiting(writing)
            [released] = store().query_read("SELECT clock_timestamp() AS at")
        assert writing.result(timeout=10)

    row = dal.get_document(attempt["id"])
    assert row is not None and row["heartbeat_at"] >= released["at"]


def test_a_second_attempt_is_told_of_the_firsts_chunks(scope: str) -> None:
    """Until it stores its own, so that dying before that loses track of none."""
    first = _claim(_create(scope))
    old = _chunks("alpha")
    assert dal.store_chunks(first, old)
    _lapse(first)
    second = _claim(first)
    assert second["stale_chunk_ids"] == [old[0][0]]
    _lapse(second)
    third = _claim(first)
    assert third["stale_chunk_ids"] == [old[0][0]]

    new = _chunks("alpha", "beta")
    assert dal.store_chunks(third, new)

    assert [row["id"] for row in dal.get_chunks(first["id"])] == [i for i, _ in new]


def _assert_waiting(call: Future[Any]) -> None:
    assert not wait([call], timeout=1).done, "it did not wait for the lock"


def _holds(attempt: dict[str, Any]) -> bool:
    with write_transaction():
        return dal.holds_document(attempt)


def _assert_lost(attempt: dict[str, Any]) -> None:
    """Every write *attempt* could still make is refused and changes nothing."""
    before = dal.get_document(attempt["id"]), dal.get_chunks(attempt["id"])

    assert not dal.heartbeat_document(attempt)
    assert not _holds(attempt)
    assert _embedding(attempt) is None
    assert not dal.store_chunks(attempt, _chunks("late"))
    assert dal.fail_document(attempt, error="late") is None
    assert _finish(attempt) is None

    assert before == (dal.get_document(attempt["id"]), dal.get_chunks(attempt["id"]))


def test_an_attempt_taken_over_writes_nothing_more(scope: str) -> None:
    current, _ = _ready(scope)
    first = _claim(_create(scope, sha256="b", replace=True))
    _lapse(first)
    second = _claim(first)
    assert dal.store_chunks(second, _chunks("kept"))

    _assert_lost(first)

    assert dal.get_document(current["id"]) == {**current, "has_update": True}
    assert _holds(second)
    assert _finish(second) is not None
    _assert_lost(first)
    _assert_lost(second)


def test_an_attempt_whose_scope_was_reset_writes_nothing(scope: str) -> None:
    attempt = _claim(_create(scope))
    store().query_write(
        s.catalog_database.delete().where(s.catalog_database.c.name == scope)
    )

    _assert_lost(attempt)


def test_whether_an_attempt_holds_the_row_is_answered_after_a_reset(
    scope: str,
) -> None:
    """A yes during one would let vectors in that the reset does not see."""
    attempt = _claim(_create(scope))

    with ThreadPoolExecutor(max_workers=1) as other:
        with hold_scope(scope):
            asking = other.submit(_holds, attempt)
            _assert_waiting(asking)
            store().query_write(
                s.catalog_database.delete().where(s.catalog_database.c.name == scope)
            )
        assert asking.result(timeout=10) is False


def test_whether_an_attempt_holds_the_row_is_asked_inside_a_transaction(
    scope: str,
) -> None:
    attempt = _claim(_create(scope))
    with pytest.raises(RuntimeError, match="write_transaction"):
        dal.holds_document(attempt)


def test_a_failed_document_drops_its_chunks_and_says_why(scope: str) -> None:
    attempt = _claim(_create(scope))
    chunks = _chunks("alpha", "beta")
    assert dal.store_chunks(attempt, chunks)

    failed = dal.fail_document(attempt, error="page 2 is broken")

    assert failed is not None
    assert failed.chunk_ids == [chunk_id for chunk_id, _ in chunks]
    assert (failed.document["status"], failed.document["error"]) == (
        "failed",
        "page 2 is broken",
    )
    assert dal.get_chunks(attempt["id"]) == []


# -- replace ------------------------------------------------------------------


def test_an_update_takes_over_only_when_it_is_ready(scope: str) -> None:
    current, old_chunks = _ready(scope)
    attempt = _claim(_create(scope, sha256="b", replace=True))
    new = _chunks("new")
    assert dal.store_chunks(attempt, new)
    assert dal.get_current_by_key(current["document_key"]) == {
        **current,
        "has_update": True,
    }
    assert [row["id"] for row in dal.get_chunks(current["id"])] == old_chunks

    finished = _finish(attempt)

    assert finished is not None
    assert finished.replaced_chunk_ids == old_chunks
    assert finished.document["replaces_id"] is None
    assert finished.document["document_key"] == current["document_key"]
    assert _versions(scope) == [finished.document]
    assert dal.get_chunks_by_ids(old_chunks) == []
    assert [row["id"] for row in dal.get_chunks(attempt["id"])] == [new[0][0]]


def test_a_failed_update_leaves_the_current_version_and_can_be_tried_again(
    scope: str,
) -> None:
    current, old_chunks = _ready(scope)
    failed = _failed(_create(scope, sha256="b", replace=True))

    assert dal.get_current_by_key(current["document_key"]) == {
        **current,
        "has_update": True,
    }
    assert [row["id"] for row in dal.get_chunks(current["id"])] == old_chunks
    assert failed["replaces_id"] == current["id"]
    assert failed["error"] == "broken file"

    again = _create(scope, sha256="b", replace=True)

    assert {row["id"] for row in _versions(scope)} == {current["id"], again["id"]}


def test_a_document_that_failed_is_replaced_by_the_same_file(scope: str) -> None:
    failed = _failed(_create(scope))
    with pytest.raises(dal.DocumentExistsError):
        _create(scope)

    finished = _finish(_claim(_create(scope, replace=True)))

    assert finished is not None
    assert finished.document["document_key"] == failed["document_key"]
    assert _versions(scope) == [finished.document]


# -- delete -------------------------------------------------------------------


def _delete(document: dict[str, Any]) -> dal.DeletedDocument | None:
    held = dal.hold_for_delete(document["id"])
    assert held is not None
    return dal.delete_document(held)


def test_deleting_the_last_document_removes_the_scope_made_for_it(scope: str) -> None:
    document, chunks = _ready(scope)

    held = dal.hold_for_delete(document["id"])
    assert held is not None
    assert (held["status"], held["chunk_ids"]) == ("deleting", chunks)

    assert dal.delete_document(held) == dal.DeletedDocument(
        database_name=scope,
        document_ids=[document["id"]],
        chunk_ids=chunks,
        scope_removed=True,
    )
    assert not _database_exists(scope)
    assert dal.get_chunks_by_ids(chunks) == []
    assert dal.hold_for_delete(document["id"]) is None


def test_a_scope_with_another_document_is_kept(scope: str) -> None:
    document, _ = _ready(scope)
    other, _ = _ready(scope, "other")

    assert not _delete(document).scope_removed
    assert _versions(scope) == [other]


def test_a_scope_with_a_transcript_is_kept(scope: str) -> None:
    document, _ = _ready(scope)
    uploads.start_upload(
        database_name=scope,
        conversation_id="c1",
        file_name="c1.json",
        size_bytes=1,
        uploaded_by=None,
        replace=False,
    )

    assert not _delete(document).scope_removed
    assert _database_exists(scope)


def test_a_scope_whose_connection_is_in_vault_is_kept(
    scope: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    document, _ = _ready(scope)
    monkeypatch.setattr(uploads, "has_secret", lambda name: name == scope)

    assert not _delete(document).scope_removed
    assert _database_exists(scope)


def test_deleting_a_document_stops_its_processing(scope: str) -> None:
    attempt = _claim(_create(scope))
    chunks = _chunks("alpha")
    assert dal.store_chunks(attempt, chunks)

    held = dal.hold_for_delete(attempt["id"])

    assert held is not None and held["chunk_ids"] == [chunks[0][0]]
    _assert_lost(attempt)
    assert dal.claim_next_document(stale_after_seconds=-STALE) is None
    assert dal.delete_document(held) is not None
    assert _finish(attempt) is None


def test_a_delete_waits_for_vectors_being_written(scope: str) -> None:
    """Else they would land after the delete cleared the document's vectors."""
    attempt = _claim(_create(scope))

    with ThreadPoolExecutor(max_workers=1) as other:
        with write_transaction():
            assert dal.holds_document(attempt)
            holding = other.submit(dal.hold_for_delete, attempt["id"])
            assert not wait([holding], timeout=1).done
        assert holding.result(timeout=10)["status"] == "deleting"


def test_a_delete_meeting_a_long_write_is_told_it_is_busy(
    scope: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(uploads, "_LOCK_WAIT_MS", 200)
    attempt = _claim(_create(scope))

    with ThreadPoolExecutor(max_workers=1) as other:
        with write_transaction():
            assert dal.holds_document(attempt)
            holding = other.submit(dal.hold_for_delete, attempt["id"])
            with pytest.raises(dal.DocumentInProgressError):
                holding.result(timeout=10)
            uploading = other.submit(_create, scope, sha256="b", replace=True)
            with pytest.raises(dal.DocumentInProgressError):
                uploading.result(timeout=10)

    assert _holds(attempt)


def test_deleting_a_document_takes_its_pending_update(scope: str) -> None:
    current, old = _ready(scope)
    attempt = _claim(_create(scope, sha256="b", replace=True))
    new = _chunks("new")
    assert dal.store_chunks(attempt, new)

    deleted = _delete(current)

    assert deleted is not None
    assert set(deleted.document_ids) == {current["id"], attempt["id"]}
    assert set(deleted.chunk_ids) == {*old, new[0][0]}
    assert deleted.scope_removed
    _assert_lost(attempt)


def test_deleting_an_update_leaves_the_current_version(scope: str) -> None:
    current, _ = _ready(scope)
    attempt = _claim(_create(scope, sha256="b", replace=True))

    deleted = _delete(attempt)

    assert deleted is not None and deleted.document_ids == [attempt["id"]]
    assert not deleted.scope_removed
    assert _versions(scope) == [current]


def test_a_document_being_deleted_is_left_to_that_delete(scope: str) -> None:
    document, _ = _ready(scope)
    dal.hold_for_delete(document["id"])

    with pytest.raises(dal.DocumentInProgressError):
        dal.hold_for_delete(document["id"])
    with pytest.raises(dal.DocumentInProgressError):
        _create(scope, sha256="b", replace=True)


def test_a_delete_that_failed_can_be_run_again_at_once(scope: str) -> None:
    document, _ = _ready(scope)
    held = dal.hold_for_delete(document["id"])

    failed = dal.fail_delete(held, error="vector store down")

    assert (failed["status"], failed["error"]) == ("deleting", "vector store down")
    again = dal.hold_for_delete(document["id"])
    assert again["error"] is None
    assert dal.fail_delete(held, error="late") is None
    assert dal.delete_document(held) is None
    assert dal.delete_document(again) is not None


def test_an_upload_after_a_dead_delete_outlives_it(scope: str) -> None:
    """The hold ran out and a new file came; the old delete may still finish."""
    document, _ = _ready(scope)
    held = dal.hold_for_delete(document["id"])
    lapsed = held["claimed_at"] - dal.DELETE_LEASE - timedelta(minutes=1)
    _set(document, claimed_at=lapsed)
    held = {**held, "claimed_at": lapsed}
    update = _create(scope, sha256="b", replace=True)

    deleted = dal.delete_document(held)

    assert deleted is not None and deleted.document_ids == [document["id"]]
    assert not deleted.scope_removed
    [left] = _versions(scope)
    assert (left["id"], left["replaces_id"]) == (update["id"], None)
    finished = _finish(_claim(update))
    assert finished is not None and finished.replaced_chunk_ids == []


def test_an_update_whose_delete_stopped_is_not_dropped_with_its_vectors(
    scope: str,
) -> None:
    current, _ = _ready(scope)
    update = _create(scope, sha256="b", replace=True)
    dal.fail_delete(dal.hold_for_delete(update["id"]), error="vector store down")

    with pytest.raises(dal.DocumentInProgressError):
        _create(scope, sha256="c", replace=True)

    assert _delete(update) is not None
    assert _create(scope, sha256="c", replace=True)["replaces_id"] == current["id"]


def test_finishing_deleting_and_uploading_at_once_never_deadlock(scope: str) -> None:
    """Whichever comes first, one of the three outcomes stands and is whole."""
    for round_ in range(8):
        name = f"r{round_}"
        current, _ = _ready(scope, name)
        attempt = _claim(_create(scope, name, sha256="b", replace=True))
        calls = iter(
            [
                lambda: _finish(attempt),
                lambda: _delete(current),
                lambda: _create(scope, name, sha256="c", replace=True),
            ]
        )
        lock = threading.Lock()

        def call() -> Any:
            with lock:
                chosen = next(calls)
            return chosen()

        for result in _at_once(3, call):
            assert not isinstance(result, Exception) or isinstance(
                result, (dal.DocumentInProgressError, AssertionError)
            ), repr(result)
        versions = [row for row in _versions(scope) if row["name"] == name]
        assert sum(row["replaces_id"] is None for row in versions) == bool(versions)
        for row in versions:
            _delete(row) if dal.get_document(row["id"]) else None
