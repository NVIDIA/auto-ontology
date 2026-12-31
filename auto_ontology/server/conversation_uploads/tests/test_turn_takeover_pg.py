# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A lost completion must not hide an already-committed stale turn write (#1083)."""

import os
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from typing import Any
from unittest.mock import Mock
from uuid import uuid4

import pandas as pd
import psycopg
import pytest

from auto_ontology.conversations import ingest
from auto_ontology.conversations.model import Conversation, Turn
from auto_ontology.dal import conversation_uploads as dal
from auto_ontology.dal.session import in_write_transaction
from auto_ontology.infra.postgres import get_postgres_connection_string
from auto_ontology.server.conversation_uploads import service


@pytest.fixture
def observer() -> Iterator[tuple[psycopg.Connection[Any], str]]:
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set")
    scope = f"room_ledger_{uuid4().hex}"
    with psycopg.connect(get_postgres_connection_string(), autocommit=True) as db:
        try:
            yield db, scope
        finally:
            db.execute("DELETE FROM catalog_database WHERE name=%s", (scope,))


def test_row_stays_locked_during_turn_mutation(
    observer: tuple[psycopg.Connection[Any], str], monkeypatch: pytest.MonkeyPatch
) -> None:
    db, scope = observer
    attempt = dal.start_upload(
        database_name=scope,
        conversation_id="booking",
        file_name="booking.json",
        size_bytes=64,
        uploaded_by="fixture-editor",
        replace=False,
    ).upload
    probe = "SELECT 1 FROM conversation_upload WHERE id=%s FOR UPDATE NOWAIT"
    prune = ingest._delete_turns_not_in

    def prune_while_locked(**kwargs: Any) -> list[str]:
        with pytest.raises(psycopg.errors.LockNotAvailable):
            db.execute(probe, (attempt["id"],))
        return prune(**kwargs)

    monkeypatch.setattr(ingest, "_delete_turns_not_in", prune_while_locked)
    ingest.ingest_conversation(
        Conversation("booking", (Turn("Room?", "Oak", 1),), source="chat"),
        database_name=scope,
        lock_attempt=lambda: dal.lock_ingest_attempt(attempt),
    )
    assert db.execute(probe, (attempt["id"],)).fetchone() == (1,)


@pytest.mark.parametrize("takeover", ["replace", "resume-after-B", "before-cleanup"])
def test_committed_correction(
    observer: tuple[psycopg.Connection[Any], str],
    monkeypatch: pytest.MonkeyPatch,
    takeover: str,
) -> None:
    db, scope = observer
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    later = start + timedelta(days=1)

    def write(key: str, labels: list[str], when: datetime) -> dict[str, Any]:
        return service._ingest(
            [Turn("Room?", label, index) for index, label in enumerate(labels, 1)],
            scope=scope,
            transcript=key,
            file_name=f"{key}.json",
            size_bytes=64,
            uploaded_by="fixture-editor",
            replace=True,
            source_version=None if takeover == "before-cleanup" else when,
        )

    def facts() -> list[tuple[Any, ...]]:
        return db.execute(
            "SELECT c.conversation_id, c.turn_index, c.answer FROM conversation c "
            "JOIN catalog_database d ON c.database_id=d.id WHERE d.name=%s "
            "ORDER BY c.conversation_id, c.turn_index",
            (scope,),
        ).fetchall()

    def embed(frame: pd.DataFrame, *_: Any, **__: Any) -> Iterator[pd.DataFrame]:
        assert not in_write_transaction()
        for metadata in frame.metadata:
            metadata["embedding"] = [1.0]
        yield frame

    # Only the derived indexes are stand-ins. Reservations, service outcomes,
    # turn persistence and all observed values come from the real DB.
    monkeypatch.setattr(service, "_forget_vectors", Mock())
    monkeypatch.setattr(ingest, "batch_embed_chunks", embed)
    monkeypatch.setattr(ingest, "get_embed_params", object)
    vdb = Mock()
    vdb.run.side_effect = lambda batches, **_: sum(map(len, batches))
    monkeypatch.setattr(ingest, "get_conversation_vdb", lambda: vdb)

    direct = Conversation("direct", (Turn("Room?", "Birch", 1),), source="chat")
    assert ingest.run_conversation_ingest(direct, database_name=scope) == 1
    write("studio", ["Ash"], start)
    expected = [
        ("booking", 1, "Oak"),
        ("booking", 2, "Pine"),
        ("direct", 1, "Birch"),
        ("studio", 1, "Ash"),
    ]

    def correct() -> None:
        changed = db.execute(
            "UPDATE conversation_upload SET uploaded_at=now()-interval '1 year' "
            "WHERE database_id=(SELECT id FROM catalog_database WHERE name=%s) "
            "AND conversation_id='booking' AND status='ingesting'",
            (scope,),
        )
        assert changed.rowcount == 1
        write("booking", ["Oak", "Pine"], later)
        assert facts() == expected  # B is visible before A resumes.

    def resume_after_correction(conv: Conversation, **kwargs: Any) -> int:
        if conv.turns[0].answer == "Elm":
            correct()
        return ingest.run_conversation_ingest(conv, **kwargs)

    if takeover == "before-cleanup":
        write("booking", ["Cedar"], start)
        start_upload = dal.start_upload

        def pause_after_reservation(**kwargs: Any) -> dal.StartedUpload:
            reserved = start_upload(**kwargs)
            assert reserved.replacing
            monkeypatch.setattr(dal, "start_upload", start_upload)
            correct()
            db.execute(
                "INSERT INTO conversation_digest (database_id,conversation_id,first_turn,last_turn,note) "
                "SELECT id,'booking',1,2,'Oak and Pine' FROM catalog_database WHERE name=%s",
                (scope,),
            )
            db.execute(
                "INSERT INTO conversation_node (database_id,conversation_id,name,normalized_name,type,kinds) "
                "SELECT id,'booking','Oak','oak','Thing',ARRAY['object'] FROM catalog_database WHERE name=%s",
                (scope,),
            )
            return reserved

        monkeypatch.setattr(dal, "start_upload", pause_after_reservation)
        with pytest.raises(service.UploadLostError):
            write("booking", ["Elm"], start)
    elif takeover == "resume-after-B":
        monkeypatch.setattr(service, "run_conversation_ingest", resume_after_correction)
        with pytest.raises(service.UploadLostError):
            write("booking", ["Elm"], start)
    else:
        original = write("booking", ["Elm"], start)
        assert ("booking", 1, "Elm") in facts()

        def forget_vectors(*_: Any, **__: Any) -> None:
            with pytest.raises(psycopg.errors.LockNotAvailable):
                db.execute(
                    "SELECT 1 FROM conversation_upload WHERE id=%s FOR UPDATE NOWAIT",
                    (original["id"],),
                )

        monkeypatch.setattr(service, "_forget_vectors", forget_vectors)
        write("booking", ["Oak", "Pine"], later)

    assert db.execute(
        "SELECT u.status,u.source_version,u.turns FROM conversation_upload u "
        "JOIN catalog_database d ON d.id=u.database_id "
        "WHERE d.name=%s AND u.conversation_id='booking'",
        (scope,),
    ).fetchone() == ("ingested", None if takeover == "before-cleanup" else later, 2)
    assert facts() == expected
    if takeover == "before-cleanup":
        assert db.execute(
            "SELECT g.note,n.name FROM conversation_digest g "
            "JOIN conversation_node n USING (database_id,conversation_id) "
            "JOIN catalog_database d ON d.id=g.database_id "
            "WHERE d.name=%s AND g.conversation_id='booking'",
            (scope,),
        ).fetchall() == [("Oak and Pine", "Oak")]
