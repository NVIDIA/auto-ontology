# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check that an upload another attempt replaced changes nothing a reader sees."""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import psycopg
import pytest
from auto_ontology.conversations import ingest
from auto_ontology.conversations.model import Conversation, Turn
from auto_ontology.dal.session import store, write_transaction
from auto_ontology.infra.postgres import get_postgres_connection_string
from auto_ontology.retrieval.conversation import search
from auto_ontology.retrieval.conversation import semantic_search as sem
from auto_ontology.retrieval.conversation.cutoff import RecordedCutoff
from auto_ontology.retrieval.text_to_sql.react import conversation as cv
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
from auto_ontology.server.conversation_uploads import service
from auto_ontology.vdb.postgres import PostgresVDB

JAN = "2025-01-02"
FEB = "2025-02-02"
ORIGINAL = "Room Elm"
UPDATED = "Room Oak"
KEY = "booking"
VEC = [1.0] + [0.0] * 2047


@pytest.fixture
def db() -> Iterator[psycopg.Connection[Any]]:
    with psycopg.connect(get_postgres_connection_string(), autocommit=True) as conn:
        yield conn


@pytest.fixture
def demo(db: psycopg.Connection[Any]) -> Iterator[SimpleNamespace]:
    name = "booking_" + uuid.uuid4().hex[:14]
    vdb = PostgresVDB(
        connection_string=get_postgres_connection_string(),
        collection_name=name,
        schema_name="vdb",
    )

    def embed(frame: pd.DataFrame, params: object, **kw: Any) -> Iterator[pd.DataFrame]:
        if not frame.empty:
            for item in frame.metadata:
                # A deleted tail would outrank every first turn for VEC.
                item["embedding"] = VEC.copy() if item["turn_index"] > 1 else VEC[::-1]
            yield frame

    def write(answer: str, when: str, scope: str = name) -> None:
        conv = Conversation(
            KEY,
            (
                Turn(
                    "Where is the meeting?",
                    answer,
                    1,
                    session_index=1,
                    time_anchor=when,
                ),
            ),
            source="chat",
        )
        assert ingest.run_conversation_ingest(conv, database_name=scope) == 1

    def allow(scope: str = name, user: str = "organizer") -> None:
        assert (
            db.execute(
                "insert into conversation_upload(database_id,conversation_id,file_name,size_bytes,status,uploaded_by) select id,%s,'calendar',20,'ready',%s from catalog_database where name=%s",
                (KEY, user, scope),
            ).rowcount
            == 1
        )

    def context(
        scope: str = name, user: str = "organizer", limited: bool = True
    ) -> ToolContext:
        return ToolContext(
            connectors=[],
            database_name=scope,
            memory_owner=user,
            conversation_answers=True,
            recorded_cutoff=RecordedCutoff(date(2025, 1, 15), True)
            if limited
            else None,
        )

    with (
        patch.object(ingest, "batch_embed_chunks", side_effect=embed),
        patch.object(ingest, "get_embed_params", return_value=object()),
        patch.object(ingest, "get_conversation_vdb", return_value=vdb),
        patch.object(search, "shared_vdb", return_value=vdb),
        patch.object(sem, "_query_vector", return_value=VEC),
        patch.object(sem, "_matched_ids", return_value=[]),
        patch.object(sem, "_matched_path_endpoints", return_value=[]),
    ):
        try:
            yield SimpleNamespace(write=write, allow=allow, context=context, name=name)
        finally:
            vdb.close()
            db.execute(
                psycopg.sql.SQL("drop table if exists vdb.{}").format(
                    psycopg.sql.Identifier(name)
                )
            )
            db.execute(
                "delete from catalog_database where name=any(%s)",
                ([name, name + "other"],),
            )


@pytest.mark.parametrize("successor", ["refresh", "blank", "no_reset"])
def test_takeover_reconciles_tail_before_search(
    demo: SimpleNamespace, db: psycopg.Connection[Any], successor: str
) -> None:
    start = datetime(2025, 1, 2, tzinfo=timezone.utc)
    winner = start + timedelta(days=1)

    def upload(
        turns: list[Turn], when: datetime, key: str = KEY, owner: str = "organizer"
    ) -> None:
        service._ingest(
            turns,
            scope=demo.name,
            transcript=key,
            file_name="booking.json",
            size_bytes=70,
            uploaded_by=owner,
            replace=True,
            source_version=when,
        )

    def nearest(owner: str) -> list[str]:
        return [
            hit.answer
            for hit in search.search_turns(
                "meeting", database_name=demo.name, owner=owner, vector=VEC, top_k=1
            )
        ]

    def indexed(scope: str) -> list[str]:
        hits = ingest.get_conversation_vdb().retrieval_within(
            VEC, {(scope, KEY)}, field="conversation_id", label="Conversation", top_k=3
        )
        return [hit["text"] for hit in hits]

    other = demo.name + "other"
    demo.write("Room Birch", JAN, other)
    demo.allow(other, "guest")
    first = Turn("Where?", ORIGINAL, 1)
    tail = Turn("Where next?", "Room Pine", 2)
    upload([first, tail], start)
    upload([Turn("Where?", "Room Ash", 1)], start, "private", "guest")
    if successor == "blank":
        upload([Turn("Where?", UPDATED, 1)], start, "fallback")
    assert nearest("organizer") == [tail.answer]
    guard = service.uploads_dal.ingest_write

    @contextmanager
    def takeover(upload_row: dict[str, Any]) -> Iterator[None]:
        with guard(upload_row):
            yield
        # Only after the losing shrink commits, before its vector cleanup.
        if upload_row["source_version"] == winner:
            return
        if db.execute(
            "select 1 from conversation c join catalog_database d on d.id=c.database_id "
            "where d.name=%s and c.conversation_id=%s and c.turn_index=2",
            (demo.name, KEY),
        ).fetchone():
            return
        assert tail.answer in indexed(demo.name)[0]
        assert (
            db.execute(
                "update conversation_upload set uploaded_at=now()-interval '1 year' where id=%s",
                (upload_row["id"],),
            ).rowcount
            == 1
        )
        replacement = Turn("Where?", UPDATED, 1)
        if successor == "no_reset":
            attempt = service.uploads_dal.start_upload(
                database_name=demo.name,
                conversation_id=KEY,
                file_name="booking.json",
                size_bytes=70,
                uploaded_by="organizer",
                replace=True,
                source_version=winner,
            ).upload
            assert (
                ingest.run_conversation_ingest(
                    Conversation(KEY, (replacement,), source="chat"),
                    database_name=demo.name,
                    reset=False,
                    write_guard=lambda: guard(attempt),
                )
                == 1
            )
            assert service.uploads_dal.finish_ingest(attempt, turns=1)
        else:
            upload([Turn("", "", 1) if successor == "blank" else replacement], winner)

    with (
        patch.object(service, "_forget_graph"),
        patch.object(service.uploads_dal, "ingest_write", takeover),
        pytest.raises(service.UploadLostError),
    ):
        upload([first], start)
    assert nearest("organizer") == [UPDATED]
    assert nearest("guest") == ["Room Ash"]
    assert "Room Birch" in indexed(other)[0]
    # Hydration reads live SQL text even for an old vector at the same index.
    vectors = indexed(demo.name)
    if successor == "blank":
        assert not vectors
    else:
        assert len(vectors) == 1 and UPDATED in vectors[0]
    assert db.execute(
        "select status, source_version from conversation_upload u join catalog_database d "
        "on d.id=u.database_id where d.name=%s and u.conversation_id=%s",
        (demo.name, KEY),
    ).fetchone() == ("ingested", winner)


def test_rollback_keeps_tail_vector(demo: SimpleNamespace) -> None:
    first = Turn("Where?", ORIGINAL, 1, session_index=1, time_anchor=JAN)
    tail = Turn("Where next?", UPDATED, 2, session_index=1, time_anchor=JAN)
    long = Conversation(KEY, (first, tail), source="chat")
    short = Conversation(KEY, (first,), source="chat")
    assert ingest.run_conversation_ingest(long, database_name=demo.name) == 2
    demo.allow()

    @contextmanager
    def interrupted() -> Iterator[None]:
        with write_transaction():
            yield
            raise RuntimeError("interrupt before commit")

    vdb = ingest.get_conversation_vdb()
    with patch.object(vdb, "delete_by_id", wraps=vdb.delete_by_id) as drop:
        with pytest.raises(RuntimeError, match="interrupt before commit"):
            ingest.run_conversation_ingest(
                short, database_name=demo.name, write_guard=interrupted
            )
        assert UPDATED in cv.read_turn(demo.context(), KEY, 2)
        hits = search.search_turns(
            "meeting", database_name=demo.name, owner="organizer", vector=VEC, top_k=1
        )
        assert [hit.answer for hit in hits] == [UPDATED]
        drop.assert_not_called()
        assert ingest.run_conversation_ingest(short, database_name=demo.name) == 1
        drop.assert_called_once()


@pytest.mark.parametrize("expired", [False, True])
def test_losing_writer_cannot_change_visible_text(
    db: psycopg.Connection[Any],
    demo: SimpleNamespace,
    expired: bool,
    request: pytest.FixtureRequest,
) -> None:
    scope = "invitation_" + uuid.uuid4().hex[:12]
    request.addfinalizer(
        lambda: db.execute("delete from catalog_database where name=%s", (scope,))
    )
    start = datetime(2025, 1, 2, 12, tzinfo=timezone.utc)
    later = start + timedelta(days=1)

    def run(label: str, when: datetime) -> dict[str, Any]:
        return service._ingest(
            [Turn("Where?", label, 1)],
            scope=scope,
            transcript=KEY,
            file_name="booking.json",
            size_bytes=70,
            uploaded_by="organizer",
            replace=True,
            source_version=when,
        )

    def persist(conv: Conversation, database_name: str, **kwargs: Any) -> int:
        if conv.turns[0].answer == ORIGINAL:
            if expired:
                assert (
                    db.execute(
                        "update conversation_upload set uploaded_at=now()-interval '1 year' where database_id=(select id from catalog_database where name=%s)",
                        (scope,),
                    ).rowcount
                    == 1
                )
                run(UPDATED, later)
            else:
                with pytest.raises(service.UploadInProgressError):
                    run(UPDATED, later)
        return ingest.run_conversation_ingest(
            conv, database_name=database_name, **kwargs
        )

    with (
        patch.object(service, "_forget_graph"),
        patch.object(service, "run_conversation_ingest", side_effect=persist),
    ):
        if expired:
            with pytest.raises(service.UploadLostError):
                run(ORIGINAL, start)
        else:
            run(ORIGINAL, start)
    row = store().query_read(
        "select status,source_version from conversation_upload where database_id=(select id from catalog_database where name=:db)",
        {"db": scope},
    )[0]
    assert row["status"] == "ingested" and row["source_version"] == (
        later if expired else start
    )
    result = cv.read_turn(
        ToolContext(connectors=[], database_name=scope, memory_owner="organizer"),
        KEY,
        1,
    )
    assert (UPDATED if expired else ORIGINAL) in result
