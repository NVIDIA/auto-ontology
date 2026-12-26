# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the turns a reader actually sees after a committed refresh."""

import uuid
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import patch

import psycopg
import pytest
from auto_ontology.conversations import ingest
from auto_ontology.conversations.model import Conversation, Turn
from auto_ontology.dal.session import store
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
def db():
    with psycopg.connect(get_postgres_connection_string(), autocommit=True) as conn:
        yield conn


@pytest.fixture
def demo(db):
    name = "booking_" + uuid.uuid4().hex[:14]
    vdb = PostgresVDB(
        connection_string=get_postgres_connection_string(),
        collection_name=name,
        schema_name="vdb",
    )

    def embed(frame, params, **kw):
        if not frame.empty:
            for item in frame.metadata:
                item["embedding"] = VEC.copy()
            yield frame

    def write(answer, when, scope=name):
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

    def allow(scope=name, user="organizer"):
        assert (
            db.execute(
                "insert into conversation_upload(database_id,conversation_id,file_name,size_bytes,status,uploaded_by) select id,%s,'calendar',20,'ready',%s from catalog_database where name=%s",
                (KEY, user, scope),
            ).rowcount
            == 1
        )

    def context(scope=name, user="organizer", limited=True):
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


@pytest.fixture(params=["named", "search"])
def lookup(request):
    if request.param == "named":
        return lambda ctx: cv.read_turn(ctx, KEY, 1)
    return lambda ctx: cv.conversation(ctx, "meeting")


def test_later_correction_excluded(demo, lookup):
    demo.write(ORIGINAL, JAN)
    demo.allow()
    old = demo.context()
    assert ORIGINAL in lookup(old)
    demo.write(UPDATED, FEB)
    assert UPDATED in lookup(demo.context(limited=False))
    assert UPDATED not in lookup(demo.context())
    assert UPDATED not in lookup(old)


def test_earlier_correction_visible_on_live_refresh(demo, lookup):
    demo.write(ORIGINAL, FEB)
    demo.allow()
    old = demo.context()
    assert ORIGINAL not in lookup(old)
    demo.write(UPDATED, JAN)
    assert UPDATED in lookup(demo.context())
    assert UPDATED in lookup(old)


def test_scope_and_revoke(demo, db, lookup):
    other = demo.name + "other"
    demo.write(ORIGINAL, JAN)
    demo.allow()
    demo.write(UPDATED, JAN, other)
    demo.allow(other)
    ctx = demo.context()
    a = lookup(ctx)
    assert ORIGINAL in a and UPDATED not in a
    assert ORIGINAL not in lookup(demo.context(user="guest"))
    assert (
        db.execute(
            "delete from conversation_upload where database_id=(select id from catalog_database where name=%s)",
            (demo.name,),
        ).rowcount
        == 1
    )
    b = lookup(ctx)
    assert ORIGINAL not in b and UPDATED not in b
    assert UPDATED in lookup(demo.context(other))


def test_same_day_refresh_and_reversion(demo, lookup):
    demo.write(ORIGINAL, JAN)
    demo.allow()
    for wanted, excluded in [
        (ORIGINAL, UPDATED),
        (UPDATED, ORIGINAL),
        (ORIGINAL, UPDATED),
    ]:
        demo.write(wanted, JAN)
        r = lookup(demo.context())
        assert wanted in r and excluded not in r


def test_receipt_not_permission(demo, db):
    demo.write(ORIGINAL, JAN)
    demo.allow()
    ctx = demo.context()
    assert ORIGINAL in cv.read_turn(ctx, KEY, 1)
    cited = [KEY + "#1"]
    receipt = cv.citations(ctx, cited)
    assert receipt.read == tuple(cited)
    demo.write(UPDATED, JAN)
    fresh = demo.context()
    assert not cv.citations(fresh, cited).read
    assert UPDATED in cv.read_turn(fresh, KEY, 1)
    assert (
        db.execute(
            "delete from conversation_upload where database_id=(select id from catalog_database where name=%s)",
            (demo.name,),
        ).rowcount
        == 1
    )
    assert UPDATED not in cv.read_turn(ctx, KEY, 1)
    assert not cv.citations(demo.context(), cited).read


@pytest.mark.parametrize("change", ["correct", "revoke", "restore_date"])
def test_change_during_read_withholds_the_result(demo, db, lookup, change):
    demo.write(ORIGINAL, JAN)
    demo.allow()
    ctx = demo.context()
    anchors = cv.turn_anchors

    def interrupt(scope, *, owner):
        saved = anchors(scope, owner=owner)
        if change == "revoke":
            db.execute(
                "delete from conversation_upload where database_id=(select id from catalog_database where name=%s)",
                (demo.name,),
            )
        else:
            demo.write(UPDATED, FEB)
            if change == "restore_date":
                demo.write(ORIGINAL, JAN)
        return saved

    with patch.object(cv, "turn_anchors", side_effect=interrupt):
        result = lookup(ctx)
    assert "changed" in result and UPDATED not in result and ORIGINAL not in result
    assert not ctx.received


@pytest.mark.parametrize("expired", [False, True])
def test_losing_writer_cannot_change_visible_text(db, demo, expired, request):
    scope = "invitation_" + uuid.uuid4().hex[:12]
    request.addfinalizer(
        lambda: db.execute("delete from catalog_database where name=%s", (scope,))
    )
    start = datetime(2025, 1, 2, 12, tzinfo=timezone.utc)
    later = start + timedelta(days=1)

    def run(label, when):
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

    def persist(conv, database_name, **kwargs):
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
