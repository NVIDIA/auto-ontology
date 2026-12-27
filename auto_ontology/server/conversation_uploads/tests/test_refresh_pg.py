# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the turns a reader actually sees after a committed refresh."""

from __future__ import annotations

import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import psycopg
import pytest
from langchain_core.messages import AIMessage
from auto_ontology.conversations import ingest
from auto_ontology.conversations.model import Conversation, Turn
from auto_ontology.dal.session import store, write_transaction
from auto_ontology.infra.postgres import get_postgres_connection_string
from auto_ontology.retrieval.conversation import search
from auto_ontology.retrieval.conversation import semantic_search as sem
from auto_ontology.retrieval.conversation.cutoff import RecordedCutoff
from auto_ontology.retrieval.text_to_sql.react import conversation as cv, loop
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
from auto_ontology.retrieval.text_to_sql.tests.react_fakes import ScriptedModel, call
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


@pytest.fixture(params=["named", "search"])
def lookup(request: pytest.FixtureRequest) -> Callable[[ToolContext], str]:
    if request.param == "named":
        return lambda ctx: cv.read_turn(ctx, KEY, 1)
    return lambda ctx: cv.conversation(ctx, "meeting")


def test_accepted_limit_cannot_change_after_last_eligible_turn_moves(
    demo: SimpleNamespace,
) -> None:
    demo.write(ORIGINAL, JAN)
    demo.allow()
    ctx = demo.context(limited=False)
    assert loop._set_cutoff(ctx, "conversation", "2025-01-15", None) is None
    demo.write(UPDATED, FEB)
    assert loop._set_cutoff(ctx, "conversation", "2025-01-15", None)
    refused = loop._set_cutoff(ctx, "conversation", "2025-03-01", None)
    assert refused and "already limited" in refused
    assert UPDATED not in cv.read_turn(ctx, KEY, 1)


@pytest.mark.parametrize("original_date", [JAN, FEB])
def test_changed_cited_turn_needs_a_new_read(
    demo: SimpleNamespace, lookup: Callable[[ToolContext], str], original_date: str
) -> None:
    demo.write(ORIGINAL, original_date)
    demo.allow()
    ctx = demo.context(limited=False)
    assert ORIGINAL in lookup(ctx)
    ctx.recorded_cutoff = RecordedCutoff(date(2025, 1, 15), True)
    demo.write(UPDATED, JAN)
    cited = [KEY + "#1"]
    ctx.citations = cv.citations(ctx, cited)
    assert cv.cutoff_refusal(ctx)
    assert not cv.citations(ctx, cited).read
    ctx.last_answer_attempt = True
    assert cv.cutoff_refusal(ctx)
    ctx.last_answer_attempt = False
    assert UPDATED in lookup(ctx)
    ctx.citations = cv.citations(ctx, cited)
    assert ctx.citations.read == tuple(cited)
    assert cv.cutoff_refusal(ctx) is None


def test_episode_can_reread_a_turn_invalidated_at_submit(
    demo: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_CITATIONS", "true")
    demo.write(ORIGINAL, JAN)
    demo.allow()
    ctx = demo.context()
    read = dict(conversation=KEY, turn=1)
    cited = [KEY + "#1"]
    model = ScriptedModel(
        [
            AIMessage(content="", tool_calls=[request])
            for request in [
                call("read_turn", "1", **read),
                call("submit", "2", response=ORIGINAL, cited=cited),
                call("read_turn", "3", **read),
                call("read_turn", "4", **read),
                call("submit", "5", response=UPDATED, cited=cited),
            ]
        ]
    )

    def read_then_correct(ctx: ToolContext, conversation: str, turn: int) -> str:
        text = cv.read_turn(ctx, conversation, turn)
        if ORIGINAL in text:
            demo.write(UPDATED, JAN)
        return text

    monkeypatch.setattr(loop, "read_turn", read_then_correct)
    result = loop.run_episode(model, ctx, "Which room?")
    observations = [t["content"] for t in result.trajectory if t["role"] == "tool"]
    assert ORIGINAL in observations[0]
    assert "Read it again" in observations[1]
    assert UPDATED in observations[2]
    assert observations[3].startswith("You already made this exact call")
    assert result.reason == "submitted"
    assert result.tool_calls == 5
    assert ctx.citations and ctx.citations.read == tuple(cited)


def test_unchanged_cited_turn_survives_later_limit(
    demo: SimpleNamespace, lookup: Callable[[ToolContext], str]
) -> None:
    demo.write(ORIGINAL, JAN)
    demo.allow()
    ctx = demo.context(limited=False)
    assert ORIGINAL in lookup(ctx)
    assert loop._set_cutoff(ctx, "conversation", "2025-01-15", None) is None
    ctx.citations = cv.citations(ctx, [KEY + "#1"])
    assert cv.cutoff_refusal(ctx) is None
    assert ctx.citations.read == (KEY + "#1",)


def test_direct_read_locks_a_previously_empty_limit(demo: SimpleNamespace) -> None:
    demo.write(ORIGINAL, FEB)
    demo.allow()
    ctx = demo.context(limited=False)
    assert loop._set_cutoff(ctx, "conversation", "2025-01-15", None)
    demo.write(UPDATED, JAN)
    assert UPDATED in cv.read_turn(ctx, KEY, 1)
    refused = loop._set_cutoff(ctx, "conversation", "2025-03-01", None)
    assert refused and "already limited" in refused


@pytest.mark.parametrize("limited", [True, False])
def test_note_cannot_support_a_replacement(
    demo: SimpleNamespace, limited: bool
) -> None:
    demo.write(ORIGINAL, JAN if limited else FEB)
    demo.allow()
    ctx = demo.context(limited=limited)
    note = sem.SemanticHits(
        note=f"{ORIGINAL} (turn 1)", nodes=[{"conversation_id": KEY}]
    )
    with patch.object(cv, "search_semantic", return_value=note):
        assert ORIGINAL in cv.conversation(ctx, "meeting")
    cited = [KEY + "#1"]
    ctx.citations = cv.citations(ctx, cited)
    assert ctx.citations.noted == tuple(cited)
    if limited:
        assert cv.cutoff_refusal(ctx) is None
    else:
        assert loop._set_cutoff(ctx, "conversation", "2025-01-15", None)
    demo.write(UPDATED, JAN)
    assert cv.cutoff_refusal(ctx)
    assert UPDATED in cv.read_turn(ctx, KEY, 1)
    ctx.citations = cv.citations(ctx, cited)
    assert cv.cutoff_refusal(ctx) is None


@pytest.mark.parametrize("direct", [True, False])
def test_compare_only_the_excerpt_shown(demo: SimpleNamespace, direct: bool) -> None:
    prefix = "booking " * 110
    demo.write(prefix + ORIGINAL, JAN)
    demo.allow()
    ctx = demo.context()
    text = cv.read_turn(ctx, KEY, 1) if direct else cv.conversation(ctx, "meeting")
    assert (ORIGINAL in text) is direct
    ctx.citations = cv.citations(ctx, [KEY + "#1"])
    assert ctx.citations.read
    demo.write(prefix + UPDATED, JAN)
    assert bool(cv.cutoff_refusal(ctx)) is direct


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


def test_later_correction_excluded(
    demo: SimpleNamespace, lookup: Callable[[ToolContext], str]
) -> None:
    demo.write(ORIGINAL, JAN)
    demo.allow()
    old = demo.context()
    assert ORIGINAL in lookup(old)
    demo.write(UPDATED, FEB)
    assert UPDATED in lookup(demo.context(limited=False))
    assert UPDATED not in lookup(demo.context())
    assert UPDATED not in lookup(old)


def test_earlier_correction_visible_on_live_refresh(
    demo: SimpleNamespace, lookup: Callable[[ToolContext], str]
) -> None:
    demo.write(ORIGINAL, FEB)
    demo.allow()
    old = demo.context()
    assert ORIGINAL not in lookup(old)
    demo.write(UPDATED, JAN)
    assert UPDATED in lookup(demo.context())
    assert UPDATED in lookup(old)


def test_scope_and_revoke(
    demo: SimpleNamespace,
    db: psycopg.Connection[Any],
    lookup: Callable[[ToolContext], str],
) -> None:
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


def test_same_day_refresh_and_reversion(
    demo: SimpleNamespace, lookup: Callable[[ToolContext], str]
) -> None:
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


def test_receipt_not_permission(
    demo: SimpleNamespace, db: psycopg.Connection[Any]
) -> None:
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
def test_change_during_read_withholds_the_result(
    demo: SimpleNamespace,
    db: psycopg.Connection[Any],
    lookup: Callable[[ToolContext], str],
    change: str,
) -> None:
    demo.write(ORIGINAL, JAN)
    demo.allow()
    ctx = demo.context()
    anchors = cv.turn_anchors

    def interrupt(
        scope: str | None, *, owner: str | None
    ) -> dict[tuple[str, int], str | None]:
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
