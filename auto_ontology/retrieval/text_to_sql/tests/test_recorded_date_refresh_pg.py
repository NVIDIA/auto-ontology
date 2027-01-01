# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the turns a reader actually sees after a committed refresh."""

from __future__ import annotations

import uuid
from collections.abc import Callable, Iterator
from typing import Any
from datetime import date
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import psycopg
import pytest
from langchain_core.messages import AIMessage
from auto_ontology.conversations import ingest
from auto_ontology.conversations.model import Conversation, Turn
from auto_ontology.infra.postgres import get_postgres_connection_string
from auto_ontology.retrieval.conversation import search
from auto_ontology.retrieval.conversation import semantic_search as sem
from auto_ontology.retrieval.conversation.cutoff import RecordedCutoff
from auto_ontology.retrieval.text_to_sql.react import conversation as cv, loop
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
from auto_ontology.retrieval.text_to_sql.tests.react_fakes import ScriptedModel, call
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


def test_direct_read_locks_a_previously_empty_limit(demo: SimpleNamespace) -> None:
    demo.write(ORIGINAL, FEB)
    demo.allow()
    ctx = demo.context(limited=False)
    assert loop._set_cutoff(ctx, "conversation", "2025-01-15", None)
    demo.write(UPDATED, JAN)
    assert UPDATED in cv.read_turn(ctx, KEY, 1)
    refused = loop._set_cutoff(ctx, "conversation", "2025-03-01", None)
    assert refused and "already limited" in refused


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


def test_date_change_during_read_is_retryable(
    demo: SimpleNamespace,
    lookup: Callable[[ToolContext], str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    demo.write(ORIGINAL, JAN)
    demo.allow()
    ctx = demo.context()
    real_anchors = cv.turn_anchors
    changed = False

    def change_after_first_snapshot(scope: str, *, owner: str) -> dict:
        nonlocal changed
        dates = real_anchors(scope, owner=owner)
        if not changed:
            changed = True
            demo.write(UPDATED, FEB)
        return dates

    monkeypatch.setattr(cv, "turn_anchors", change_after_first_snapshot)
    assert "dates changed during this read" in lookup(ctx)
    assert not ctx.received
    assert UPDATED not in lookup(ctx)
    demo.write(UPDATED, JAN)
    assert UPDATED in lookup(ctx)


def test_citation_rechecks_the_recorded_date(demo: SimpleNamespace) -> None:
    demo.write(ORIGINAL, JAN)
    demo.allow()
    ctx = demo.context()
    assert ORIGINAL in cv.read_turn(ctx, KEY, 1)
    ctx.citations = cv.citations(ctx, [KEY + "#1"])
    demo.write(UPDATED, FEB)
    assert "limited to evidence" in (cv.cutoff_refusal(ctx) or "")


def test_episode_rereads_after_date_correction_but_not_when_unchanged(
    demo: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    demo.write(ORIGINAL, FEB)
    demo.allow()
    ctx = demo.context()
    read = dict(conversation=KEY, turn=1)
    model = ScriptedModel(
        [
            AIMessage(content="", tool_calls=[request])
            for request in [
                call("read_turn", "1", **read),
                call("read_turn", "2", **read),
                call("read_turn", "3", **read),
                call("submit", "4", response=UPDATED),
            ]
        ]
    )

    def read_then_correct(ctx: ToolContext, conversation: str, turn: int) -> str:
        text = cv.read_turn(ctx, conversation, turn)
        if text.startswith("Not read:"):
            demo.write(UPDATED, JAN)
        return text

    monkeypatch.setattr(loop, "read_turn", read_then_correct)
    result = loop.run_episode(model, ctx, "Where did we agree to meet?")
    observations = [t["content"] for t in result.trajectory if t["role"] == "tool"]
    assert observations[0].startswith("Not read:")
    assert UPDATED in observations[1]
    assert observations[2] == loop._REPEATED_CALL
    assert result.reason == "submitted"
