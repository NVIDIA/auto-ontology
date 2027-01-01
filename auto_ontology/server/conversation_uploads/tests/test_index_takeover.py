# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A delayed embedding must not change the answer after a replacement finishes."""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from typing import Any

import pandas as pd
import psycopg
import pytest
from psycopg import sql

from auto_ontology.conversations import ingest
from auto_ontology.conversations.model import Conversation, Turn
from auto_ontology.conversations.store import fetch_turns
from auto_ontology.dal import conversation_uploads as dal
from auto_ontology.infra.postgres import get_postgres_connection_string
from auto_ontology.retrieval.conversation import search
from auto_ontology.server.conversation_uploads import service
from auto_ontology.vdb.postgres import PostgresVDB

OWNER = "planner"
VECTORS = {
    "Amber": [1, 0, 0],
    "Orchid": [0, 1, 0],
    "Rose": [0.4, 0.8, 0.4],
    "Slate": [0, 0, 1],
}


@pytest.fixture
def scope(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("requires migrated Postgres and pgvector")
    name = f"indexorder_{uuid.uuid4().hex[:12]}"
    dsn = get_postgres_connection_string()
    vdb = PostgresVDB(
        connection_string=dsn, collection_name=name, schema_name="vdb", vector_size=3
    )
    monkeypatch.setattr(ingest, "get_conversation_vdb", lambda: vdb)
    monkeypatch.setattr(ingest, "get_embed_params", lambda: None)
    monkeypatch.setattr(search, "shared_vdb", lambda _: vdb)
    monkeypatch.setattr(dal, "has_secret", lambda _: False)
    monkeypatch.setattr(service, "UPLOADS_SCOPE", name)
    monkeypatch.setattr(
        service.ingestion, "trigger_conversation_graph_build", lambda: None
    )
    yield name
    with psycopg.connect(dsn) as conn:
        conn.execute(
            sql.SQL("DROP TABLE IF EXISTS vdb.{}").format(sql.Identifier(name))
        )
        conn.execute("DELETE FROM catalog_database WHERE name = %s", (name,))


def _save(scope: str, name: str, answer: str) -> dict[str, Any]:
    messages = [
        {"role": "user", "content": "Room assignment?"},
        {"role": "assistant", "content": answer},
    ]
    upload = service.upload_conversation(
        raw=json.dumps(messages).encode(),
        file_name=f"{name}.json",
        conversation_id=name,
        replace=True,
        uploaded_by=OWNER,
    )
    assert upload["database_name"] == scope
    return upload


def _indexed(scope: str) -> dict[tuple[str, int], tuple[str, str]]:
    with psycopg.connect(get_postgres_connection_string()) as conn:
        rows = conn.execute(
            sql.SQL(
                "SELECT langchain_metadata->>'conversation_id', "
                "langchain_metadata->>'turn_index', content, embedding::text "
                "FROM vdb.{}"
            ).format(sql.Identifier(scope))
        )
        return {
            (name, int(index)): (content, embedding)
            for name, index, content, embedding in rows
        }


def _top(scope: str, answer: str) -> tuple[str, int, str]:
    (hit,) = search.search_turns(
        "Room assignment?",
        database_name=scope,
        owner=OWNER,
        top_k=1,
        vector=VECTORS[answer],
    )
    return hit.conversation_id, hit.turn_index, hit.answer


def test_delayed_embedding_after_takeover(
    scope: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    paused, resume = Event(), Event()

    def chunks(rows: pd.DataFrame, *args: Any, **kwargs: Any) -> Iterator[pd.DataFrame]:
        for meta, text in zip(rows["metadata"], rows["text"], strict=True):
            answer = text.split("\nanswer: ")[-1]
            meta["embedding"] = VECTORS[answer]
            if answer == "Amber":
                paused.set()
                assert resume.wait(timeout=15), (
                    "B did not complete while A was embedding"
                )
        yield rows

    monkeypatch.setattr(ingest, "batch_embed_chunks", chunks)
    _save(scope, "sibling", "Slate")
    _save(scope, "neighbor", "Rose")
    controls = _indexed(scope)
    with ThreadPoolExecutor(max_workers=1) as pool:
        old = pool.submit(_save, scope, "plan", "Amber")
        try:
            assert paused.wait(timeout=15)
            turns = fetch_turns(scope, owner=OWNER)
            assert any(
                row["conversation_id"] == "plan" and row["answer"] == "Amber"
                for row in turns
            )
            assert ("plan", 0) not in _indexed(scope)
            with psycopg.connect(get_postgres_connection_string()) as conn:
                conn.execute("SET LOCAL lock_timeout = '3s'")
                aged = conn.execute(
                    "UPDATE conversation_upload SET uploaded_at=uploaded_at-interval '7 days' "
                    "WHERE database_id=(SELECT id FROM catalog_database WHERE name=%s) "
                    "AND conversation_id='plan' AND status='ingesting'",
                    (scope,),
                )
                assert aged.rowcount == 1
            winner = _save(scope, "plan", "Orchid")
            assert winner["status"] == "ingested"
            before = _indexed(scope)
            correct = ("plan", 0, "Orchid")
            assert _top(scope, "Orchid") == correct
            content, vector = before["plan", 0]
            assert content.endswith("answer: Orchid") and vector == "[0,1,0]"
            assert not old.done()
        finally:
            resume.set()
        with pytest.raises(service.UploadLostError):
            old.result(timeout=15)
    after = _indexed(scope)
    found = _top(scope, "Orchid")
    assert dal.get_upload(winner["id"])["status"] == "ingested"
    assert ("plan", 0, "Orchid") in [
        (row["conversation_id"], row["turn_index"], row["answer"])
        for row in fetch_turns(scope, owner=OWNER)
    ]
    assert _top(scope, "Slate") == ("sibling", 0, "Slate")
    assert _top(scope, "Rose") == ("neighbor", 0, "Rose")
    assert controls.items() <= after.items()
    assert found == correct
    assert after == before


def test_prune_holds_the_attempt_from_reading_the_keep_set_through_deletion(
    scope: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    locked: list[tuple[str, bool]] = []
    vdb = ingest.get_conversation_vdb()
    keep_ids, remove = ingest._indexable_turn_ids, vdb.delete_by_conversation

    with psycopg.connect(get_postgres_connection_string(), autocommit=True) as other:

        def observe(stage: str) -> None:
            try:
                row = other.execute(
                    "SELECT u.id FROM conversation_upload u JOIN catalog_database d "
                    "ON d.id=u.database_id WHERE d.name=%s AND u.conversation_id='plan' "
                    "FOR UPDATE OF u NOWAIT",
                    (scope,),
                ).fetchone()
                assert row
            except psycopg.errors.LockNotAvailable:
                locked.append((stage, True))
            else:
                locked.append((stage, False))

        def embed(
            rows: pd.DataFrame, *args: Any, **kwargs: Any
        ) -> Iterator[pd.DataFrame]:
            observe("embed")
            for meta in rows["metadata"]:
                meta["embedding"] = VECTORS["Orchid"]
            yield rows

        def snapshot(*args: Any, **kwargs: Any) -> list[str]:
            observe("read keep-set")
            return keep_ids(*args, **kwargs)

        def prune(*args: Any, **kwargs: Any) -> int:
            observe("delete other ids")
            return remove(*args, **kwargs)

        monkeypatch.setattr(ingest, "batch_embed_chunks", embed)
        monkeypatch.setattr(ingest, "_indexable_turn_ids", snapshot)
        monkeypatch.setattr(vdb, "delete_by_conversation", prune)
        assert _save(scope, "plan", "Orchid")["status"] == "ingested"
        assert locked == [
            ("embed", False),
            ("read keep-set", True),
            ("delete other ids", True),
        ]


def test_partial_reembedding_keeps_last_good_vector(
    scope: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # #967 is the direct ingest contract: upload completion itself requires all rows.
    def chunks(rows: pd.DataFrame, *args: Any, **kwargs: Any) -> Iterator[pd.DataFrame]:
        for meta, text in zip(rows["metadata"], rows["text"], strict=True):
            meta["embedding"] = VECTORS.get(text.split("\nanswer: ")[-1], [])
        yield rows

    monkeypatch.setattr(ingest, "batch_embed_chunks", chunks)

    def write(first: str, second: str) -> int:
        return ingest.run_conversation_ingest(
            Conversation(
                conversation_id="partial",
                source="chat",
                turns=(Turn("Room?", first, 0), Turn("Room?", second, 1)),
            ),
            database_name=scope,
        )

    assert write("Amber", "Slate") == 2
    known_good = _indexed(scope)["partial", 1]
    assert known_good[0].endswith("answer: Slate") and known_good[1] == "[0,0,1]"
    assert write("Orchid", "Refused") == 1
    indexed = _indexed(scope)
    assert indexed["partial", 0][0].endswith("answer: Orchid")
    assert indexed["partial", 1] == known_good
