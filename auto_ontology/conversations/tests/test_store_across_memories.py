# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reads with no memory named span every memory and keep their transcripts apart."""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator

import pytest
from sqlalchemy import delete, select

from auto_ontology.conversations.semantic.store import (
    fetch_nodes,
    session_index_by_turn,
)
from auto_ontology.conversations.store import (
    fetch_turns,
    split_transcript_id,
    transcript_id,
    turn_anchors,
    turn_count,
)
from auto_ontology.dal import schema as s
from auto_ontology.dal.session import store


@pytest.fixture
def memories() -> Iterator[tuple[str, str]]:
    """Two memories, each holding turn 0 of a transcript called ``notes``."""
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set")
    try:
        store().query_read("SELECT 1 FROM conversation LIMIT 1")
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"auto_ontology schema unavailable (alembic upgrade head): {exc}")
    suffix = uuid.uuid4().hex[:8]
    names = (f"test-across-a-{suffix}", f"test-across-b-{suffix}")
    for session, name in enumerate(names, start=1):
        store().query_write(s.catalog_database.insert().values(name=name))
        database_id = store().query_read(
            select(s.catalog_database.c.id).where(s.catalog_database.c.name == name)
        )[0]["id"]
        store().query_write(
            s.conversation.insert().values(
                database_id=database_id,
                conversation_id="notes",
                turn_index=0,
                session_index=session,
                question="q",
                answer=f"said in {name}",
                time_anchor=f"2024-0{session}-01",
            )
        )
        store().query_write(
            s.conversation_node.insert().values(
                database_id=database_id,
                conversation_id="notes",
                name=f"cap in {name}",
                normalized_name="cap",
                type="Metric",
                kinds=["fact"],
                turn_indexes=[0],
            )
        )
    yield names
    store().query_write(
        delete(s.catalog_database).where(s.catalog_database.c.name.in_(names))
    )


def test_one_memory_reads_its_own_transcript_by_its_stored_id(
    memories: tuple[str, str],
) -> None:
    first, _ = memories

    rows = fetch_turns(first, spans=[("notes", 0, 0)])

    assert [(row["conversation_id"], row["answer"]) for row in rows] == [
        ("notes", f"said in {first}")
    ]


def test_every_memory_names_each_transcript_with_its_memory(
    memories: tuple[str, str],
) -> None:
    first, second = memories
    a, b = transcript_id(first, "notes"), transcript_id(second, "notes")

    rows = fetch_turns(None, spans=[(b, 0, 0)])

    assert [(row["conversation_id"], row["answer"]) for row in rows] == [
        (b, f"said in {second}")
    ]
    anchors = turn_anchors(None)
    assert anchors[(a, 0)] == "2024-01-01"
    assert anchors[(b, 0)] == "2024-02-01"
    sessions = session_index_by_turn(None)
    assert (sessions[(a, 0)], sessions[(b, 0)]) == (1, 2)
    assert turn_count(None) >= 2


def test_nodes_across_memories_carry_their_memory(
    memories: tuple[str, str],
) -> None:
    first, second = memories
    a, b = transcript_id(first, "notes"), transcript_id(second, "notes")

    assert [node["name"] for node in fetch_nodes(None, conversation_id=a)] == [
        f"cap in {first}"
    ]
    scoped = fetch_nodes(second)
    assert [(node["conversation_id"], node["name"]) for node in scoped] == [
        ("notes", f"cap in {second}")
    ]
    assert {node["conversation_id"] for node in fetch_nodes(None)} >= {a, b}


@pytest.mark.parametrize("name", ["sales", "a/b", "100%", "a%2Fb/%25"])
def test_a_qualified_id_splits_back_into_its_parts(name: str) -> None:
    assert split_transcript_id(transcript_id(name, "b/c")) == (name, "b/c")


def test_a_memory_whose_name_holds_the_separator_stays_apart(
    memories: tuple[str, str],
) -> None:
    """Memory ``m`` with transcript ``b/c`` against memory ``m/b`` with ``c``."""
    first, _ = memories
    slashed = f"{first}/b"
    store().query_write(s.catalog_database.insert().values(name=slashed))
    try:
        ids = {
            name: store().query_read(
                select(s.catalog_database.c.id).where(s.catalog_database.c.name == name)
            )[0]["id"]
            for name in (first, slashed)
        }
        for name, conversation_id in ((first, "b/c"), (slashed, "c")):
            store().query_write(
                s.conversation.insert().values(
                    database_id=ids[name],
                    conversation_id=conversation_id,
                    turn_index=0,
                    session_index=1,
                    question="q",
                    answer=f"{conversation_id} in {name}",
                )
            )
        a, b = transcript_id(first, "b/c"), transcript_id(slashed, "c")

        assert a != b
        for qualified, answer in ((a, f"b/c in {first}"), (b, f"c in {slashed}")):
            rows = fetch_turns(None, spans=[(qualified, 0, 0)])
            assert [(row["conversation_id"], row["answer"]) for row in rows] == [
                (qualified, answer)
            ]
    finally:
        store().query_write(
            delete(s.catalog_database).where(s.catalog_database.c.name == slashed)
        )
