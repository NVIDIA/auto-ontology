# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reads with no memory named span every memory and keep their transcripts apart.

Every read is one owner's: the transcripts here are uploaded by :data:`OWNER`,
and a read as anyone else finds none of them.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator

import pytest
from sqlalchemy import delete, select

from auto_ontology.conversations.semantic.digest import _owners, fetch_digests
from auto_ontology.conversations.semantic.store import (
    fetch_nodes,
    session_index_by_turn,
)
from auto_ontology.conversations.store import (
    EVERYONE,
    SelectedUploads,
    fetch_turns,
    owned_transcripts,
    split_transcript_id,
    transcript_id,
    turn_anchors,
    turn_count,
)
from auto_ontology.dal import schema as s
from auto_ontology.dal.schema import ConversationOrigin, ConversationUploadStatus
from auto_ontology.dal.session import store
from auto_ontology.retrieval.conversation.inventory import conversation_inventory
from auto_ontology.retrieval.conversation.outline import conversation_outline

OWNER = "u-owner"


def _own(database_id: str, conversation_id: str, owner: str | None = OWNER) -> None:
    store().query_write(
        s.conversation_upload.insert().values(
            database_id=database_id,
            conversation_id=conversation_id,
            file_name=f"{conversation_id}.json",
            size_bytes=1,
            status=ConversationUploadStatus.READY.value,
            uploaded_by=owner,
        )
    )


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
        _own(database_id, "notes")
        store().query_write(
            s.conversation.insert().values(
                database_id=database_id,
                conversation_id="notes",
                source="chat",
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

    rows = fetch_turns(first, owner=OWNER, spans=[("notes", 0, 0)])

    assert [(row["conversation_id"], row["answer"]) for row in rows] == [
        ("notes", f"said in {first}")
    ]


def test_selected_uploads_limit_every_read_within_a_shared_memory(
    memories: tuple[str, str],
) -> None:
    scope, _ = memories
    db_id = store().query_read(
        select(s.catalog_database.c.id).where(s.catalog_database.c.name == scope)
    )[0]["id"]
    _own(db_id, "sibling")
    store().query_write(
        s.conversation.insert().values(
            database_id=db_id,
            conversation_id="sibling",
            source="chat",
            turn_index=0,
            question="Where?",
            answer="Second room",
            time_anchor="2024-09-01",
        )
    )
    one = SelectedUploads(OWNER, ("sibling",))
    both = SelectedUploads(OWNER, ("notes", "sibling"))
    assert owned_transcripts(one, scope) == {(scope, "sibling")}
    assert turn_count(scope, owner=one) == 1
    assert set(turn_anchors(scope, owner=one)) == {("sibling", 0)}
    assert fetch_nodes(scope, owner=one) == []
    assert fetch_turns(scope, owner=one, spans=[("notes", 0, 0)]) == []
    assert [r["answer"] for r in fetch_turns(scope, owner=one)] == ["Second room"]
    assert {r["conversation_id"] for r in fetch_turns(scope, owner=both)} == {
        "notes",
        "sibling",
    }
    assert not owned_transcripts(SelectedUploads("u-other", ("sibling",)), scope)


def test_every_memory_names_each_transcript_with_its_memory(
    memories: tuple[str, str],
) -> None:
    first, second = memories
    a, b = transcript_id(first, "notes"), transcript_id(second, "notes")

    rows = fetch_turns(None, owner=OWNER, spans=[(b, 0, 0)])

    assert [(row["conversation_id"], row["answer"]) for row in rows] == [
        (b, f"said in {second}")
    ]
    anchors = turn_anchors(None, owner=OWNER)
    assert anchors[(a, 0)] == "2024-01-01"
    assert anchors[(b, 0)] == "2024-02-01"
    sessions = session_index_by_turn(None, owner=OWNER)
    assert (sessions[(a, 0)], sessions[(b, 0)]) == (1, 2)
    assert turn_count(None, owner=OWNER) >= 2


def test_nodes_across_memories_carry_their_memory(
    memories: tuple[str, str],
) -> None:
    first, second = memories
    a, b = transcript_id(first, "notes"), transcript_id(second, "notes")

    assert [
        node["name"] for node in fetch_nodes(None, owner=OWNER, conversation_id=a)
    ] == [f"cap in {first}"]
    scoped = fetch_nodes(second, owner=OWNER)
    assert [(node["conversation_id"], node["name"]) for node in scoped] == [
        ("notes", f"cap in {second}")
    ]
    assert {node["conversation_id"] for node in fetch_nodes(None, owner=OWNER)} >= {
        a,
        b,
    }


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
            _own(ids[name], conversation_id)
            store().query_write(
                s.conversation.insert().values(
                    database_id=ids[name],
                    conversation_id=conversation_id,
                    source="chat",
                    turn_index=0,
                    session_index=1,
                    question="q",
                    answer=f"{conversation_id} in {name}",
                )
            )
        a, b = transcript_id(first, "b/c"), transcript_id(slashed, "c")

        assert a != b
        for qualified, answer in ((a, f"b/c in {first}"), (b, f"c in {slashed}")):
            rows = fetch_turns(None, owner=OWNER, spans=[(qualified, 0, 0)])
            assert [(row["conversation_id"], row["answer"]) for row in rows] == [
                (qualified, answer)
            ]
    finally:
        store().query_write(
            delete(s.catalog_database).where(s.catalog_database.c.name == slashed)
        )


@pytest.mark.parametrize("scope", ["first", None])
def test_no_read_finds_another_users_transcripts(
    memories: tuple[str, str], scope: str | None
) -> None:
    """With a memory named or across every memory, a stranger finds nothing."""
    first, _ = memories
    database_name = first if scope == "first" else None
    notes = "notes" if scope == "first" else transcript_id(first, "notes")

    for owner in ("someone-else", None):
        assert fetch_turns(database_name, owner=owner, spans=[(notes, 0, 0)]) == []
        assert fetch_nodes(database_name, owner=owner, conversation_id=notes) == []
        assert (notes, 0) not in turn_anchors(database_name, owner=owner)
        assert (notes, 0) not in session_index_by_turn(database_name, owner=owner)
    assert turn_count(first, owner="someone-else") == 0
    assert turn_count(first, owner=None) == 0


def test_the_overview_tools_list_only_the_owners_transcripts(
    memories: tuple[str, str],
) -> None:
    """Notes, subjects and the outline name a transcript only to its owner."""
    first, _ = memories
    database_id = store().query_read(
        select(s.catalog_database.c.id).where(s.catalog_database.c.name == first)
    )[0]["id"]
    store().query_write(
        s.conversation_digest.insert().values(
            database_id=database_id,
            conversation_id="notes",
            first_turn=0,
            last_turn=0,
            note=f"[0] note in {first}",
        )
    )
    store().query_write(
        s.conversation_node.insert().values(
            database_id=database_id,
            conversation_id="notes",
            name=f"hub in {first}",
            normalized_name="hub",
            type="Place",
            kinds=["object"],
            turn_indexes=[0],
        )
    )

    assert [d.note for d in fetch_digests(first, owner=OWNER)] == [
        f"[0] note in {first}"
    ]
    assert conversation_inventory(first, owner=OWNER) == (f"hub in {first}",)
    assert [e.name for e in conversation_outline(first, owner=OWNER)] == [
        f"cap in {first}"
    ]
    for owner in ("someone-else", None):
        assert fetch_digests(first, owner=owner) == []
        assert conversation_inventory(first, owner=owner) == ()
        assert conversation_outline(first, owner=owner) == ()


def test_the_overview_tools_list_every_memory_with_none_named(
    memories: tuple[str, str],
) -> None:
    """Each memory's transcript named apart, as search names it, and only the owner's."""
    first, second = memories
    for name in memories:
        database_id = store().query_read(
            select(s.catalog_database.c.id).where(s.catalog_database.c.name == name)
        )[0]["id"]
        store().query_write(
            s.conversation_digest.insert().values(
                database_id=database_id,
                conversation_id="notes",
                first_turn=0,
                last_turn=0,
                note=f"[0] note in {name}",
            )
        )
        store().query_write(
            s.conversation_node.insert().values(
                database_id=database_id,
                conversation_id="notes",
                name=f"hub in {name}",
                normalized_name="hub",
                type="Place",
                kinds=["object"],
                turn_indexes=[0],
            )
        )

    ours = set(memories)
    digests = [
        d
        for d in fetch_digests(None, owner=OWNER)
        if split_transcript_id(d.conversation_id)[0] in ours
    ]
    assert sorted((d.conversation_id, d.note) for d in digests) == [
        (transcript_id(first, "notes"), f"[0] note in {first}"),
        (transcript_id(second, "notes"), f"[0] note in {second}"),
    ]
    subjects = set(conversation_inventory(None, owner=OWNER))
    assert {f"hub in {first}", f"hub in {second}"} <= subjects
    outline = {
        (e.conversation_id, e.name, e.session_index)
        for e in conversation_outline(None, owner=OWNER)
    }
    assert {
        (transcript_id(first, "notes"), f"cap in {first}", 1),
        (transcript_id(second, "notes"), f"cap in {second}", 2),
    } <= outline

    for owner in (f"u-stranger-{uuid.uuid4().hex[:8]}", None):
        assert fetch_digests(None, owner=owner) == []
        assert conversation_inventory(None, owner=owner) == ()
        assert conversation_outline(None, owner=owner) == ()


def test_a_transcript_with_no_owner_is_no_ones_memory(
    memories: tuple[str, str],
) -> None:
    """Fail closed: an ownerless row is read by the graph builder, not by users."""
    first, _ = memories
    store().query_write(
        s.conversation_upload.update()
        .where(s.conversation_upload.c.uploaded_by == OWNER)
        .where(s.conversation_upload.c.file_name == "notes.json")
        .where(
            s.conversation_upload.c.database_id.in_(
                select(s.catalog_database.c.id).where(
                    s.catalog_database.c.name == first
                )
            )
        )
        .values(uploaded_by=None)
    )

    assert fetch_turns(first, owner=OWNER, spans=[("notes", 0, 0)]) == []
    assert [
        row["answer"]
        for row in fetch_turns(first, owner=EVERYONE, spans=[("notes", 0, 0)])
    ] == [f"said in {first}"]


def test_a_slack_channel_has_no_owner_to_size_its_notes_by(
    memories: tuple[str, str],
) -> None:
    database_id = store().query_read(
        select(s.catalog_database.c.id).where(s.catalog_database.c.name == memories[0])
    )[0]["id"]
    _own(database_id, "channel", "u-admin")
    store().query_write(
        s.conversation_upload.update()
        .where(
            s.conversation_upload.c.database_id == database_id,
            s.conversation_upload.c.conversation_id == "channel",
        )
        .values(origin=ConversationOrigin.SLACK.value)
    )

    assert _owners(str(database_id)) == {"notes": OWNER}
