# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A Slack channel's transcript is read by the channel's readers alone.

Not by whoever chose the channel, not by a reader once they are no longer
one, and by nobody while learning from Slack is off. Read beside another
memory, both are named as a read across memories names them. Needs a migrated
database and skips without one.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator

import pytest
from sqlalchemy import delete, select

from auto_ontology.conversations import store as store_mod
from auto_ontology.conversations.store import (
    fetch_turns,
    owned_transcripts,
    transcript_id,
    turn_count,
)
from auto_ontology.dal import schema as s
from auto_ontology.dal import slack as slack_dal
from auto_ontology.dal.schema import ConversationOrigin, ConversationUploadStatus
from auto_ontology.dal.session import store

CHOOSER = "u-chooser"
MEMBER = "u-member"


def _database(name: str) -> str:
    store().query_write(s.catalog_database.insert().values(name=name))
    return str(
        store().query_read(
            select(s.catalog_database.c.id).where(s.catalog_database.c.name == name)
        )[0]["id"]
    )


def _transcript(
    database_id: str, conversation_id: str, *, origin: str, owner: str
) -> None:
    store().query_write(
        s.conversation_upload.insert().values(
            database_id=database_id,
            conversation_id=conversation_id,
            file_name=f"{conversation_id}.json",
            size_bytes=1,
            status=ConversationUploadStatus.READY.value,
            uploaded_by=owner,
            origin=origin,
        )
    )
    store().query_write(
        s.conversation.insert().values(
            database_id=database_id,
            conversation_id=conversation_id,
            source="chat",
            turn_index=0,
            session_index=1,
            question="q",
            answer=f"said in {conversation_id}",
        )
    )


@pytest.fixture
def slack(monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, str]]:
    """A Slack memory holding one channel, chosen by CHOOSER, read by MEMBER.

    Learning from Slack is on, as it must be for anyone to read it.
    """
    monkeypatch.setattr(store_mod, "is_memory_source_enabled", lambda _key: True)
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set")
    try:
        store().query_read("SELECT 1 FROM slack_channel_reader LIMIT 1")
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"auto_ontology schema unavailable (alembic upgrade head): {exc}")
    suffix = uuid.uuid4().hex[:8]
    memory, other = f"test-slack-{suffix}", f"test-sales-{suffix}"
    team = f"T{suffix}"
    memory_id = _database(memory)
    other_id = _database(other)
    connection = slack_dal.add_connection(
        name=f"test-slack-{suffix}",
        team_id=team,
        team_name="NVIDIA",
        bot_user_id="UBOT",
        workspace_url="https://nvidia.slack.com/",
        created_by=CHOOSER,
    )
    channel = slack_dal.add_channel(
        connection_id=connection["id"],
        channel_id="C1",
        channel_name="general",
        is_private=False,
        database_id=memory_id,
        created_by=CHOOSER,
    )
    slack_dal.set_channel_readers(str(channel["id"]), [MEMBER])
    conversation = f"slack:{team}:C1"
    _transcript(
        memory_id, conversation, origin=ConversationOrigin.SLACK.value, owner=CHOOSER
    )
    _transcript(other_id, "notes", origin=ConversationOrigin.UPLOAD.value, owner=MEMBER)
    yield {
        "memory": memory,
        "other": other,
        "conversation": conversation,
        "channel": str(channel["id"]),
    }
    store().query_write(
        delete(s.slack_connection).where(s.slack_connection.c.id == connection["id"])
    )
    store().query_write(
        delete(s.catalog_database).where(s.catalog_database.c.name.in_([memory, other]))
    )


def test_a_channel_is_read_by_its_members_not_by_who_chose_it(
    slack: dict[str, str],
) -> None:
    memory, conversation = slack["memory"], slack["conversation"]
    span = [(conversation, 0, 0)]

    assert [row["answer"] for row in fetch_turns(memory, owner=MEMBER, spans=span)] == [
        f"said in {conversation}"
    ]
    assert fetch_turns(memory, owner=CHOOSER, spans=span) == []
    assert owned_transcripts(MEMBER, memory) == {(memory, conversation)}
    assert owned_transcripts(CHOOSER, memory) == set()
    assert turn_count(memory, owner="u-stranger") == 0


def test_a_member_who_left_reads_the_channel_no_more(slack: dict[str, str]) -> None:
    slack_dal.set_channel_readers(slack["channel"], [])

    assert turn_count(slack["memory"], owner=MEMBER) == 0


def test_nobody_reads_slack_while_learning_from_it_is_off(
    slack: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(store_mod, "is_memory_source_enabled", lambda _key: False)
    memory, other = slack["memory"], slack["other"]

    # Whatever is searched: every memory (no database chosen), or Slack's by name.
    assert owned_transcripts(MEMBER, None) >= {(other, "notes")}
    assert (memory, slack["conversation"]) not in owned_transcripts(MEMBER, None)
    assert turn_count(memory, owner=MEMBER) == 0
    assert owned_transcripts(MEMBER, (other, memory)) == {(other, "notes")}


def test_a_chosen_database_and_the_slack_memory_are_read_together(
    slack: dict[str, str],
) -> None:
    memory, other = slack["memory"], slack["other"]
    scope = (other, memory)

    rows = fetch_turns(scope, owner=MEMBER)

    assert sorted(row["conversation_id"] for row in rows) == sorted(
        [transcript_id(other, "notes"), transcript_id(memory, slack["conversation"])]
    )
    assert owned_transcripts(MEMBER, scope) == {
        (other, "notes"),
        (memory, slack["conversation"]),
    }
    assert [row["conversation_id"] for row in fetch_turns((other,), owner=MEMBER)] == [
        transcript_id(other, "notes")
    ]
