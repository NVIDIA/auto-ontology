# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The turns whose vectors a reset keeps, read from the store (#967)."""

from __future__ import annotations

import logging
import os
import uuid
from collections.abc import Iterator

import pytest
from sqlalchemy import delete

from auto_ontology.conversations.ingest import _indexable_turn_ids, ingest_conversation
from auto_ontology.conversations.model import Conversation, Turn
from auto_ontology.dal import schema as s
from auto_ontology.dal.session import store

logger = logging.getLogger(__name__)


@pytest.fixture
def database_name() -> Iterator[str]:
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set")
    try:
        store().query_read("SELECT 1 FROM conversation LIMIT 1")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Schema probe failed", exc_info=True)
        pytest.skip(f"auto_ontology schema unavailable (alembic upgrade head): {exc}")
    name = f"test-indexable-{uuid.uuid4().hex[:8]}"
    yield name
    store().query_write(
        delete(s.catalog_database).where(s.catalog_database.c.name == name)
    )


def _turns(*texts: tuple[str, str]) -> Conversation:
    return Conversation(
        conversation_id="42",
        source="chat",
        turns=tuple(
            Turn(question=q, answer=a, index=i, session_index=0)
            for i, (q, a) in enumerate(texts)
        ),
    )


def test_blank_turns_are_not_kept(database_name: str) -> None:
    """A turn with only whitespace is skipped by the embedder, so not kept."""
    written = ingest_conversation(
        _turns(("q0", "a0"), (" \n\t", ""), ("", "a2")), database_name=database_name
    )

    assert _indexable_turn_ids(database_name, "42") == [
        written["id"][0],
        written["id"][2],
    ]


def test_a_newer_upload_s_turns_are_kept(database_name: str) -> None:
    """An attempt replaced by a longer upload prunes against the newer turns."""
    ingest_conversation(_turns(("q0", "a0")), database_name=database_name)
    newer = ingest_conversation(
        _turns(("q0", "a0"), ("q1", "a1")), database_name=database_name
    )

    assert _indexable_turn_ids(database_name, "42") == list(newer["id"])
    assert _indexable_turn_ids(database_name, "7") == []


def test_non_breaking_space_is_blank(database_name: str) -> None:
    """The embedder strips any Unicode whitespace; the prune agrees with it
    whatever the database's locale thinks of a non-breaking space."""
    written = ingest_conversation(
        _turns(("q0", "a0"), ("\u00a0", "\u2003")), database_name=database_name
    )

    assert _indexable_turn_ids(database_name, "42") == [written["id"][0]]
