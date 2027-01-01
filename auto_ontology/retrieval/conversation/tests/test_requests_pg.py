# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Whose past requests hold for which database, read from a real store."""

from __future__ import annotations

import logging
import os
import uuid
from collections.abc import Iterator

import pytest
from sqlalchemy import delete, select

from auto_ontology.conversations.semantic.store import fetch_nodes
from auto_ontology.dal import schema as s
from auto_ontology.dal.schema import ConversationOrigin, ConversationUploadStatus
from auto_ontology.dal.session import store
from auto_ontology.dal.uploaded_files import UPLOADS_SCOPE
from auto_ontology.retrieval.conversation.requests import standing_requests

logger = logging.getLogger(__name__)


def _database_id(name: str) -> str | None:
    rows = store().query_read(
        select(s.catalog_database.c.id).where(s.catalog_database.c.name == name)
    )
    return rows[0]["id"] if rows else None


def _remember(database: str, origin: ConversationOrigin, owner: str) -> str:
    """Store one transcript of *owner*'s holding one request, and return the request."""
    if _database_id(database) is None:
        store().query_write(s.catalog_database.insert().values(name=database))
    database_id = _database_id(database)
    conversation_id = f"{origin.value}-{owner}"
    request = f"Leave out ids of 10 or lower ({origin.value} in {database})."
    store().query_write(
        s.conversation_upload.insert().values(
            database_id=database_id,
            conversation_id=conversation_id,
            file_name=f"{conversation_id}.json",
            size_bytes=1,
            status=ConversationUploadStatus.READY.value,
            uploaded_by=owner,
            origin=origin.value,
        )
    )
    store().query_write(
        s.conversation_node.insert().values(
            database_id=database_id,
            conversation_id=conversation_id,
            name="test rows",
            normalized_name="test rows",
            type="Request",
            kinds=["preference"],
            description=request,
            turn_indexes=[0],
        )
    )
    return request


@pytest.fixture
def owner() -> Iterator[str]:
    """A user of this test alone; what it stored is removed afterwards."""
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set")
    try:
        store().query_read("SELECT 1 FROM conversation_node LIMIT 1")
    except Exception as exc:  # noqa: BLE001
        logger.warning("No auto_ontology schema to test against", exc_info=True)
        pytest.skip(f"auto_ontology schema unavailable (alembic upgrade head): {exc}")
    had_uploads = _database_id(UPLOADS_SCOPE) is not None
    user = f"u-{uuid.uuid4().hex[:8]}"
    yield user
    for table in (s.conversation_node, s.conversation_upload):
        store().query_write(
            delete(table).where(table.c.conversation_id.like(f"%-{user}"))
        )
    names = [f"shop-{user}", f"hr-{user}"]
    if not had_uploads:
        names.append(UPLOADS_SCOPE)
    store().query_write(
        delete(s.catalog_database).where(s.catalog_database.c.name.in_(names))
    )


def _said(memory: str | tuple[str, ...] | None, owner: str) -> list[str]:
    return [row["description"] for row in standing_requests(memory, owner=owner)]


def test_a_request_in_an_uploaded_chat_holds_for_no_database(owner: str) -> None:
    hr = f"hr-{owner}"
    request = _remember(UPLOADS_SCOPE, ConversationOrigin.UPLOAD, owner)

    # Beside a chosen database, on its own, and with none chosen.
    assert _said((hr, UPLOADS_SCOPE), owner) == []
    assert _said(UPLOADS_SCOPE, owner) == []
    assert _said(None, owner) == []
    # Search still reads it, as a fact.
    found = fetch_nodes((hr, UPLOADS_SCOPE), owner=owner)
    assert [node["description"] for node in found] == [request]


def test_an_app_chats_request_holds_for_its_own_database(owner: str) -> None:
    shop, hr = f"shop-{owner}", f"hr-{owner}"
    _remember(UPLOADS_SCOPE, ConversationOrigin.UPLOAD, owner)
    request = _remember(shop, ConversationOrigin.APP, owner)

    assert _said((shop, UPLOADS_SCOPE), owner) == [request]
    assert _said((hr, UPLOADS_SCOPE), owner) == []


def test_a_chat_uploaded_under_its_own_database_keeps_its_request(owner: str) -> None:
    """From before uploads shared one memory: it is known what it was about."""
    shop = f"shop-{owner}"
    request = _remember(shop, ConversationOrigin.UPLOAD, owner)

    assert _said((shop, UPLOADS_SCOPE), owner) == [request]
