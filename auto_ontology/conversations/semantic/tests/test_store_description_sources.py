# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A node's description sources survive the write, and their absence does too.

A recorded-time cutoff reads them back to decide which words a node spanning
it can keep, and tells a node with no description (``[]``) from one built
before sources were recorded (``NULL``): the first is kept by name, the
second dropped whole.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator

import pytest
from sqlalchemy import delete

from auto_ontology.conversations.semantic import pipeline
from auto_ontology.conversations.semantic import store as semantic_store
from auto_ontology.conversations.semantic.extract import (
    DescriptionSource,
    GraphDraft,
    NodeDraft,
)
from auto_ontology.conversations.store import EVERYONE
from auto_ontology.dal import schema as s
from auto_ontology.dal.session import store


@pytest.fixture
def database_name() -> Iterator[str]:
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set")
    try:
        store().query_read("SELECT description_sources FROM conversation_node LIMIT 1")
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"auto_ontology schema unavailable (alembic upgrade head): {exc}")
    name = f"test-sources-{uuid.uuid4().hex[:8]}"
    store().query_write(s.catalog_database.insert().values(name=name))
    yield name
    store().query_write(
        delete(s.catalog_database).where(s.catalog_database.c.name == name)
    )


def _node(name: str, **fields: object) -> dict:
    return {
        "name": name,
        "normalized_name": name,
        "type": "Thing",
        "kinds": ["object"],
        "turn_indexes": [3],
        **fields,
    }


def test_description_sources_are_read_back_as_written(database_name: str) -> None:
    sources = [
        {"text": "Hashed with bcrypt.", "turn_indexes": [3]},
        {"text": "Switched to Argon2.", "turn_indexes": [80]},
    ]
    ids = semantic_store.replace_graph(
        database_name=database_name,
        conversation_id="1",
        nodes=[
            _node(
                "hashing",
                description="Hashed with bcrypt. Switched to Argon2.",
                description_sources=sources,
            ),
            _node("undescribed", description_sources=[]),
            _node("older"),
        ],
        edges=[],
    )

    rows = semantic_store.fetch_nodes(
        database_name, owner=EVERYONE, ids=list(ids.values())
    )
    by_name = {row["name"]: row["description_sources"] for row in rows}
    assert by_name == {"hashing": sources, "undescribed": [], "older": None}


def test_the_pipeline_writes_each_nodes_sources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    written: list[dict] = []
    monkeypatch.setattr(
        semantic_store, "replace_graph", lambda **kw: written.append(kw) or {}
    )
    monkeypatch.setattr(pipeline, "_stale_vectors", lambda **_: ([], []))
    graph = GraphDraft(
        nodes=[
            NodeDraft(
                name="Hashing",
                type="Technology",
                kinds=["object"],
                description="Hashed with bcrypt. Switched to Argon2.",
                description_sources=[
                    DescriptionSource("Hashed with bcrypt.", (3,)),
                    DescriptionSource("Switched to Argon2.", (80,)),
                ],
                turn_indexes={3, 80},
            ),
            NodeDraft(
                name="Undescribed",
                type="Thing",
                kinds=["object"],
                turn_indexes={3},
            ),
        ]
    )

    pipeline._write_graph(
        graph, database_name="beam", conversation_id="1", reset_vectors=False
    )

    assert [node["description_sources"] for node in written[0]["nodes"]] == [
        [
            {"text": "Hashed with bcrypt.", "turn_indexes": [3]},
            {"text": "Switched to Argon2.", "turn_indexes": [80]},
        ],
        [],
    ]


def test_a_build_that_lost_its_claim_writes_no_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import nullcontext

    from auto_ontology.dal.conversation_uploads import BuildSupersededError

    written: list[dict] = []
    monkeypatch.setattr(
        semantic_store, "replace_graph", lambda **kw: written.append(kw) or {}
    )
    monkeypatch.setattr(pipeline, "_stale_vectors", lambda **_: ([], []))
    monkeypatch.setattr(pipeline, "write_transaction", nullcontext)
    graph = GraphDraft(
        nodes=[NodeDraft(name="Hashing", type="Technology", kinds=["object"])]
    )

    with pytest.raises(BuildSupersededError):
        pipeline._write_graph(
            graph,
            database_name="beam",
            conversation_id="1",
            reset_vectors=False,
            still_ours=lambda: False,
        )

    assert written == []
