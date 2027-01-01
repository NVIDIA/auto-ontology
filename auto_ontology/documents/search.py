# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Vector search over the chunks of the uploaded documents.

A vector is only a pointer to a chunk row. The two stores share no
transaction, so there are vectors whose chunk is gone and vectors of an update
that has not taken over yet. Which documents are ready, and what a chunk says,
is therefore always read from the rows.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from auto_ontology.catalog.constants import Labels
from auto_ontology.dal import documents as dal
from auto_ontology.dal.schema import DocumentStatus
from auto_ontology.documents.evidence import chunk_label
from auto_ontology.utils.retriever import embed_query
from auto_ontology.vdb import DOCUMENT_VDB_COLLECTION, shared_vdb

__all__ = [
    "DocumentAnswer",
    "DocumentHit",
    "has_ready_documents",
    "ready_document_names",
    "retrieve_documents",
    "search_documents",
]

#: How much further to look when dropped hits left the result short.
_WIDEN = 4


@dataclass(frozen=True)
class DocumentHit:
    """One chunk that matched.

    ``document_key``, ``ordinal`` and ``content_hash`` are what an evidence
    reference to it is made of. ``score`` is cosine similarity, higher is nearer.
    """

    document_id: str
    document_key: str
    name: str
    file_name: str
    ordinal: int
    label: str
    locator: dict[str, Any]
    content: str
    content_hash: str
    score: float


@dataclass(frozen=True)
class DocumentAnswer:
    """What the documents hold on a query, as chat asks for it.

    ``note`` is prose about the passages as a whole. Nothing writes it yet: it is
    where a graph built from the documents will say what it knows, so that chat
    makes the same call before and after there is one.
    """

    passages: list[DocumentHit] = field(default_factory=list)
    note: str = ""


def retrieve_documents(query: str, k: int = 8) -> DocumentAnswer:
    """The passages nearest *query*, for the chat agent."""
    return DocumentAnswer(passages=search_documents(query, k))


def has_ready_documents() -> bool:
    """Whether there is any document to search."""
    return bool(_ready_documents())


def ready_document_names() -> list[str]:
    """The file names of the documents that can be searched, in order."""
    return sorted(
        (str(row["file_name"]) for row in _ready_documents().values()),
        key=str.casefold,
    )


def search_documents(query: str, k: int = 10) -> list[DocumentHit]:
    """The *k* chunks of the ready documents nearest *query*.

    Nearest first, and fewer than *k* only when the documents hold fewer. A
    blank query, or no ready document, gives an empty list.
    """
    stripped = query.strip()
    if not stripped or k <= 0:
        return []
    ready = _ready_documents()
    if not ready:
        return []
    vector = embed_query(stripped)
    if vector is None:
        return []

    store = shared_vdb(DOCUMENT_VDB_COLLECTION)
    wanted = k
    while True:
        # Measured within the ready documents rather than filtered afterwards:
        # the index would hand over only its nearest few candidates, and updates
        # still being embedded could take all of them.
        nearest = store.retrieval_within(
            vector,
            {
                (document["database_name"], document_id)
                for document_id, document in ready.items()
            },
            field="document_id",
            label=Labels.DOCUMENT,
            top_k=wanted,
        )
        hits = _read_hits(nearest, ready)
        # Checked before any result is believed. An update that took over since
        # *ready* was read, which embedding the query leaves seconds for, took
        # the old version's chunks and vectors with it. Nothing in the hits
        # shows that: they can be complete, or even k, without that document.
        latest = _ready_documents()
        if not ready.keys() <= latest.keys():
            ready = latest
            continue
        if len(hits) >= k or len(nearest) < wanted:
            return hits[:k]
        # Vectors with no chunk took some of the places.
        wanted *= _WIDEN


def _ready_documents() -> dict[str, dict[str, Any]]:
    return {
        str(row["id"]): row
        for row in dal.list_documents()
        if row["status"] == DocumentStatus.READY.value
    }


def _read_hits(
    nearest: list[dict[str, Any]], ready: dict[str, dict[str, Any]]
) -> list[DocumentHit]:
    """The vector hits whose chunk still exists in a *ready* document, in order."""
    distances: dict[str, float] = {}
    for hit in nearest:
        # Nearest first, so a chunk with two vectors keeps the closer one.
        distances.setdefault(str(hit["metadata"].get("id")), float(hit["_distance"]))

    hits = []
    for chunk in dal.get_chunks_by_ids(list(distances)):
        document = ready.get(str(chunk["document_id"]))
        if document is None:
            continue
        hits.append(
            DocumentHit(
                document_id=str(document["id"]),
                document_key=str(document["document_key"]),
                name=document["name"],
                file_name=document["file_name"],
                ordinal=chunk["ordinal"],
                label=chunk_label(document["file_name"], chunk),
                locator=chunk["locator"],
                content=chunk["content"],
                content_hash=chunk["content_hash"],
                score=1.0 - distances[str(chunk["id"])],
            )
        )
    return hits
