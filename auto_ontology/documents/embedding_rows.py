# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Turn a document's chunks into embedding-ready rows.

The counterpart of :mod:`auto_ontology.conversations.embedding_rows` for
uploaded files, with the same warning: :func:`build_chunk_text` is the text
that is embedded and searched, so it is part of the retrieval contract, and
its hash is what decides whether a chunk's vector can be reused. Changing it
means re-embedding every document. That needs no file: the chunk's content and
locator are in Postgres.

What fits in one embedding request is decided here too, since the header this
module adds counts against it.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from auto_ontology.catalog.constants import Labels
from auto_ontology.documents.model import Chunk, Locator
from auto_ontology.utils.embedding_rows import build_embed_row

__all__ = [
    "MAX_BYTES",
    "MAX_TOKENS",
    "DocumentEmbeddingRowsOp",
    "build_chunk_text",
    "cut",
    "measure",
]

#: Most a chunk's whole text may be, header included. About one dense page.
MAX_TOKENS = 2048
#: The same in UTF-8 bytes. The endpoint limits bytes as well, and this backs
#: up the estimate below: a token is at least one byte, so a text this size is
#: at most 8000 tokens whatever the real tokenizer does with it.
MAX_BYTES = 8000

_TITLE_TOKENS = 64
_PATH_TOKENS = 160

# Written to count high rather than exactly. The model's own tokenizer would
# have to be downloaded, and it changes with EMBED_MODEL, which is a setting. A
# word costs one token per five letters, a digit one, a repeated symbol (a
# table's rule) one per four. A single space is part of the word after it.
_TOKEN = re.compile(
    r"(?P<space> (?![ \t\n\r\f\v]))"
    r"|[A-Za-z]{1,5}|[0-9]|[ \t\n\r\f\v]{1,4}"
    r"|(?P<symbol>[!-/:-@\[-`{-~])(?P=symbol){0,3}"
    r"|(?P<other>[^\x00-\x7f])|.",
    re.DOTALL,
)


def measure(
    text: str, *, tokens: int, max_bytes: int, start: int = 0
) -> tuple[int, int, int]:
    """How much of *text* from *start* fits: ``(end, tokens used, bytes used)``.

    Stops at the first thing that does not fit, so asking whether a very long
    text fits costs no more than reading one chunk of it.
    """
    used = used_bytes = 0
    end = start
    for match in _TOKEN.finditer(text, start):
        size = match.end() - match.start()
        cost = 1
        if match["space"]:
            cost = 0
        elif match["other"]:
            size = len(match["other"].encode("utf-8", "replace"))
            cost = max(1, size - 1)
        if used + cost > tokens or used_bytes + size > max_bytes:
            break
        used += cost
        used_bytes += size
        end = match.end()
    return end, used, used_bytes


def cut(text: str, tokens: int) -> str:
    """*text* on one line, shortened to *tokens*. Cutting twice changes nothing."""
    line = " ".join(text.split())
    end, _, _ = measure(line, tokens=tokens, max_bytes=MAX_BYTES)
    if end == len(line):
        return line
    # Two fewer: what the ellipsis costs.
    end, _, _ = measure(line, tokens=tokens - 2, max_bytes=MAX_BYTES)
    return line[:end].rstrip() + "…"


def _section(path: Sequence[str]) -> str:
    """The heading path, losing its outermost headings when it is too long."""
    kept = list(path)
    text = " > ".join(kept)
    while len(kept) > 1 and cut(text, _PATH_TOKENS) != text:
        kept.pop(0)
        text = "… > " + " > ".join(kept)
    return cut(text, _PATH_TOKENS)


def build_chunk_text(*, title: str, locator: Locator, content: str) -> str:
    """Build the embedding text for one chunk: title, section path, content.

    The page and slide number are left out on purpose. Inserting a slide moves
    every slide after it, and with the number in the text each of those would
    look changed: re-embedded, and its citations reported as out of date.

    The title and path are capped, because a heading can be a whole paragraph
    that someone styled as one, and it would push the content out.
    """
    header = []
    if name := cut(title, _TITLE_TOKENS):
        header.append(f"document: {name}")
    if locator.json_path:
        header.append(f"path: {cut(locator.json_path, _PATH_TOKENS)}")
    elif locator.section_path:
        header.append(f"section: {_section(locator.section_path)}")
    return "\n".join([*header, "", content.strip()]).strip()


class DocumentEmbeddingRowsOp:
    """Build an embedding-ready DataFrame from a document's chunks.

    Takes the ``(id, chunk)`` pairs that were stored. Output columns: ``text,
    path, page_number, metadata``, the shape
    :class:`~auto_ontology.utils.embedding_rows.CatalogEmbeddingRowsOp`
    produces, so both feed the same embed and VDB write path.
    """

    def __init__(self, document: Mapping[str, Any]) -> None:
        self._document = document

    def __call__(self, chunks: Sequence[tuple[str, Chunk]]) -> pd.DataFrame:
        return pd.DataFrame(
            [self._row(chunk_id, chunk) for chunk_id, chunk in chunks],
            columns=["text", "path", "page_number", "metadata"],
        )

    def _row(self, chunk_id: str, chunk: Chunk) -> dict[str, Any]:
        document = self._document
        return build_embed_row(
            text=build_chunk_text(
                title=document["name"], locator=chunk.locator, content=chunk.content
            ),
            node_id=chunk_id,
            label=Labels.DOCUMENT,
            name=f"{document['name']}#{chunk.ordinal}",
            # No schema tier above a document; the field stays for the shared
            # row shape.
            schema_name="",
            database_name=document["database_name"],
            extra={
                "document_id": str(document["id"]),
                "document_key": str(document["document_key"]),
                "ordinal": chunk.ordinal,
                "kind": chunk.kind.value,
                "locator": chunk.locator.to_json(),
            },
        )
