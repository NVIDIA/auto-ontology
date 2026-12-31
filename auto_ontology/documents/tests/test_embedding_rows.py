# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for :mod:`auto_ontology.documents.embedding_rows`."""

from __future__ import annotations

import pytest

from auto_ontology.catalog.constants import Labels
from auto_ontology.documents.embedding_rows import (
    DocumentEmbeddingRowsOp,
    build_chunk_text,
    cut,
    measure,
)
from auto_ontology.documents.model import Chunk, ChunkKind, Locator


def _tokens(text: str) -> int:
    end, tokens, _ = measure(text, tokens=10**9, max_bytes=10**9)
    assert end == len(text)
    return tokens


def test_the_text_is_title_then_section_then_content() -> None:
    text = build_chunk_text(
        title="Handbook",
        locator=Locator(section_path=("Policy", "Retention")),
        content="Ninety days.",
    )

    assert text == "document: Handbook\nsection: Policy > Retention\n\nNinety days."


def test_a_json_path_stands_in_for_the_section() -> None:
    locator = Locator(section_path=("policy",), json_path="$.policy")

    text = build_chunk_text(title="Config", locator=locator, content="days: 90")

    assert text == "document: Config\npath: $.policy\n\ndays: 90"


def test_a_page_and_slide_number_are_not_in_the_text() -> None:
    first = build_chunk_text(title="T", locator=Locator(slide=1), content="x")
    second = build_chunk_text(title="T", locator=Locator(slide=2), content="x")

    assert first == second


def test_a_long_path_keeps_its_innermost_headings() -> None:
    path = tuple(f"section number {n} of a long document" for n in range(60))

    text = build_chunk_text(title="", locator=Locator(section_path=path), content="x")

    assert text.startswith("section: … > ")
    assert path[-1] in text
    assert path[0] not in text


@pytest.mark.parametrize("text", ["word " * 300, "🙂" * 300, "a" * 3000])
def test_cutting_twice_changes_nothing(text: str) -> None:
    once = cut(text, 40)

    assert once.endswith("…")
    assert _tokens(once) <= 40
    assert cut(once, 40) == once


@pytest.mark.parametrize(
    ("text", "tokens"),
    [
        ("the cat sat", 3),
        ("extraordinary", 3),
        ("2026", 4),
        ("--------", 2),
        ("数据", 4),
        ("", 0),
    ],
)
def test_the_token_estimate(text: str, tokens: int) -> None:
    assert _tokens(text) == tokens


def test_a_row_is_keyed_by_its_chunk_and_scoped_to_its_database(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(Labels, "DOCUMENT", "Document", raising=False)
    chunk = Chunk(4, ChunkKind.SLIDE, "Sales rose.", Locator(slide=2), "hash")
    document = {
        "id": "doc-1",
        "document_key": "key-1",
        "name": "Deck",
        "database_name": "sales",
    }

    [row] = DocumentEmbeddingRowsOp(document)([("chunk-1", chunk)]).to_dict("records")

    assert row["text"] == "document: Deck\n\nSales rose."
    metadata = row["metadata"]
    assert metadata["id"] == "chunk-1"
    assert metadata["label"] == "Document"
    assert metadata["database_name"] == "sales"
    assert metadata["document_key"] == "key-1"
    assert metadata["ordinal"] == 4
    assert metadata["locator"] == {"slide": 2}
