# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for :mod:`auto_ontology.documents.chunking`."""

from __future__ import annotations

import base64
import hashlib

import pytest

from auto_ontology.documents import limits
from auto_ontology.documents.chunking import TOO_LARGE, chunk_document
from auto_ontology.documents.embedding_rows import (
    MAX_BYTES,
    MAX_TOKENS,
    build_chunk_text,
    measure,
)
from auto_ontology.documents.errors import InvalidFileError
from auto_ontology.documents.model import (
    Chunk,
    ChunkKind,
    Element,
    ElementKind,
    FileType,
    Locator,
    ParsedDocument,
)

TITLE = "Q3 Review"


def _chunks(file_type: FileType, *elements: Element, title: str = TITLE) -> list[Chunk]:
    parsed = ParsedDocument(
        file_type=file_type, elements=elements, parser="fake", parser_version="1"
    )
    return chunk_document(parsed, title=title)


def _heading(text: str, *above: str, **where: object) -> Element:
    """A heading as the parsers place it: its own path ends with itself."""
    if not where:
        where = {"section_path": (*above, " ".join(text.split()))}
    return Element(ElementKind.HEADING, text, Locator(**where), level=len(above) + 1)


def _paragraph(text: str, **where: object) -> Element:
    return Element(ElementKind.PARAGRAPH, text, Locator(**where))


def _assert_fits(chunks: list[Chunk], title: str = TITLE) -> None:
    for chunk in chunks:
        text = build_chunk_text(
            title=title, locator=chunk.locator, content=chunk.content
        )
        end, _, _ = measure(text, tokens=MAX_TOKENS, max_bytes=MAX_BYTES)
        assert end == len(text)
        assert len(text.encode()) <= MAX_BYTES


# ── Boundaries ───────────────────────────────────────────────────────────────


def test_a_pdf_page_is_one_chunk() -> None:
    chunks = _chunks(
        FileType.PDF,
        _heading("Results", page=1),
        _paragraph("Revenue rose.", page=1),
        _paragraph("Costs fell.", page=2),
    )

    assert [c.locator for c in chunks] == [Locator(page=1), Locator(page=2)]
    assert chunks[0].content == "Results\n\nRevenue rose."
    assert [c.ordinal for c in chunks] == [0, 1]


def test_a_slide_keeps_its_table_and_ends_with_its_notes() -> None:
    chunks = _chunks(
        FileType.PPTX,
        Element(ElementKind.NOTES, "Mention the delay.", Locator(slide=1)),
        _paragraph("Sales", slide=1),
        Element(ElementKind.TABLE, "| a |\n|---|\n| 1 |", Locator(slide=1)),
        _paragraph("Next steps", slide=2),
    )

    assert [c.locator.slide for c in chunks] == [1, 2]
    assert chunks[0].kind is ChunkKind.SLIDE
    assert chunks[0].content == (
        "Sales\n\n| a |\n|---|\n| 1 |\n\nSpeaker notes:\nMention the delay."
    )


def test_text_read_from_a_picture_stays_in_its_slide_and_says_so() -> None:
    chunks = _chunks(
        FileType.PPTX,
        _paragraph("Architecture", slide=4),
        Element(ElementKind.FIGURE, "API -> DB", Locator(slide=4), from_image=True),
        Element(ElementKind.FIGURE, "", Locator(slide=4)),
    )

    assert len(chunks) == 1
    assert chunks[0].content == "Architecture\n\n[Read from an image]\nAPI -> DB"


def test_a_heading_section_is_one_chunk_with_its_path() -> None:
    chunks = _chunks(
        FileType.DOCX,
        _paragraph("Preface."),
        _heading("Policy"),
        _heading("Retention", "Policy"),
        _paragraph("Ninety days.", section_path=("Policy", "Retention")),
        _paragraph("Then deleted.", section_path=("Policy", "Retention")),
        _heading("Scope"),
        _paragraph("Everyone.", section_path=("Scope",)),
        _paragraph("A footnote."),
    )

    assert [(c.locator.section_path, c.content) for c in chunks] == [
        ((), "Preface."),
        (("Policy", "Retention"), "Ninety days.\n\nThen deleted."),
        (("Scope",), "Everyone."),
        ((), "A footnote."),
    ]


def test_a_heading_with_nothing_under_it_is_not_lost() -> None:
    chunks = _chunks(FileType.MD, _heading("Draft"), _heading("Closed for good"))

    assert [c.content for c in chunks] == ["Draft", "Closed for good"]


def test_two_sections_of_the_same_name_stay_two() -> None:
    chunks = _chunks(
        FileType.HTML,
        _heading("Notes"),
        _paragraph("First.", section_path=("Notes",)),
        _heading("Notes"),
        _paragraph("Second.", section_path=("Notes",)),
    )

    assert [c.content for c in chunks] == ["First.", "Second."]


def test_a_paragraph_styled_as_a_heading_is_kept_whole_in_the_content() -> None:
    long_heading = ("this is really a paragraph " * 40).strip()

    [chunk] = _chunks(
        FileType.DOCX,
        _heading(long_heading),
        _paragraph("Body.", section_path=(long_heading,)),
    )

    assert chunk.content == f"{long_heading}\n\nBody."
    assert len(chunk.locator.section_path[0]) < 300


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        (ElementKind.TABLE, ChunkKind.TABLE),
        (ElementKind.FIGURE, ChunkKind.FIGURE),
        (ElementKind.PARAGRAPH, ChunkKind.TEXT),
    ],
)
def test_a_section_of_one_kind_has_that_kind(
    kind: ElementKind, expected: ChunkKind
) -> None:
    [chunk] = _chunks(FileType.DOCX, Element(kind, "x"))

    assert chunk.kind is expected


# ── JSON ─────────────────────────────────────────────────────────────────────


def test_a_json_subtree_that_fits_is_one_chunk_naming_its_parts() -> None:
    [chunk] = _chunks(
        FileType.JSON,
        _paragraph("version: 2", json_path="$"),
        _heading("policy", json_path="$.policy"),
        _paragraph("period_days: 90", json_path="$.policy.retention"),
    )

    assert chunk.locator == Locator(json_path="$")
    assert chunk.content == "version: 2\n\n$.policy.retention\nperiod_days: 90"


def test_a_json_chunk_has_the_path_of_the_smallest_subtree_around_it() -> None:
    [chunk] = _chunks(
        FileType.JSON,
        _paragraph("a: 1", json_path='$.x["odd.key"][0]'),
        _paragraph("b: 2", json_path='$.x["odd.key"][1].deep'),
    )

    assert chunk.locator.json_path == '$.x["odd.key"]'


def test_a_large_json_document_splits_at_its_children() -> None:
    big = "word " * 3000
    chunks = _chunks(
        FileType.JSON,
        _paragraph("version: 2", json_path="$"),
        _paragraph(big, json_path="$.first"),
        _paragraph("a: 1", json_path="$.second.a"),
        _paragraph("b: 1", json_path="$.second.b"),
    )

    paths = [c.locator.json_path for c in chunks]
    assert paths[0] == "$"
    assert paths[-1] == "$.second"
    assert set(paths[1:-1]) == {"$.first"}
    _assert_fits(chunks)


def _small_objects(names: list[str]) -> list[Element]:
    return [_paragraph(f"label: text of {n}", json_path=f"$.{n}") for n in names]


def test_small_json_siblings_share_chunks_under_their_parent() -> None:
    names = [f"key{i}" for i in range(2500)]
    chunks = _chunks(FileType.JSON, *_small_objects(names))
    assert len(chunks) < 250
    assert {c.locator.json_path for c in chunks if c.content.count("$.") > 1} == {"$"}
    found = [line for c in chunks for line in c.content.split("\n") if line[:2] == "$."]
    alone = [c.locator.json_path for c in chunks if c.locator.json_path != "$"]
    assert sorted(found + alone) == sorted(f"$.{name}" for name in names)


def test_a_new_json_key_leaves_the_chunks_after_it_alone() -> None:
    names = [f"key{i}" for i in range(2500)]
    before = {c.content_hash for c in _chunks(FileType.JSON, *_small_objects(names))}
    names.insert(3, "added")
    after = {c.content_hash for c in _chunks(FileType.JSON, *_small_objects(names))}
    assert len(after - before) <= 2


def test_a_large_json_child_between_small_ones_keeps_its_own_path() -> None:
    names = [f"key{i}" for i in range(300)]
    small = _small_objects(names)
    big = _paragraph("word " * 900, json_path="$.big")
    chunks = _chunks(FileType.JSON, *small[:150], big, *small[150:])
    [own] = [c for c in chunks if "word word" in c.content]
    assert own.locator.json_path == "$.big"
    assert "key" not in own.content


def test_an_unknown_path_spelling_is_kept_as_it_is() -> None:
    [chunk] = _chunks(FileType.JSON, _paragraph("a: 1", json_path="$/a/b"))

    assert chunk.locator.json_path == "$/a/b"


# ── Size ─────────────────────────────────────────────────────────────────────


def test_a_table_too_large_splits_by_rows_and_repeats_its_header() -> None:
    header = "| id | name |\n|----|------|"
    rows = [f"| {n} | customer number {n} |" for n in range(1000)]

    chunks = _chunks(
        FileType.PDF,
        Element(ElementKind.TABLE, "\n".join([header, *rows]), Locator(page=3)),
    )

    assert len(chunks) > 1
    assert all(c.content.startswith(header + "\n") for c in chunks)
    assert all(c.kind is ChunkKind.TABLE for c in chunks)
    split = [row for c in chunks for row in c.content.split("\n")[2:]]
    assert split == rows
    _assert_fits(chunks)


@pytest.mark.parametrize(
    "text",
    [
        "One short sentence. " * 2000,
        "a" * 50_000,
        "🙂" * 10_000,
        "数据" * 10_000,
        "7" * 20_000,
        "x\n" * 20_000,
    ],
    ids=["prose", "one-word", "emoji", "cjk", "digits", "lines"],
)
@pytest.mark.parametrize("title", [TITLE, "🙂" * 500, ""])
def test_no_chunk_is_larger_than_the_embedder_takes(text: str, title: str) -> None:
    chunks = _chunks(
        FileType.DOCX,
        _paragraph(text, section_path=("🙂" * 500, "deep " * 200)),
        title=title,
    )

    assert len(chunks) > 1
    _assert_fits(chunks, title)


def test_splitting_loses_no_words() -> None:
    words = [f"word{n}" for n in range(8000)]

    chunks = _chunks(FileType.TXT, _paragraph(" ".join(words)))

    assert " ".join(c.content for c in chunks).split() == words


def test_a_header_row_wider_than_half_a_chunk_is_not_repeated() -> None:
    wide = "| " + " | ".join(f"column {n}" for n in range(600)) + " |"
    table = f"{wide}\n|---|\n| 1 |\n| 2 |"

    chunks = _chunks(FileType.DOCX, Element(ElementKind.TABLE, table))

    assert "column 0 " in chunks[0].content
    assert all("column 0 " not in c.content for c in chunks[1:])
    _assert_fits(chunks)


def test_too_many_chunks_fails_the_document(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(limits, "MAX_CHUNKS", 2)
    pages = [_paragraph("text", page=n) for n in (1, 2, 3)]

    assert len(_chunks(FileType.PDF, *pages[:2])) == 2
    with pytest.raises(InvalidFileError) as error:
        _chunks(FileType.PDF, *pages)
    assert str(error.value) == TOO_LARGE


# ── Content ──────────────────────────────────────────────────────────────────


def test_the_hash_is_of_the_text_rebuilt_from_what_is_stored() -> None:
    chunks = _chunks(
        FileType.DOCX, _paragraph("Body. " * 3000, section_path=("Deep " * 100,))
    )

    for chunk in chunks:
        text = build_chunk_text(
            title=TITLE,
            locator=Locator.from_json(chunk.locator.to_json()),
            content=chunk.content,
        )
        assert chunk.content_hash == hashlib.sha256(text.encode()).hexdigest()


def test_inserting_a_slide_changes_no_other_hash() -> None:
    before = _chunks(
        FileType.PPTX, _paragraph("One", slide=1), _paragraph("Two", slide=2)
    )
    after = _chunks(
        FileType.PPTX,
        _paragraph("New", slide=1),
        _paragraph("One", slide=2),
        _paragraph("Two", slide=3),
    )

    assert [c.content_hash for c in after[1:]] == [c.content_hash for c in before]


def test_an_inline_image_is_dropped() -> None:
    payload = base64.b64encode(b"\x89PNG" * 5000).decode()

    [chunk] = _chunks(
        FileType.MD, _paragraph(f"See ![x](data:image/png;base64,{payload}) here.")
    )

    assert chunk.content == "See ![x]([image]) here."


def test_text_that_postgres_refuses_is_repaired() -> None:
    [chunk] = _chunks(
        FileType.JSON, _paragraph("a\x00b \ud800 c\r\nd", json_path="$.k\ud800")
    )

    assert chunk.content == "ab ? c\nd"
    assert chunk.locator.json_path == "$.k?"


def test_a_document_without_text_has_no_chunks() -> None:
    assert _chunks(FileType.TXT, _paragraph("  \n ")) == []
    assert _chunks(FileType.JSON) == []
