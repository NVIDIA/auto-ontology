# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a parser produces and what the chunker makes of it.

These are the only types that cross between parsing, chunking and storage: a
parser maps its library's own objects into them before returning, so no
library type reaches the rest of the package.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class FileType(StrEnum):
    """The formats an upload may have."""

    DOCX = "docx"
    PPTX = "pptx"
    HTML = "html"
    PDF = "pdf"
    TXT = "txt"
    MD = "md"
    JSON = "json"


class ElementKind(StrEnum):
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    TABLE = "table"
    NOTES = "notes"
    FIGURE = "figure"


class ChunkKind(StrEnum):
    """Stored in ``document_chunk.kind``, which has a check constraint."""

    TEXT = "text"
    TABLE = "table"
    SLIDE = "slide"
    NOTES = "notes"
    FIGURE = "figure"


@dataclass(frozen=True)
class Locator:
    """Where in the source something is. Only what the format has is set.

    ``page`` and ``slide`` are one-based, as a reader counts them.
    """

    page: int | None = None
    slide: int | None = None
    section_path: tuple[str, ...] = ()
    json_path: str | None = None

    def to_json(self) -> dict[str, Any]:
        """The stored form: unset fields are left out."""
        stored: dict[str, Any] = {}
        if self.page is not None:
            stored["page"] = self.page
        if self.slide is not None:
            stored["slide"] = self.slide
        if self.section_path:
            stored["section_path"] = list(self.section_path)
        if self.json_path is not None:
            stored["json_path"] = self.json_path
        return stored

    @classmethod
    def from_json(cls, stored: dict[str, Any]) -> Locator:
        return cls(
            page=stored.get("page"),
            slide=stored.get("slide"),
            section_path=tuple(stored.get("section_path") or ()),
            json_path=stored.get("json_path"),
        )


@dataclass(frozen=True)
class Element:
    """One piece of a document, in reading order.

    *text* is markdown for a table. *level* is a heading's depth, from 1.
    *image* is a figure's encoded raster bytes, until the picture pass reads
    it; *from_image* says the text was read out of a picture. A figure's
    *text* before that pass is its caption or alt text, possibly empty.
    """

    kind: ElementKind
    text: str
    locator: Locator = Locator()
    level: int | None = None
    image: bytes | None = field(default=None, repr=False)
    from_image: bool = False


@dataclass(frozen=True)
class ParsedDocument:
    """A whole file, parsed. ``page_count`` is slides for a deck."""

    file_type: FileType
    elements: tuple[Element, ...]
    parser: str
    parser_version: str
    title: str | None = None
    page_count: int | None = None
    picture_count: int = 0
    pictures_read: int = 0
    pictures_skipped: int = 0


@dataclass(frozen=True)
class Chunk:
    """One citable span, not yet embedded. *ordinal* counts from 0."""

    ordinal: int
    kind: ChunkKind
    content: str
    locator: Locator
    content_hash: str
