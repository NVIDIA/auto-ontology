# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Word, PowerPoint and HTML files, read by Docling.

Mapped from Docling's document model rather than its markdown export, which
leaves out speaker notes. What an author hid stays out: hidden slides, shapes
and text, and reviewers' comments.
"""

from __future__ import annotations

import base64
import logging
from collections.abc import Iterator
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from typing import Any

from docling.backend.mspowerpoint_backend import MsPowerpointDocumentBackend
from docling.datamodel.backend_options import (
    HTMLBackendOptions,
    MsPowerpointBackendOptions,
    MsWordBackendOptions,
)
from docling.datamodel.base_models import (
    ConversionStatus,
    DocumentStream,
    InputFormat,
)
from docling.document_converter import (
    DocumentConverter,
    HTMLFormatOption,
    PowerpointFormatOption,
    WordFormatOption,
)
from docling_core.types.doc.document import (
    ContentLayer,
    DoclingDocument,
    InlineGroup,
    ListItem,
    NodeItem,
    PictureItem,
    RichTableCell,
    SectionHeaderItem,
    TableData,
    TableItem,
    TextItem,
    TitleItem,
)
from docling_core.types.doc.labels import DocItemLabel, GroupLabel
from PIL import Image

from auto_ontology.documents.errors import InvalidFileError, ParseFailedError
from auto_ontology.documents.model import (
    Element,
    ElementKind,
    FileType,
    Locator,
    ParsedDocument,
)
from auto_ontology.documents.parsers.text import SectionStack, markdown_table

__all__ = ["DoclingParser"]

logger = logging.getLogger(__name__)


class _DeckBackend(MsPowerpointDocumentBackend):
    """Skips a picture over Pillow's pixel limit, which fails the whole deck."""

    def _handle_pictures(
        self,
        shape: Any,
        parent_slide: NodeItem,
        slide_ind: int,
        doc: DoclingDocument,
        slide_size: Any,
        fill_rid: str | None = None,
    ) -> None:
        try:
            super()._handle_pictures(
                shape, parent_slide, slide_ind, doc, slide_size, fill_rid
            )
        except Image.DecompressionBombError:
            logger.warning("Skipped an oversized picture on slide %d", slide_ind + 1)
            # Its place, without an image, so that it is counted as skipped.
            doc.add_picture(parent=parent_slide)


# The fetch options are off by default too; spelled out because opening a URL
# or a path named in an uploaded file must never come from a changed default.
_NO_FETCH = {"enable_remote_fetch": False, "enable_local_fetch": False}

_FORMATS = {
    FileType.DOCX: (
        InputFormat.DOCX,
        WordFormatOption(backend_options=MsWordBackendOptions(**_NO_FETCH)),
    ),
    FileType.PPTX: (
        InputFormat.PPTX,
        PowerpointFormatOption(
            backend=_DeckBackend,
            backend_options=MsPowerpointBackendOptions(**_NO_FETCH),
        ),
    ),
    FileType.HTML: (
        InputFormat.HTML,
        HTMLFormatOption(
            backend_options=HTMLBackendOptions(
                **_NO_FETCH,
                fetch_images=False,
                # On, everything above the first heading counts as page chrome.
                infer_furniture=False,
            )
        ),
    ),
}

_BOM = b"\xef\xbb\xbf"


class DoclingParser:
    """Reads docx, pptx and html. Office pictures come out as FIGURE elements."""

    def __init__(self, file_type: FileType) -> None:
        self._file_type = file_type

    def parse(self, path: Path) -> ParsedDocument:
        raw = path.read_bytes()
        if self._file_type is FileType.HTML:
            raw = _as_utf8(raw)
        try:
            return self._read(raw)
        except ParseFailedError:
            raise
        except Exception as exc:
            logger.exception("Docling could not read a %s file", self._file_type)
            raise self._failed() from exc

    def _read(self, raw: bytes) -> ParsedDocument:
        input_format, option = _FORMATS[self._file_type]
        converter = DocumentConverter(
            allowed_formats=[input_format], format_options={input_format: option}
        )
        # A fixed name: Docling reads the format from it, and an upload waits
        # under a name of ours.
        stream = DocumentStream(name=f"document.{self._file_type}", stream=BytesIO(raw))
        result = converter.convert(stream, raises_on_error=False)
        if result.status is not ConversionStatus.SUCCESS:
            logger.warning(
                "Docling failed on a %s file: %s", self._file_type, result.errors
            )
            raise self._failed()
        reader = _Reader(result.document)
        elements = tuple(reader.elements())
        is_deck = self._file_type is FileType.PPTX
        return ParsedDocument(
            file_type=self._file_type,
            elements=elements,
            parser="docling",
            parser_version=version("docling-slim"),
            title=reader.title,
            page_count=len(result.document.pages) if is_deck else None,
            picture_count=reader.pictures,
            pictures_skipped=reader.pictures
            - sum(element.image is not None for element in elements),
        )

    def _failed(self) -> ParseFailedError:
        return ParseFailedError(
            f"The file could not be read as {self._file_type}. It may be damaged."
        )


def _as_utf8(raw: bytes) -> bytes:
    """*raw* marked as the UTF-8 it is, over any other charset it declares."""
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise InvalidFileError("The file is not UTF-8 text.") from exc
    return _BOM + raw.removeprefix(_BOM)


class _Reader:
    """Walks one :class:`DoclingDocument` in reading order."""

    def __init__(self, document: DoclingDocument) -> None:
        self._document = document
        self._sections = SectionStack()
        self._slide: int | None = None
        #: Read with their picture, wherever in the tree they sit.
        self._captions = {
            caption.cref
            for picture in document.pictures
            for caption in picture.captions
        }
        self.pictures = 0
        self.title = next(
            (t.text for t in document.texts if isinstance(t, TitleItem) and t.text),
            None,
        )

    def elements(self) -> Iterator[Element]:
        for node in self._children(self._document.body):
            if getattr(node, "label", None) is GroupLabel.CHAPTER:
                yield from self._read_slide(node)
            else:
                yield from self._read(node)
        # Word keeps these apart from the text, so they follow it.
        self._sections = SectionStack()
        for text in self._document.texts:
            if (
                text.label is DocItemLabel.FOOTNOTE
                and text.content_layer is ContentLayer.FURNITURE
            ):
                yield from self._text(ElementKind.PARAGRAPH, text.text)

    def _read_slide(self, slide: NodeItem) -> Iterator[Element]:
        # Hidden, its notes with it.
        self._slide = (self._slide or 0) + 1
        if slide.content_layer is not ContentLayer.BODY:
            return
        # The whole slide is under its title, also what is drawn above it.
        self._sections = SectionStack()
        children = list(self._children(slide))
        title = next((c for c in children if isinstance(c, TitleItem) and c.text), None)
        if title is not None:
            self._sections.enter(0, title.text)
        for child in children:
            if child.content_layer is ContentLayer.NOTES:
                yield from self._text(ElementKind.NOTES, child.text)
            else:
                yield from self._read(child)

    def _children(self, node: NodeItem) -> Iterator[NodeItem]:
        for ref in node.children:
            yield ref.resolve(self._document)

    def _read(self, node: NodeItem) -> Iterator[Element]:
        if node.content_layer is not ContentLayer.BODY:
            return
        if isinstance(node, TableItem):
            yield from self._table(node.data)
            for cell in node.data.table_cells:
                if isinstance(cell, RichTableCell):
                    yield from self._pictures_in(cell.ref.resolve(self._document))
            return
        if isinstance(node, PictureItem):
            yield from self._picture(node)
        elif isinstance(node, InlineGroup):
            yield from self._text(ElementKind.PARAGRAPH, self._inline(node))
            yield from self._pictures_in(node)
            return
        elif isinstance(node, TitleItem | SectionHeaderItem):
            yield from self._heading(node)
        elif isinstance(node, ListItem):
            yield from self._list_item(node)
            return
        elif isinstance(node, TextItem) and node.self_ref not in self._captions:
            yield from self._text(ElementKind.PARAGRAPH, _marked(node))
        for child in self._children(node):
            yield from self._read(child)

    def _locator(self) -> Locator:
        return Locator(slide=self._slide, section_path=self._sections.path)

    def _text(self, kind: ElementKind, text: str) -> Iterator[Element]:
        if text.strip():
            yield Element(kind, text.strip(), self._locator())

    def _heading(self, node: TitleItem | SectionHeaderItem) -> Iterator[Element]:
        text = " ".join(node.text.split())
        if not text:
            return
        if self._slide is not None:
            level = 1 if isinstance(node, TitleItem) else 2
            yield Element(ElementKind.HEADING, text, self._locator(), level=level)
            return
        yield self._sections.enter(
            0 if isinstance(node, TitleItem) else node.level, text
        )

    def _list_item(self, item: ListItem) -> Iterator[Element]:
        children = list(self._children(item))
        text = item.text
        inline = None
        # An item with formatting inside keeps its text one level down.
        if not text and children and isinstance(children[0], InlineGroup):
            inline = children.pop(0)
            text = self._inline(inline)
        if text.strip():
            marker = item.marker if item.enumerated and item.marker else "-"
            yield from self._text(ElementKind.PARAGRAPH, f"{marker} {text.strip()}")
        if inline is not None:
            yield from self._pictures_in(inline)
        for child in children:
            yield from self._read(child)

    def _picture(self, picture: PictureItem) -> Iterator[Element]:
        caption = picture.caption_text(self._document).strip()
        chart = picture.meta and picture.meta.tabular_chart
        if chart:
            # A native chart carries its numbers, which say more than a drawing.
            yield from self._text(ElementKind.PARAGRAPH, caption)
            yield from self._table(chart.chart_data)
            return
        self.pictures += 1
        image = _image_bytes(picture)
        if caption or image:
            yield Element(ElementKind.FIGURE, caption, self._locator(), image=image)

    def _pictures_in(self, node: NodeItem) -> Iterator[Element]:
        if isinstance(node, PictureItem):
            yield from self._picture(node)
            return
        for child in self._children(node):
            yield from self._pictures_in(child)

    def _table(self, data: TableData) -> Iterator[Element]:
        # The grid repeats a merged cell in every place it covers, so each row
        # reads on its own.
        rows = [[self._cell(cell) for cell in row] for row in data.grid]
        if any(text for row in rows for text in row):
            yield from self._text(ElementKind.TABLE, markdown_table(rows))

    def _cell(self, cell: object) -> str:
        if isinstance(cell, RichTableCell):
            # Its own text leaves out a table nested in it.
            return self._plain(cell.ref.resolve(self._document))
        return cell.text.strip()

    def _plain(self, node: NodeItem) -> str:
        if isinstance(node, PictureItem):
            return ""
        if isinstance(node, InlineGroup):
            return self._inline(node).strip()
        parts = [node.text] if isinstance(node, TextItem) else []
        if isinstance(node, TableItem):
            parts += [self._cell(cell) for cell in node.data.table_cells]
        else:
            parts += [self._plain(child) for child in self._children(node)]
        return " ".join(part.strip() for part in parts if part.strip())

    def _inline(self, group: InlineGroup) -> str:
        """One paragraph that Docling split where its formatting changes."""
        return "".join(
            child.text
            for child in self._children(group)
            if isinstance(child, TextItem) and child.content_layer is ContentLayer.BODY
        )


def _marked(text: TextItem) -> str:
    if text.label is DocItemLabel.CHECKBOX_SELECTED:
        return f"[x] {text.text}"
    if text.label is DocItemLabel.CHECKBOX_UNSELECTED:
        return f"[ ] {text.text}"
    return text.text


def _image_bytes(picture: PictureItem) -> bytes | None:
    """The picture's own bytes, which Docling holds as a data URI."""
    if picture.image is None:
        return None
    header, _, data = str(picture.image.uri).partition(",")
    if not header.startswith("data:image/") or not header.endswith(";base64"):
        return None
    return base64.b64decode(data)
