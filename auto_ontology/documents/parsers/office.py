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
from collections.abc import Iterator, Sequence
from copy import deepcopy
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from typing import Any

from bs4 import Tag
from docling.backend.html_backend import HTMLDocumentBackend
from docling.backend.mspowerpoint_backend import MsPowerpointDocumentBackend
from docling.backend.msword_backend import MsWordDocumentBackend
from docling.backend.utils.charts import (
    build_chart_grid,
    chart_points_to_list,
    max_chart_data_rows,
)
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
    RefItem,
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


_CHART = "{http://schemas.openxmlformats.org/drawingml/2006/chart}"
_XY_PLOTS = (f"{_CHART}scatterChart", f"{_CHART}bubbleChart")


def _with_points(table: TableData | None, plots: Sequence[Any]) -> TableData | None:
    """*table*, of a chart's other plots, beside the points of its XY *plots*.

    Docling leaves out the X values in a deck, and in a Word file gives every
    series those of the first. Here an ``x`` column holds for the series after
    it, up to the next one.
    """
    columns = []
    if table is not None:
        texts = [[cell.text for cell in row] for row in table.grid]
        columns = [(head, list(rest)) for head, *rest in zip(*texts, strict=True)]
    series = [ser for plot in plots for ser in plot.iterfind(f"{_CHART}ser")]
    max_rows = max_chart_data_rows(len(columns) + 3 * len(series))
    shared: list[str] | None = None
    for ser in series:
        name = ser.findtext(f"{_CHART}tx//{_CHART}v") or ""
        x = _chart_values(ser, "xVal", max_rows)
        if x != shared:
            columns.append(("x", x))
            shared = x
        columns.append((name, _chart_values(ser, "yVal", max_rows)))
        if sizes := _chart_values(ser, "bubbleSize", max_rows):
            columns.append((f"{name} size".strip(), sizes))
    return build_chart_grid([], columns)


def _chart_values(series: Any, source: str, max_rows: int) -> list[str]:
    points: dict[int, str] = {}
    for point in series.iterfind(f"{_CHART}{source}//{_CHART}pt"):
        index = point.get("idx", "")
        if index.isdecimal():
            text = point.findtext(f"{_CHART}v") or ""
            points[int(index)] = MsWordDocumentBackend._chart_cell_text(text)
    return chart_points_to_list(points, max_rows)


class _WordBackend(MsWordDocumentBackend):
    """Keeps the X values of every series in a scatter or bubble chart."""

    def _chart_to_table_data(self, chart_root: Any) -> TableData | None:
        plots = list(chart_root.iter(*_XY_PLOTS))
        if not plots:
            return super()._chart_to_table_data(chart_root)
        others = deepcopy(chart_root)
        for plot in list(others.iter(*_XY_PLOTS)):
            plot.getparent().remove(plot)
        return _with_points(super()._chart_to_table_data(others), plots)


class _PageBackend(HTMLDocumentBackend):
    """Keeps an image's alt text also when it has a caption, which replaces it."""

    def _emit_image(self, img_tag: Tag, doc: DoclingDocument) -> RefItem | None:
        ref = super()._emit_image(img_tag, doc)
        alt = self._clean_unicode(" ".join(str(img_tag.get("alt") or "").split()))
        if ref is None or not alt:
            return ref
        picture = ref.resolve(doc)
        if alt not in " ".join(picture.caption_text(doc).split()):
            text = doc.add_text(
                label=DocItemLabel.CAPTION,
                text=alt,
                content_layer=self.content_layer,
                parent=picture,
            )
            picture.captions.append(text.get_ref())
        return ref


class _DeckBackend(MsPowerpointDocumentBackend):
    """Keeps a scatter chart's X values, and the place of a picture it cannot load.

    Docling drops a picture that is linked or damaged without a trace, and fails
    the whole deck on one over Pillow's pixel limit.
    """

    def _chart_to_table_data(self, chart: Any, plots: list[Any]) -> TableData | None:
        points = [plot for plot in plots if plot.tag in _XY_PLOTS]
        if not points:
            return super()._chart_to_table_data(chart, plots)
        others = [plot for plot in plots if plot.tag not in _XY_PLOTS]
        return _with_points(super()._chart_to_table_data(chart, others), points)

    def _handle_pictures(
        self,
        shape: Any,
        parent_slide: NodeItem,
        slide_ind: int,
        doc: DoclingDocument,
        slide_size: Any,
        fill_rid: str | None = None,
    ) -> None:
        before = len(parent_slide.children)
        try:
            super()._handle_pictures(
                shape, parent_slide, slide_ind, doc, slide_size, fill_rid
            )
        except Image.DecompressionBombError:
            logger.warning("Skipped an oversized picture on slide %d", slide_ind + 1)
        # Without an image, so that it is counted as skipped. A video is not
        # counted, with or without the picture that stands for it.
        if len(parent_slide.children) == before and self._media_of(shape) is None:
            doc.add_picture(parent=parent_slide)


# The fetch options are off by default too; spelled out because opening a URL
# or a path named in an uploaded file must never come from a changed default.
_NO_FETCH = {"enable_remote_fetch": False, "enable_local_fetch": False}

_FORMATS = {
    FileType.DOCX: (
        InputFormat.DOCX,
        WordFormatOption(
            backend=_WordBackend, backend_options=MsWordBackendOptions(**_NO_FETCH)
        ),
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
            backend=_PageBackend,
            backend_options=HTMLBackendOptions(
                **_NO_FETCH,
                fetch_images=False,
                # On, everything above the first heading counts as page chrome.
                infer_furniture=False,
            ),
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
        captions = (ref.resolve(self._document).text for ref in picture.captions)
        caption = "\n".join(text.strip() for text in captions if text.strip())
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
