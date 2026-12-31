# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""pdf: pdfium draws each page and Nemotron Parse reads the drawing.

When Nemotron Parse stops answering, the pages it has not read are taken from
the text stored in the pdf itself. That keeps the words but not the layout:
tables become lines, headings are not told apart, and text inside pictures is
missing. A wrong setting is not covered up this way; it fails the document.
A page on which the reader finds nothing gets its stored text too, if it has any.

A page that cannot be read fails the document. The pages are all there is, so
one left out would be missing without anyone being told. A scanned page has no
stored text, so it still needs Nemotron Parse.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from collections.abc import Iterator
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image

from auto_ontology.documents import limits
from auto_ontology.documents.errors import InvalidFileError, ParseFailedError
from auto_ontology.documents.model import (
    Element,
    ElementKind,
    FileType,
    Locator,
    ParsedDocument,
)
from auto_ontology.documents.parsers.nemotron_parse import (
    MAX_IMAGE_SIZE,
    PARSER_NAME,
    NoAnswerError,
    ParseClient,
    fit_image,
    is_blank_page,
    parse_model,
    to_elements,
)
from auto_ontology.documents.parsers.pdf_file import open_pdf

logger = logging.getLogger(__name__)

#: Stored as the parser when any page came from the pdf's stored text.
STORED_TEXT_PARSER = "pdf-stored-text"

# How pdfium marks a hyphen that splits a word over two lines.
_SPLIT_WORD = re.compile(r"[\x02\ufffe](?:\r\n|\r|\n)?")
# A bullet from Word, whose Symbol font has it at a private code point.
_WORD_BULLET = "\uf0b7"
# A font that does not say which letters it draws yields characters like these.
# Above this share of a page, its stored text is not worth keeping.
_UNREADABLE_CATEGORIES = ("Cc", "Cn", "Co")
_MAX_UNREADABLE = 0.3


class PdfParser:
    """Reads a pdf page by page through the configured page reader."""

    def __init__(self, file_type: FileType) -> None:
        self._file_type = file_type

    def parse(self, path: Path) -> ParsedDocument:
        elements: list[Element] = []
        parser, parser_version = PARSER_NAME, parse_model()
        with ParseClient() as client, open_pdf(path) as document:
            page_count = len(document)
            if page_count > limits.MAX_PDF_PAGES:
                raise InvalidFileError(
                    f"This pdf has {page_count} pages; the limit is "
                    f"{limits.MAX_PDF_PAGES}. Split the file."
                )
            # Without this the values typed into a form are not drawn.
            document.init_forms()
            for number, regions in client.read_all(_page_images(document)):
                try:
                    locator = Locator(page=number)
                    found = to_elements(regions.result(), locator)
                    if not found and (text := _page_text(document, number - 1)):
                        logger.warning(
                            "The page reader found nothing on page %d; "
                            "using its stored text",
                            number,
                        )
                        found = [Element(ElementKind.PARAGRAPH, text, locator)]
                        parser, parser_version = STORED_TEXT_PARSER, "1"
                    elements += found
                except NoAnswerError as exc:
                    logger.warning(
                        "Reading the stored text from page %d on: %s", number, exc
                    )
                    elements += _stored_text(document, number, exc)
                    parser, parser_version = STORED_TEXT_PARSER, "1"
                    break
                except ParseFailedError as exc:
                    raise ParseFailedError(
                        f"Page {number} could not be read. {exc}"
                    ) from exc
                except pdfium.PdfiumError as exc:
                    raise InvalidFileError(
                        f"Page {number} of this pdf is damaged and cannot be read."
                    ) from exc
        if not elements:
            raise ParseFailedError(
                "No text was found in this pdf. Its pages are blank, or have "
                "nothing on them that can be read."
            )
        return ParsedDocument(
            file_type=self._file_type,
            elements=tuple(elements),
            parser=parser,
            parser_version=parser_version,
            title=next(
                (
                    element.text
                    for element in elements
                    if element.kind is ElementKind.HEADING
                    and element.level == 1
                    and element.locator.page == 1
                ),
                None,
            ),
            page_count=page_count,
        )


def _page_images(document: pdfium.PdfDocument) -> Iterator[tuple[int, Image.Image]]:
    """Each page that has something on it, drawn, with its number from 1.

    Runs only on the caller's thread: pdfium is not thread-safe.
    """
    for index in range(len(document)):
        try:
            page = document[index]
            try:
                image = _draw(page)
                blank = is_blank_page(image) and not _has_text(page)
            finally:
                page.close()
        except pdfium.PdfiumError as exc:
            raise InvalidFileError(
                f"Page {index + 1} of this pdf is damaged and cannot be drawn."
            ) from exc
        if not blank:
            yield index + 1, image


def _stored_text(
    document: pdfium.PdfDocument, first: int, cause: NoAnswerError
) -> Iterator[Element]:
    """The text stored in each page from number *first* on, one element a page.

    A page that shows something but has no usable text raises
    :class:`ParseFailedError`: only the page reader could read it.
    """
    for number in range(first, len(document) + 1):
        try:
            text = _page_text(document, number - 1)
            if text is None:
                page = document[number - 1]
                try:
                    blank = is_blank_page(_draw(page)) and not _has_text(page)
                finally:
                    page.close()
                if blank:
                    continue
        except pdfium.PdfiumError as exc:
            raise InvalidFileError(
                f"Page {number} of this pdf is damaged and cannot be read."
            ) from exc
        if text is None:
            raise ParseFailedError(
                f"Page {number} could not be read. It has no text of its own, as "
                f"a scanned page does, so it needs the page reader. {cause}"
            ) from cause
        yield Element(ElementKind.PARAGRAPH, text, Locator(page=number))


def _page_text(document: pdfium.PdfDocument, index: int) -> str | None:
    """What the page says, with the values typed into a form, if it is readable."""
    if document.formenv:
        # Form values are annotations, which only count as text once they are
        # merged into the page and it is loaded again.
        page = document[index]
        try:
            page.flatten()
        finally:
            page.close()
    page = document[index]
    try:
        text = _text(page)
    finally:
        page.close()
    text = _SPLIT_WORD.sub("", text).replace(_WORD_BULLET, "•").strip()
    shown = [character for character in text if not character.isspace()]
    unreadable = sum(
        unicodedata.category(character) in _UNREADABLE_CATEGORIES for character in shown
    )
    if not shown or unreadable > _MAX_UNREADABLE * len(shown):
        return None
    return text


def _draw(page: pdfium.PdfPage) -> Image.Image:
    """The page as large as the reader takes it, whatever size it claims to be."""
    width, height = page.get_size()
    if width <= 0 or height <= 0:
        raise pdfium.PdfiumError("The page has no size.")
    # pdfium rounds each side up, so aim just under the limit.
    scale = min(
        (limit - 0.5) / side
        for limit, side in zip(MAX_IMAGE_SIZE, (width, height), strict=True)
    )
    bitmap = page.render(scale=scale)
    try:
        return fit_image(bitmap.to_pil())
    finally:
        bitmap.close()


def _has_text(page: pdfium.PdfPage) -> bool:
    return bool(_text(page).strip())


def _text(page: pdfium.PdfPage) -> str:
    text_page = page.get_textpage()
    try:
        return text_page.get_text_range()
    finally:
        text_page.close()
