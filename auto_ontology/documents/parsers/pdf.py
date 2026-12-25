# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""pdf: pdfium draws each page and Nemotron Parse reads the drawing.

A page that cannot be read fails the document. The pages are all there is, so
one left out would be missing without anyone being told.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from PIL import Image

from auto_ontology.documents.errors import InvalidFileError, ParseFailedError
from auto_ontology.documents.limits import max_pdf_pages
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
    ParseClient,
    fit_image,
    is_blank,
    parse_model,
    to_elements,
)

_NO_SECURITY_HANDLER = -1


@contextmanager
def _open(path: Path) -> Iterator[pdfium.PdfDocument]:
    try:
        document = pdfium.PdfDocument(path)
    except pdfium.PdfiumError as exc:
        if exc.err_code == pdfium_c.FPDF_ERR_PASSWORD:
            raise InvalidFileError(
                "This pdf is password-protected. Upload a copy without a password."
            ) from exc
        raise InvalidFileError("This pdf is damaged and cannot be opened.") from exc
    try:
        # Also set on a file that opens without a password but restricts what
        # may be done with it, copying its text included.
        if pdfium_c.FPDF_GetSecurityHandlerRevision(document) != _NO_SECURITY_HANDLER:
            raise InvalidFileError(
                "This pdf is encrypted. Upload a copy without protection."
            )
        yield document
    finally:
        document.close()


def count_pages(path: Path) -> int:
    """How many pages the pdf at *path* has, without reading any of them."""
    with _open(path) as document:
        return len(document)


class PdfParser:
    """Reads a pdf page by page through the configured page reader."""

    def __init__(self, file_type: FileType) -> None:
        self._file_type = file_type

    def parse(self, path: Path) -> ParsedDocument:
        elements: list[Element] = []
        with ParseClient() as client, _open(path) as document:
            page_count = len(document)
            if page_count > max_pdf_pages():
                raise InvalidFileError(
                    f"This pdf has {page_count} pages; the limit is "
                    f"{max_pdf_pages()}. Split the file."
                )
            # Without this the values typed into a form are not drawn.
            document.init_forms()
            for number, regions in client.read_all(_page_images(document)):
                try:
                    elements += to_elements(regions.result(), Locator(page=number))
                except ParseFailedError as exc:
                    raise ParseFailedError(
                        f"Page {number} could not be read. {exc}"
                    ) from exc
        if not elements:
            raise ParseFailedError(
                "No text was found in this pdf. Its pages are blank, or have "
                "nothing on them that can be read."
            )
        return ParsedDocument(
            file_type=self._file_type,
            elements=tuple(elements),
            parser=PARSER_NAME,
            parser_version=parse_model(),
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
                blank = is_blank(image) and not _has_text(page)
            finally:
                page.close()
        except pdfium.PdfiumError as exc:
            raise InvalidFileError(
                f"Page {index + 1} of this pdf is damaged and cannot be drawn."
            ) from exc
        if not blank:
            yield index + 1, image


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
    text_page = page.get_textpage()
    try:
        return bool(text_page.get_text_range().strip())
    finally:
        text_page.close()
