# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opening a pdf with pdfium.

Apart from the parser, whose imports take seconds: the page count is checked
while the uploader waits. pdfium is C++ reading a stranger's file, so nothing
here belongs outside :mod:`auto_ontology.documents.sandbox`'s child process.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c

from auto_ontology.documents.errors import InvalidFileError

__all__ = ["count_pages", "open_pdf"]


@contextmanager
def open_pdf(path: Path) -> Iterator[pdfium.PdfDocument]:
    try:
        document = pdfium.PdfDocument(path)
    except pdfium.PdfiumError as exc:
        if exc.err_code == pdfium_c.FPDF_ERR_PASSWORD:
            raise InvalidFileError(
                "This pdf is password-protected. Upload a copy without a password."
            ) from exc
        raise InvalidFileError("This pdf is damaged and cannot be opened.") from exc
    try:
        # One that opens without a password but restricts printing or copying
        # is read like any other: whoever uploads it can already read it.
        yield document
    finally:
        document.close()


def count_pages(path: Path) -> int:
    """How many pages the pdf at *path* has, without reading any of them."""
    with open_pdf(path) as document:
        return len(document)
