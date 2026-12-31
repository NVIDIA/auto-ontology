# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read the pictures inside an Office file.

The file's own text is already parsed, so pictures are an addition: one that
cannot be read is counted as skipped and never fails the document.
"""

from __future__ import annotations

import hashlib
import io
import logging
from collections.abc import Iterator
from dataclasses import replace

from PIL import Image

from auto_ontology.documents import limits
from auto_ontology.documents.errors import ParseFailedError, ParserUnavailableError
from auto_ontology.documents.model import Element, ElementKind, ParsedDocument
from auto_ontology.documents.parsers.nemotron_parse import (
    PageReaderDownError,
    ParseClient,
    fit_image,
    is_blank,
    parsing_available,
    to_markdown,
)

logger = logging.getLogger(__name__)

# Raster formats only. EMF and WMF are drawings Pillow cannot render here, and
# the formats left out (EPS among them) hand the file to an outside program.
_FORMATS = ("PNG", "JPEG", "GIF", "BMP", "TIFF", "WEBP")

# Most pixels a picture may decode to: Pillow's own bomb threshold, at which it
# only warns.
_MAX_PIXELS = 89_478_485

# Once the endpoint itself has failed this often, the other pictures are not
# sent: each would wait through its own retries, and the document's time limit
# would end the parse and lose the text with it.
_MAX_ENDPOINT_FAILURES = 3


def read_pictures(document: ParsedDocument) -> ParsedDocument:
    """*document* with the text of its pictures filled in and their bytes dropped.

    A figure keeps its caption, followed by what was read. The counts cover
    every picture, a repeated one each time it appears; one that came without
    bytes, or is passed over for its size, format or the cap, is counted as
    skipped.
    """
    keys = [
        hashlib.sha256(element.image).hexdigest() if element.image else None
        for element in document.elements
    ]
    pictures = {
        key: element.image
        for key, element in zip(keys, document.elements, strict=True)
        if key is not None and element.image is not None
    }
    texts = _read(pictures) if pictures and parsing_available() else {}
    figures = sum(element.kind is ElementKind.FIGURE for element in document.elements)
    # The parser also counts a picture that left no element, having neither
    # bytes nor a caption.
    count = max(document.picture_count, figures)
    read = sum(key in texts for key in keys)
    return replace(
        document,
        elements=tuple(
            _filled(element, texts.get(key, "") if key else "")
            for key, element in zip(keys, document.elements, strict=True)
        ),
        picture_count=count,
        pictures_read=read,
        pictures_skipped=count - read,
    )


def _filled(element: Element, text: str) -> Element:
    if element.image is None:
        return element
    if not text:
        return replace(element, image=None)
    return replace(
        element,
        image=None,
        text="\n\n".join(filter(None, (element.text, text))),
        from_image=True,
    )


def _read(pictures: dict[str, bytes]) -> dict[str, str]:
    """The text of each picture that could be read, by key."""
    texts: dict[str, str] = {}
    endpoint_failures = 0

    def images() -> Iterator[tuple[str, Image.Image]]:
        sent = 0
        for key, data in pictures.items():
            if (
                sent >= limits.MAX_PICTURES
                or endpoint_failures >= _MAX_ENDPOINT_FAILURES
            ):
                return
            image = _decode(data)
            if image is not None:
                sent += 1
                yield key, image

    try:
        client = ParseClient()
    except ParserUnavailableError as exc:
        logger.warning("Skipped every picture: %s", exc)
        return texts
    with client:
        for key, regions in client.read_all(images()):
            try:
                texts[key] = to_markdown(regions.result())
            except ParseFailedError as exc:
                endpoint_failures += isinstance(exc, PageReaderDownError)
                logger.warning("Skipped a picture: %s", exc)
    return texts


def _decode(data: bytes) -> Image.Image | None:
    """The picture ready to send, or ``None`` if it is not worth sending.

    The size is checked from the header, before any pixel is decoded: a few
    kilobytes can claim to be gigabytes.
    """
    try:
        with Image.open(io.BytesIO(data), formats=_FORMATS) as image:
            if image.width * image.height > _MAX_PIXELS:
                return None
            if min(image.size) < limits.MIN_PICTURE_PIXELS:
                return None
            fitted = fit_image(image)
    except Exception as exc:
        # Pillow raises almost anything on a damaged file, and none of it may
        # cost the document its text.
        logger.info("Skipped a picture that cannot be decoded: %s", exc)
        return None
    return None if is_blank(fitted) else fitted
