# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The picture pass over an Office file, with a fake page reader."""

from __future__ import annotations

import io
import struct
import zlib
from collections.abc import Callable
from dataclasses import replace

import httpx
import pytest
from PIL import Image

from auto_ontology.documents import pictures
from auto_ontology.documents.model import (
    Element,
    ElementKind,
    FileType,
    Locator,
    ParsedDocument,
)
from auto_ontology.documents.parsers import nemotron_parse
from auto_ontology.documents.pictures import read_pictures

Install = Callable[[Callable[[httpx.Request], httpx.Response]], None]


@pytest.fixture
def reader(monkeypatch: pytest.MonkeyPatch) -> Install:
    monkeypatch.setenv("PARSE_ENDPOINT", "https://ai.api.nvidia.com/v1/x/parse")
    monkeypatch.setenv("PARSE_MODEL", "nvidia/nemotron-3.5-parse")
    monkeypatch.setenv("PARSE_API_KEY", "nvapi-test")
    monkeypatch.setenv("PARSE_MAX_CONCURRENCY", "1")
    monkeypatch.setattr(nemotron_parse, "_BACKOFF_SECONDS", 0.001)

    def install(handler: Callable[[httpx.Request], httpx.Response]) -> None:
        transport = httpx.MockTransport(handler)
        monkeypatch.setattr(
            pictures, "ParseClient", lambda: nemotron_parse.ParseClient(transport)
        )

    return install


def _picture(ink: int = 50, size: tuple[int, int] = (200, 200)) -> bytes:
    """A picture that is not blank; another *ink* makes another picture."""
    image = Image.new("RGB", size, "white")
    image.paste("black", (0, 0, ink, 50))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _bomb(width: int, height: int) -> bytes:
    """A tiny PNG whose header claims *width* by *height* pixels."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(kind + data)
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(b""))
        + chunk(b"IEND", b"")
    )


def _deck(*images: bytes | None, caption: str = "") -> ParsedDocument:
    return ParsedDocument(
        file_type=FileType.PPTX,
        elements=(
            Element(ElementKind.PARAGRAPH, "Intro", Locator(slide=1)),
            *(
                Element(ElementKind.FIGURE, caption, Locator(slide=n), image=image)
                for n, image in enumerate(images, 1)
            ),
        ),
        parser="docling",
        parser_version="1",
    )


def _answer(content: str) -> httpx.Response:
    return httpx.Response(200, json={"content": content, "finish_reason": "stop"})


def _counts(document: ParsedDocument) -> tuple[int, int, int]:
    return (document.picture_count, document.pictures_read, document.pictures_skipped)


def test_the_text_goes_where_the_picture_is(reader: Install) -> None:
    reader(lambda _: _answer("<x_0><y_0>Step 1<x_1><y_1><class_Text>"))

    document = read_pictures(_deck(_picture(), caption="Our process"))

    assert document.elements == (
        Element(ElementKind.PARAGRAPH, "Intro", Locator(slide=1)),
        Element(
            ElementKind.FIGURE,
            "Our process\n\nStep 1",
            Locator(slide=1),
            from_image=True,
        ),
    )
    assert _counts(document) == (1, 1, 0)


def test_a_repeated_picture_is_sent_once(reader: Install) -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _answer("logo")

    reader(handler)
    document = read_pictures(_deck(_picture(), _picture(), _picture()))

    assert calls == 1
    assert [element.text for element in document.elements[1:]] == ["logo"] * 3
    assert _counts(document) == (3, 3, 0)


@pytest.mark.parametrize(
    "data",
    [
        _picture(size=(400, 60)),
        b"\x01\x00\x00\x00 not a raster image",
        _picture()[:60],
    ],
    ids=["icon", "vector", "truncated"],
)
def test_a_picture_not_worth_sending_is_skipped(reader: Install, data: bytes) -> None:
    reader(lambda _: pytest.fail("the picture was sent"))

    document = read_pictures(_deck(data, caption="Figure 1"))

    assert _counts(document) == (1, 0, 1)
    figure = document.elements[1]
    assert (figure.text, figure.image, figure.from_image) == ("Figure 1", None, False)


# Pillow itself refuses only the first: up to twice its limit it just warns.
@pytest.mark.parametrize("size", [(20_000, 20_000), (10_000, 9_000)])
def test_a_bomb_is_skipped_before_it_is_decoded(
    reader: Install, monkeypatch: pytest.MonkeyPatch, size: tuple[int, int]
) -> None:
    reader(lambda _: pytest.fail("the picture was sent"))
    monkeypatch.setattr(
        pictures, "fit_image", lambda _: pytest.fail("the picture was decoded")
    )

    assert _counts(read_pictures(_deck(_bomb(*size)))) == (1, 0, 1)


def test_pictures_over_the_cap_are_skipped(
    reader: Install, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DOCUMENTS_MAX_PICTURES", "2")
    reader(lambda _: _answer("text"))

    document = read_pictures(_deck(*(_picture(ink) for ink in (40, 50, 60, 70))))

    assert _counts(document) == (4, 2, 2)


@pytest.mark.parametrize("counted", [0, 4])
def test_a_picture_without_bytes_is_counted_as_skipped(
    reader: Install, counted: int
) -> None:
    """Also one the parser counted that left no element: 4 pictures, 3 figures."""
    reader(lambda _: _answer("text"))
    deck = _deck(_picture(), None, b"", caption="Figure")

    document = read_pictures(replace(deck, picture_count=counted))

    count = max(counted, 3)
    assert _counts(document) == (count, 1, count - 1)
    assert all(element.image is None for element in document.elements)


def test_a_failed_picture_does_not_fail_the_document(reader: Install) -> None:
    answers = iter([httpx.Response(422), _answer("second")])
    reader(lambda _: next(answers))

    document = read_pictures(_deck(_picture(40), _picture(50)))

    assert [element.text for element in document.elements] == ["Intro", "", "second"]
    assert _counts(document) == (2, 1, 1)


def test_an_answer_that_cannot_be_decoded_does_not_fail_the_document(
    reader: Install,
) -> None:
    reader(
        lambda _: httpx.Response(
            200,
            headers={"Content-Encoding": "gzip"},
            stream=httpx.ByteStream(b"not gzip"),
        )
    )

    document = read_pictures(_deck(_picture()))

    assert document.elements[0].text == "Intro"
    assert _counts(document) == (1, 0, 1)


def test_an_invalid_address_does_not_fail_the_document(
    reader: Install, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PARSE_ENDPOINT", "http://host:port/v1")
    reader(lambda _: pytest.fail("the picture was sent"))

    document = read_pictures(_deck(_picture()))

    assert document.elements[0].text == "Intro"
    assert _counts(document) == (1, 0, 1)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("PARSE_ENDPOINT", "http://parse..internal/v1"),
        ("PARSE_ENDPOINT", f"http://{'a' * 64}.internal/v1"),
        ("PARSE_API_KEY", "nvapi-t\u00e9st"),
        ("PARSE_TIMEOUT_SECONDS", "2m"),
        ("PARSE_MAX_CONCURRENCY", "many"),
        ("HTTPS_PROXY", "unknown://proxy"),
    ],
    ids=["empty label", "long label", "key", "timeout", "concurrency", "proxy"],
)
def test_a_setting_that_cannot_be_used_does_not_fail_the_document(
    reader: Install, monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    # The real transport: the setting is rejected before anything is sent.
    monkeypatch.setenv(name, value)

    document = read_pictures(_deck(_picture()))

    assert document.elements[0].text == "Intro"
    assert _counts(document) == (1, 0, 1)


def test_a_dead_endpoint_is_not_asked_for_every_picture(reader: Install) -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(401)

    reader(handler)
    document = read_pictures(_deck(*(_picture(ink) for ink in range(40, 60))))

    assert calls == 3
    assert _counts(document) == (20, 0, 20)


def test_without_a_page_reader_the_text_is_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in ("PARSE_ENDPOINT", "PARSE_API_KEY", "DEFAULT_MODELS_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)

    document = read_pictures(_deck(_picture()))

    assert document.elements[0].text == "Intro"
    assert document.elements[1].image is None
    assert _counts(document) == (1, 0, 1)
