# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The pdf parser, over files built here and a fake page reader."""

from __future__ import annotations

import hashlib
import io
from collections.abc import Callable
from pathlib import Path

import httpx
import pypdfium2.raw as pdfium_c
import pytest
from PIL import Image, ImageOps

from auto_ontology.documents import limits
from auto_ontology.documents.errors import (
    InvalidFileError,
    ParseFailedError,
    ParserUnavailableError,
)
from auto_ontology.documents.model import FileType
from auto_ontology.documents.parsers import create_parser, nemotron_parse, pdf
from auto_ontology.documents.parsers.pdf import PdfParser
from auto_ontology.documents.parsers.pdf_file import count_pages, open_pdf

Handler = Callable[[httpx.Request], httpx.Response]

_PADDING = bytes.fromhex(
    "28BF4E5E4E758A4164004E56FFFA01082E2E00B6D0683E802F0CA9FE6453697A"
)
_FILE_ID = b"0123456789abcdef"


def _rc4(key: bytes, data: bytes) -> bytes:
    state = list(range(256))
    j = 0
    for i in range(256):
        j = (j + state[i] + key[i % len(key)]) % 256
        state[i], state[j] = state[j], state[i]
    out = bytearray()
    i = j = 0
    for byte in data:
        i = (i + 1) % 256
        j = (j + state[i]) % 256
        state[i], state[j] = state[j], state[i]
        out.append(byte ^ state[(state[i] + state[j]) % 256])
    return bytes(out)


def _encryption(user_password: bytes) -> tuple[bytes, bytes]:
    """The oldest standard scheme (RC4, 40 bits): its dictionary and file key."""
    owner_key = hashlib.md5((b"owner" + _PADDING)[:32]).digest()[:5]
    user = (user_password + _PADDING)[:32]
    owner_entry = _rc4(owner_key, user)
    permissions = (-4).to_bytes(4, "little", signed=True)
    key = hashlib.md5(user + owner_entry + permissions + _FILE_ID).digest()[:5]
    entries = b"<< /Filter /Standard /V 1 /R 2 /P -4 /O <%s> /U <%s> >>" % (
        owner_entry.hex().encode(),
        _rc4(key, _PADDING).hex().encode(),
    )
    return entries, key


def _pdf(
    path: Path,
    pages: list[str],
    *,
    size: tuple[int, int] = (612, 792),
    user_password: bytes | None = None,
    form_value: str | None = None,
) -> Path:
    """A pdf with one line of text per page; an empty string is a blank page.

    *form_value* is typed into a form field on the first page.
    """
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Count %d /Kids [%s] >>"
        % (len(pages), b" ".join(b"%d 0 R" % (4 + 2 * i) for i in range(len(pages)))),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for index, text in enumerate(pages):
        stream = b"BT /F1 24 Tf 20 20 Td (%s) Tj ET" % text.encode() if text else b""
        if user_password is not None:
            _, key = _encryption(user_password)
            number = (5 + 2 * index).to_bytes(3, "little") + b"\0\0"
            stream = _rc4(hashlib.md5(key + number).digest()[:10], stream)
        objects += [
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %d %d] /Contents %d 0 R "
            b"/Resources << /Font << /F1 3 0 R >> >> >>" % (*size, 5 + 2 * index),
            b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream),
        ]
    if form_value is not None:
        field = b"%d 0 R" % (len(objects) + 1)
        objects[0] = (
            b"<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [%s] "
            b"/DR << /Font << /F1 3 0 R >> >> >> >>" % field
        )
        objects[3] = objects[3][:-2] + b"/Annots [%s] >>" % field
        objects.append(
            b"<< /Type /Annot /Subtype /Widget /FT /Tx /T (name) /F 4 "
            b"/DA (/F1 24 Tf 0 g) /Rect [20 100 400 140] /P 4 0 R /V (%s) >>"
            % form_value.encode()
        )
    trailer = b""
    if user_password is not None:
        objects.append(_encryption(user_password)[0])
        file_id = _FILE_ID.hex().encode()
        trailer = b"/Encrypt %d 0 R /ID [<%s> <%s>]" % (len(objects), file_id, file_id)

    out = io.BytesIO(b"%PDF-1.4\n")
    out.seek(0, io.SEEK_END)
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(out.tell())
        out.write(b"%d 0 obj\n%s\nendobj\n" % (number, body))
    start = out.tell()
    out.write(b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1))
    out.writelines(b"%010d 00000 n \n" % offset for offset in offsets)
    out.write(
        b"trailer\n<< /Size %d /Root 1 0 R %s >>\nstartxref\n%d\n%%%%EOF\n"
        % (len(objects) + 1, trailer, start)
    )
    path.write_bytes(out.getvalue())
    return path


def _sent_image(request: httpx.Request) -> Image.Image:
    start = request.content.index(b"\x89PNG")
    end = request.content.index(b"IEND", start) + 8
    return Image.open(io.BytesIO(request.content[start:end]))


@pytest.fixture
def reader(monkeypatch: pytest.MonkeyPatch) -> Callable[[Handler], None]:
    """Answer the parser's requests with a function instead of a server."""
    monkeypatch.setenv("PARSE_ENDPOINT", "https://ai.api.nvidia.com/v1/x/parse")
    monkeypatch.setenv("PARSE_MODEL", "nvidia/nemotron-3.5-parse")
    monkeypatch.setenv("PARSE_API_KEY", "nvapi-test")
    monkeypatch.setattr(nemotron_parse, "_BACKOFF_SECONDS", 0.001)

    def install(handler: Handler) -> None:
        transport = httpx.MockTransport(handler)
        monkeypatch.setattr(
            pdf, "ParseClient", lambda: nemotron_parse.ParseClient(transport)
        )

    return install


def _answer(content: str) -> httpx.Response:
    return httpx.Response(200, json={"content": content, "finish_reason": "stop"})


def test_each_page_is_sent_once_and_blank_ones_are_not(
    tmp_path: Path, reader: Callable[[Handler], None]
) -> None:
    sizes = []

    def handler(request: httpx.Request) -> httpx.Response:
        sizes.append(_sent_image(request).size)
        return _answer("<x_0.1><y_0.1>Annual report<x_0.2><y_0.2><class_Title>")

    reader(handler)
    path = _pdf(tmp_path / "a.pdf", ["one", "", "three"])

    parsed = PdfParser(FileType.PDF).parse(path)

    assert [element.locator.page for element in parsed.elements] == [1, 3]
    assert len(sizes) == 2
    assert all(1580 <= w <= 1664 and 2040 <= h <= 2048 for w, h in sizes)
    assert parsed.page_count == 3
    assert parsed.title == "Annual report"
    assert (parsed.parser, parsed.parser_version) == (
        "nemotron-parse",
        "nvidia/nemotron-3.5-parse",
    )


@pytest.mark.parametrize("size", [(14000, 7000), (30, 14000), (72, 72)])
def test_a_page_of_any_size_is_drawn_within_the_limit(
    tmp_path: Path, reader: Callable[[Handler], None], size: tuple[int, int]
) -> None:
    sizes = []

    def handler(request: httpx.Request) -> httpx.Response:
        sizes.append(_sent_image(request).size)
        return _answer("text")

    reader(handler)
    PdfParser(FileType.PDF).parse(_pdf(tmp_path / "a.pdf", ["text"], size=size))

    ((width, height),) = sizes
    assert width <= 1664 and height <= 2048


def test_a_page_with_only_a_picture_is_sent(
    tmp_path: Path, reader: Callable[[Handler], None]
) -> None:
    reader(lambda _: _answer("scanned words"))
    scan = Image.new("RGB", (600, 800), "white")
    scan.paste("black", (100, 100, 300, 120))
    path = tmp_path / "scan.pdf"
    scan.save(path)

    (element,) = PdfParser(FileType.PDF).parse(path).elements
    assert element.text == "scanned words"


def test_a_scanned_page_with_only_marks_at_its_edges_is_not_sent(
    tmp_path: Path, reader: Callable[[Handler], None]
) -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return _answer("scanned words")

    reader(handler)
    pages = [Image.new("RGB", (600, 800), "white") for _ in range(2)]
    for page in pages:
        page.paste("black", (0, 790, 600, 800))
    pages[1].paste("black", (100, 100, 300, 120))
    path = tmp_path / "scan.pdf"
    pages[0].save(path, save_all=True, append_images=pages[1:])

    (element,) = PdfParser(FileType.PDF).parse(path).elements
    assert element.locator.page == 2
    assert len(calls) == 1


def test_a_value_typed_into_a_form_is_drawn(
    tmp_path: Path, reader: Callable[[Handler], None]
) -> None:
    ink = []

    def handler(request: httpx.Request) -> httpx.Response:
        ink.append(ImageOps.invert(_sent_image(request).convert("L")).getbbox())
        return _answer("text")

    reader(handler)
    for value in ("Jane", "Jane Q. Public"):
        path = _pdf(tmp_path / "form.pdf", [""], form_value=value)
        PdfParser(FileType.PDF).parse(path)

    short, long = ink
    assert short is not None and long is not None
    assert long[2] - long[0] > short[2] - short[0]


def test_a_page_that_fails_fails_the_document_by_name(
    tmp_path: Path,
    reader: Callable[[Handler], None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(nemotron_parse, "_MAX_CONCURRENCY", 1)
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _answer("fine") if calls == 1 else httpx.Response(422)

    reader(handler)
    path = _pdf(tmp_path / "a.pdf", ["one", "two", "three", "four"])

    with pytest.raises(ParseFailedError, match="Page 2 could not be read"):
        PdfParser(FileType.PDF).parse(path)
    assert calls == 2


def test_a_page_that_is_always_cut_off_fails_the_document_by_name(
    tmp_path: Path, reader: Callable[[Handler], None]
) -> None:
    cut_off = {"content": "- - -", "finish_reason": "length"}
    reader(lambda _: httpx.Response(200, json=cut_off))
    with pytest.raises(ParseFailedError, match="Page 1 could not be read.*too much"):
        PdfParser(FileType.PDF).parse(_pdf(tmp_path / "a.pdf", ["one"]))


def test_pages_the_reader_does_not_answer_for_come_from_the_stored_text(
    tmp_path: Path,
    reader: Callable[[Handler], None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(nemotron_parse, "_MAX_CONCURRENCY", 1)
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls > 1:
            raise httpx.ReadTimeout("silent", request=request)
        return _answer("read by the reader")

    reader(handler)
    path = _pdf(tmp_path / "a.pdf", ["one", "two", "", "four"])

    parsed = PdfParser(FileType.PDF).parse(path)

    assert [(e.locator.page, e.text) for e in parsed.elements] == [
        (1, "read by the reader"),
        (2, "two"),
        (4, "four"),
    ]
    assert parsed.parser == pdf.STORED_TEXT_PARSER
    assert parsed.page_count == 4
    # Page 2 twice; the pages after it are not sent.
    assert calls == 3


def test_the_stored_text_has_the_values_typed_into_a_form(
    tmp_path: Path, reader: Callable[[Handler], None]
) -> None:
    reader(lambda _: httpx.Response(503))
    path = _pdf(tmp_path / "form.pdf", ["Name:"], form_value="Jane")

    (element,) = PdfParser(FileType.PDF).parse(path).elements
    assert "Name:" in element.text and "Jane" in element.text


def test_a_scanned_page_fails_when_the_reader_does_not_answer(
    tmp_path: Path, reader: Callable[[Handler], None]
) -> None:
    reader(lambda _: httpx.Response(503))
    scan = Image.new("RGB", (600, 800), "white")
    scan.paste("black", (100, 100, 300, 120))
    path = tmp_path / "scan.pdf"
    scan.save(path)

    with pytest.raises(
        ParseFailedError, match=r"Page 1 .* no text of its own.*HTTP 503"
    ):
        PdfParser(FileType.PDF).parse(path)


def test_a_refused_key_is_not_covered_up_by_the_stored_text(
    tmp_path: Path, reader: Callable[[Handler], None]
) -> None:
    reader(lambda _: httpx.Response(401))

    with pytest.raises(ParseFailedError, match="PARSE_API_KEY"):
        PdfParser(FileType.PDF).parse(_pdf(tmp_path / "a.pdf", ["one"]))


@pytest.mark.parametrize(
    ("stored", "read"),
    [
        ("docu\ufffement", "document"),
        ("docu\x02\r\nment", "document"),
        ("\ue001\ue002\ue003 a", None),
        ("\uf0b7 a", "• a"),
        (" \r\n", None),
    ],
)
def test_stored_text_is_cleaned_or_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stored: str, read: str | None
) -> None:
    monkeypatch.setattr(pdf, "_text", lambda _: stored)
    with open_pdf(_pdf(tmp_path / "a.pdf", ["one"])) as document:
        assert pdf._page_text(document, 0) == read


def test_a_page_the_reader_finds_nothing_on_gets_its_stored_text(
    tmp_path: Path,
    reader: Callable[[Handler], None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(nemotron_parse, "_MAX_CONCURRENCY", 1)
    answers = iter(["first", " \n", "third"])
    reader(lambda _: _answer(next(answers)))

    parsed = PdfParser(FileType.PDF).parse(
        _pdf(tmp_path / "a.pdf", ["one", "two", "three"])
    )

    assert [(e.locator.page, e.text) for e in parsed.elements] == [
        (1, "first"),
        (2, "two"),
        (3, "third"),
    ]
    assert parsed.parser == pdf.STORED_TEXT_PARSER


@pytest.mark.parametrize("scanned", [False, True], ids=["blank", "photo"])
def test_a_pdf_without_any_text_fails(
    tmp_path: Path, reader: Callable[[Handler], None], scanned: bool
) -> None:
    reader(lambda _: _answer(""))
    path = _pdf(tmp_path / "a.pdf", ["", ""])
    if scanned:
        photo = Image.new("RGB", (600, 800), "white")
        photo.paste("black", (100, 100, 300, 120))
        photo.save(path)

    with pytest.raises(ParseFailedError, match="No text was found in this pdf"):
        PdfParser(FileType.PDF).parse(path)


def test_an_answer_that_cannot_be_decoded_counts_as_none(
    tmp_path: Path, reader: Callable[[Handler], None]
) -> None:
    reader(
        lambda _: httpx.Response(
            200,
            headers={"Content-Encoding": "gzip"},
            stream=httpx.ByteStream(b"not gzip"),
        )
    )

    parsed = PdfParser(FileType.PDF).parse(_pdf(tmp_path / "a.pdf", ["one"]))
    assert [element.text for element in parsed.elements] == ["one"]


def test_too_many_pages_are_refused_before_any_is_sent(
    tmp_path: Path,
    reader: Callable[[Handler], None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(limits, "MAX_PDF_PAGES", 1)
    reader(lambda _: pytest.fail("a page was sent"))
    path = _pdf(tmp_path / "a.pdf", ["one", "two"])

    with pytest.raises(InvalidFileError, match="2 pages; the limit is 1"):
        PdfParser(FileType.PDF).parse(path)


def test_pages_are_counted_without_a_page_reader(tmp_path: Path) -> None:
    assert count_pages(_pdf(tmp_path / "a.pdf", ["one", ""])) == 2


def test_a_pdf_that_needs_a_password_is_refused(tmp_path: Path) -> None:
    path = _pdf(tmp_path / "a.pdf", ["one"], user_password=b"secret")
    with pytest.raises(InvalidFileError, match="password"):
        count_pages(path)


def test_a_pdf_that_only_restricts_copying_is_read(tmp_path: Path) -> None:
    path = _pdf(tmp_path / "a.pdf", ["one", ""], user_password=b"")
    with open_pdf(path) as document:
        assert pdfium_c.FPDF_GetSecurityHandlerRevision(document) == 2
        assert [number for number, _ in pdf._page_images(document)] == [1]
    assert count_pages(path) == 2


@pytest.mark.parametrize("content", [b"", b"%PDF-1.7\nnothing else"])
def test_a_broken_pdf_is_refused(tmp_path: Path, content: bytes) -> None:
    path = tmp_path / "a.pdf"
    path.write_bytes(content)
    with pytest.raises(InvalidFileError, match="damaged"):
        count_pages(path)


def test_without_a_page_reader_a_pdf_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("PARSE_ENDPOINT", "PARSE_API_KEY", "DEFAULT_MODELS_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    path = _pdf(tmp_path / "a.pdf", ["one"])
    with pytest.raises(ParserUnavailableError):
        create_parser(FileType.PDF).parse(path)
