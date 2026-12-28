# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import io
import struct
import tracemalloc
import zipfile
from pathlib import Path

import docx
import pptx
import pytest

from auto_ontology.documents import detect
from auto_ontology.documents.detect import detect_file_type
from auto_ontology.documents.errors import InvalidFileError, UnsupportedFileError
from auto_ontology.documents.model import FileType
from auto_ontology.documents.tests.office_files import save

WORD_MAIN = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"
)


@pytest.fixture
def upload(tmp_path: Path):
    def write(raw: bytes) -> Path:
        path = tmp_path / "upload"
        path.write_bytes(raw)
        return path

    return write


def _zip(parts: dict[str, str], method: int = zipfile.ZIP_DEFLATED) -> bytes:
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", method) as archive:
        for name, content in parts.items():
            archive.writestr(name, content)
    return stream.getvalue()


@pytest.mark.parametrize("name", ["report.docx", "report.txt", "report"])
def test_an_office_file_is_known_by_its_content(tmp_path: Path, name: str) -> None:
    word = save(docx.Document(), tmp_path / "a")
    deck = save(pptx.Presentation(), tmp_path / "b")
    assert detect_file_type(word, name) is FileType.DOCX
    assert detect_file_type(deck, name) is FileType.PPTX


def test_a_pdf_is_known_by_its_content(upload) -> None:
    assert detect_file_type(upload(b"%PDF-1.7\n"), "a.txt") is FileType.PDF


@pytest.mark.parametrize("lead", [b"\n", b"\xef\xbb\xbf", b"junk\r\n", b" " * 1000])
def test_a_pdf_may_have_bytes_before_its_header(upload, lead: bytes) -> None:
    path = upload(lead + b"%PDF-1.7\n")

    assert detect_file_type(path, "a.PDF") is FileType.PDF


def test_text_that_quotes_a_pdf_header_is_still_text(upload) -> None:
    path = upload(b"A pdf starts with %PDF-1.7")

    assert detect_file_type(path, "a.md") is FileType.MD


def test_a_header_too_far_in_is_not_a_pdf(upload) -> None:
    with pytest.raises(UnsupportedFileError):
        detect_file_type(upload(b" " * 1024 + b"%PDF-1.7\n"), "a.pdf")


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("a.txt", FileType.TXT),
        ("a.MD", FileType.MD),
        ("a.markdown", FileType.MD),
        ("a.htm", FileType.HTML),
        ("a.html", FileType.HTML),
        ("a.json", FileType.JSON),
    ],
)
def test_the_name_tells_text_formats_apart(upload, name, expected) -> None:
    assert detect_file_type(upload("\ufeffcaf\u00e9".encode()), name) is expected


@pytest.mark.parametrize(
    "name", ["a.jsonl", "a.ndjson", "a.csv", "a.docx", "a.pdf", "a"]
)
def test_other_text_is_refused(upload, name: str) -> None:
    with pytest.raises(UnsupportedFileError):
        detect_file_type(upload(b"{}\n{}"), name)


@pytest.mark.parametrize("raw", [b"", b" \n", b"caf\xe9", b"a\x00b"])
def test_what_is_not_text_is_refused(upload, raw: bytes) -> None:
    with pytest.raises(InvalidFileError):
        detect_file_type(upload(raw), "a.txt")


@pytest.mark.parametrize(
    "parts",
    [
        {
            "[Content_Types].xml": "application/vnd.ms-word.document"
            ".macroEnabled.main+xml"
        },
        {"[Content_Types].xml": WORD_MAIN, "word/vbaProject.bin": "x"},
        {
            "[Content_Types].xml": WORD_MAIN + " application/vnd.ms-office.vbaProject",
            "word/code.bin": "x",
        },
    ],
)
def test_macros_are_refused(upload, parts: dict[str, str]) -> None:
    with pytest.raises(UnsupportedFileError, match="macros"):
        detect_file_type(upload(_zip(parts)), "a.docx")


def test_other_zips_are_refused(upload) -> None:
    with pytest.raises(UnsupportedFileError, match="Zip"):
        detect_file_type(upload(_zip({"a.txt": "x"})), "a.docx")
    with pytest.raises(UnsupportedFileError, match="Office format"):
        detect_file_type(
            upload(_zip({"[Content_Types].xml": "spreadsheetml"})), "a.xlsx"
        )


def test_old_and_password_protected_office_files_are_told_apart(upload) -> None:
    ole = bytes.fromhex("d0cf11e0a1b11ae1")
    with pytest.raises(UnsupportedFileError, match="Older Office"):
        detect_file_type(upload(ole), "a.doc")
    with pytest.raises(UnsupportedFileError, match="password"):
        detect_file_type(upload(ole + "EncryptedPackage".encode("utf-16-le")), "a.docx")


def test_an_encrypted_zip_is_refused(upload) -> None:
    raw = bytearray(_zip({"[Content_Types].xml": WORD_MAIN}))
    raw[raw.index(b"PK\x01\x02") + 8] |= 1
    with pytest.raises(UnsupportedFileError, match="encrypted"):
        detect_file_type(upload(bytes(raw)), "a.docx")


def test_a_damaged_zip_is_refused(upload) -> None:
    with pytest.raises(InvalidFileError, match="damaged"):
        detect_file_type(upload(b"PK\x03\x04junk"), "a.docx")


def test_a_zip_that_unpacks_too_large_is_refused(upload, monkeypatch) -> None:
    raw = _zip({"[Content_Types].xml": WORD_MAIN, "word/document.xml": "0" * 5000})
    monkeypatch.setattr(detect, "_MAX_ZIP_BYTES", 4000)
    with pytest.raises(InvalidFileError, match="too large"):
        detect_file_type(upload(raw), "a.docx")


def test_a_zip_of_too_many_parts_is_refused(upload, monkeypatch) -> None:
    raw = _zip({"[Content_Types].xml": WORD_MAIN, "a": "", "b": ""})
    monkeypatch.setattr(detect, "_MAX_ZIP_ENTRIES", 2)
    with pytest.raises(InvalidFileError, match="too many"):
        detect_file_type(upload(raw), "a.docx")


def test_a_part_larger_than_it_claims_is_not_unpacked_whole(upload) -> None:
    raw = bytearray(_zip({"[Content_Types].xml": " " * (64 * 1024 * 1024)}))
    # The size the central directory gives for the part.
    struct.pack_into("<L", raw, raw.index(b"PK\x01\x02") + 24, 1000)
    path = upload(bytes(raw))
    tracemalloc.start()
    try:
        with pytest.raises(InvalidFileError, match="damaged"):
            detect_file_type(path, "a.docx")
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 16 * 1024 * 1024


@pytest.mark.parametrize("method", [zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA])
def test_a_zip_packed_in_a_way_office_does_not_use_is_refused(upload, method) -> None:
    raw = _zip({"[Content_Types].xml": WORD_MAIN}, method)
    with pytest.raises(InvalidFileError, match="valid Office"):
        detect_file_type(upload(raw), "a.docx")
