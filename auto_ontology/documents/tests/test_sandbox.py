# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for :mod:`auto_ontology.documents.sandbox`, with a real child process.

The child is a fresh interpreter, so nothing patched here reaches it. A
``sitecustomize`` module on its path puts a fake parser in place instead, whose
behaviour the "file" itself names.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from contextlib import suppress
from pathlib import Path
from typing import Any

import pypdfium2 as pdfium
import pytest

from auto_ontology.documents import sandbox
from auto_ontology.documents.chunking import TOO_LARGE
from auto_ontology.documents.errors import InvalidFileError, ParseFailedError
from auto_ontology.documents.model import (
    Chunk,
    ChunkKind,
    FileType,
    Locator,
    ParsedDocument,
)

_SITECUSTOMIZE = """
import sys

if "auto_ontology.documents.sandbox" in " ".join(sys.orig_argv):
    import os
    import time
    import types
    from dataclasses import replace

    from auto_ontology.documents.errors import InvalidFileError
    from auto_ontology.documents.model import (
        Element, ElementKind, Locator, ParsedDocument,
    )

    class FakeParser:
        def __init__(self, file_type):
            self.file_type = file_type

        def parse(self, path):
            script = path.read_text()
            if script == "environment":
                return ParsedDocument(
                    file_type=self.file_type,
                    elements=tuple(
                        Element(ElementKind.PARAGRAPH, f"{name}={value}")
                        for name, value in os.environ.items()
                    ),
                    parser="fake", parser_version="1",
                )
            if script == "refuse":
                raise InvalidFileError("Line 3, column 7: broken")
            if script == "bug":
                raise KeyError("a parser bug")
            if script.startswith("crash"):
                self.leave_behind(script)
                os.abort()
            if script == "many":
                return ParsedDocument(
                    file_type=self.file_type,
                    elements=(Element(ElementKind.PARAGRAPH, "a"),) * 100_000,
                    parser="fake", parser_version="1",
                )
            if script == "memory":
                raise MemoryError
            if script == "allocate":
                bytearray(8 * 1024 ** 3)
            if script.startswith("hang"):
                self.leave_behind(script)
                time.sleep(60)
            if script.startswith("leave"):
                self.leave_behind(script)
            print("noise on stdout")
            return ParsedDocument(
                file_type=self.file_type,
                elements=(
                    Element(
                        ElementKind.HEADING, "T",
                        Locator(section_path=("T",)), level=2,
                    ),
                    Element(
                        ElementKind.PARAGRAPH, "Body\\ud800",
                        Locator(section_path=("T",)),
                    ),
                    Element(ElementKind.FIGURE, "", Locator(slide=2), image=b"png"),
                ),
                parser="fake", parser_version="1", title="T\\ud800", page_count=2,
                picture_count=1,
            )

        def leave_behind(self, script):
            _, _, survived = script.partition(" ")
            if survived and os.fork() == 0:
                time.sleep(3)
                open(survived, "w").close()
                os._exit(0)

    def read_pictures(document):
        return replace(document, pictures_read=1)

    for name, attribute, value in (
        ("parsers.text", "TextParser", FakeParser),
        ("parsers.office", "DoclingParser", FakeParser),
        ("pictures", "read_pictures", read_pictures),
    ):
        module = types.ModuleType("auto_ontology.documents." + name)
        setattr(module, attribute, value)
        sys.modules[module.__name__] = module
"""


@pytest.fixture(autouse=True)
def fake_parser(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    site = tmp_path / "site"
    site.mkdir()
    (site / "sitecustomize.py").write_text(_SITECUSTOMIZE)
    paths = [str(site), os.environ.get("PYTHONPATH", "")]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, paths)))


def _file(tmp_path: Path, script: str) -> Path:
    path = tmp_path / "upload.txt"
    path.write_text(script)
    return path


def _parse(path: Path, file_type: FileType) -> tuple[ParsedDocument, list[Chunk]]:
    return sandbox.parse_file(path, file_type, title="Plan")


def test_the_document_comes_back_as_its_chunks(tmp_path: Path) -> None:
    parsed, [chunk] = _parse(_file(tmp_path, "ok"), FileType.TXT)

    assert parsed.file_type is FileType.TXT
    assert (parsed.parser, parsed.parser_version) == ("fake", "1")
    assert (parsed.title, parsed.page_count) == ("T\ud800", 2)
    assert parsed.picture_count == 1
    assert parsed.elements == ()
    assert (chunk.ordinal, chunk.kind) == (0, ChunkKind.TEXT)
    assert chunk.content == "Body?"
    assert chunk.locator == Locator(section_path=("T",))
    text = "document: Plan\nsection: T\n\nBody?"
    assert chunk.content_hash == hashlib.sha256(text.encode()).hexdigest()


def test_the_service_never_loads_a_files_elements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sizes = []

    def loads(raw: bytes) -> object:
        sizes.append(len(raw))
        return json.JSONDecoder().decode(raw.decode())

    monkeypatch.setattr(sandbox.json, "loads", loads)

    _, chunks = _parse(_file(tmp_path, "many"), FileType.TXT)

    assert sum(chunk.content.count("a") for chunk in chunks) == 100_000
    # Three bytes an element is its text and the blank line between two.
    assert sizes[0] < 1_000_000


def test_too_many_chunks_are_refused_in_the_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DOCUMENTS_MAX_CHUNKS", "2")

    with pytest.raises(InvalidFileError) as refused:
        _parse(_file(tmp_path, "many"), FileType.TXT)

    assert str(refused.value) == TOO_LARGE


@pytest.mark.parametrize(
    ("file_type", "read"),
    [
        (FileType.DOCX, 1),
        (FileType.PPTX, 1),
        (FileType.HTML, 0),
        (FileType.TXT, 0),
    ],
)
def test_pictures_are_read_in_office_files_only(
    tmp_path: Path, file_type: FileType, read: int
) -> None:
    parsed, _ = _parse(_file(tmp_path, "ok"), file_type)

    assert parsed.pictures_read == read


def test_a_parsers_own_error_keeps_its_type_and_message(tmp_path: Path) -> None:
    with pytest.raises(InvalidFileError, match="Line 3, column 7: broken"):
        _parse(_file(tmp_path, "refuse"), FileType.TXT)


@pytest.mark.parametrize("script", ["bug", "crash"])
def test_a_crash_is_a_failed_parse_that_shows_no_internals(
    tmp_path: Path, script: str
) -> None:
    with pytest.raises(ParseFailedError, match="could not be read"):
        _parse(_file(tmp_path, script), FileType.TXT)


def test_running_out_of_memory_says_so(tmp_path: Path) -> None:
    with pytest.raises(ParseFailedError, match="too much memory"):
        _parse(_file(tmp_path, "memory"), FileType.TXT)


@pytest.mark.skipif(sys.platform != "linux", reason="macOS does not enforce the cap")
def test_the_memory_cap_is_enforced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DOCUMENTS_PARSE_MEMORY_BYTES", str(4 * 1024**3))

    with pytest.raises(ParseFailedError, match="too much memory"):
        _parse(_file(tmp_path, "allocate"), FileType.TXT)


def test_a_parser_that_hangs_is_killed_with_everything_it_started(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DOCUMENTS_PARSE_TIMEOUT_SECONDS", "2")
    survived = tmp_path / "survived"

    started = time.monotonic()
    with pytest.raises(ParseFailedError, match="longer than 2 seconds"):
        _parse(_file(tmp_path, f"hang {survived}"), FileType.TXT)

    assert time.monotonic() - started < 20
    time.sleep(3.5)
    assert not survived.exists()


@pytest.mark.parametrize("script", ["crash", "leave"])
def test_what_a_parser_started_dies_when_the_parser_ends_by_itself(
    tmp_path: Path, script: str
) -> None:
    survived = tmp_path / "survived"

    with suppress(ParseFailedError):
        _parse(_file(tmp_path, f"{script} {survived}"), FileType.TXT)

    time.sleep(3.5)
    assert not survived.exists()


def test_the_child_gets_the_parsers_settings_and_no_other_secret(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("POSTGRES_PASSWORD", "AUTH_SECRET", "EMBED_API_KEY", "VAULT_TOKEN"):
        monkeypatch.setenv(name, "not-for-the-child")
    monkeypatch.delenv("PARSE_API_KEY", raising=False)
    monkeypatch.setenv("DEFAULT_MODELS_API_KEY", "shared-key")
    monkeypatch.setenv("PARSE_ENDPOINT", "http://reader")
    monkeypatch.setenv("https_proxy", "http://proxy")

    _, chunks = _parse(_file(tmp_path, "environment"), FileType.TXT)

    text = "\n".join(chunk.content for chunk in chunks)
    assert "not-for-the-child" not in text
    assert "DEFAULT_MODELS_API_KEY" not in text
    assert "PARSE_API_KEY=shared-key" in text
    assert "PARSE_ENDPOINT=http://reader" in text
    assert "https_proxy=http://proxy" in text


def test_another_providers_key_stays_out_of_the_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("PARSE_API_KEY", "PARSE_ENDPOINT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("DEFAULT_MODELS_API_KEY", "sk-another-provider")
    monkeypatch.setenv("DEFAULT_MODELS_ENDPOINT", "https://chat.example/v1")

    _, chunks = _parse(_file(tmp_path, "environment"), FileType.TXT)

    assert "sk-another-provider" not in "\n".join(chunk.content for chunk in chunks)


def _pdf(path: Path, pages: int) -> Path:
    document = pdfium.PdfDocument.new()
    for _ in range(pages):
        document.new_page(100, 100)
    document.save(path)
    document.close()
    return path


def test_a_pdfs_pages_are_counted(tmp_path: Path) -> None:
    assert sandbox.count_pdf_pages(_pdf(tmp_path / "a.pdf", 3)) == 3


@pytest.mark.parametrize(("pages", "seconds"), [(1, 30), (4, 60)])
def test_a_long_pdf_gets_more_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pages: int, seconds: int
) -> None:
    given = []
    run = sandbox._run

    def record(operation: str, *args: Any, timeout: int, memory: int) -> dict[str, Any]:
        if operation == "parse":
            given.append(timeout)
            raise ParseFailedError("stop here")
        return run(operation, *args, timeout=timeout, memory=memory)

    monkeypatch.setattr(sandbox, "_run", record)
    monkeypatch.setenv("DOCUMENTS_PARSE_TIMEOUT_SECONDS", "30")

    with pytest.raises(ParseFailedError):
        _parse(_pdf(tmp_path / "a.pdf", pages), FileType.PDF)

    assert given == [seconds]


def test_a_broken_pdf_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "a.pdf"
    path.write_bytes(b"%PDF-1.7\nnothing")

    with pytest.raises(InvalidFileError, match="damaged"):
        sandbox.count_pdf_pages(path)


@pytest.mark.parametrize(
    ("raw", "file_type", "expected"),
    [
        (b'[{"role": "user", "content": "hi"}]', FileType.JSON, True),
        (b'{"orders": [1, 2]}', FileType.JSON, False),
        (b'[{"role": "user", "content": "hi"}]', FileType.TXT, True),
        (b"[just notes", FileType.MD, False),
    ],
)
def test_a_transcript_is_found(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    raw: bytes,
    file_type: FileType,
    expected: bool,
) -> None:
    # The fake parsers hide a module this check reads.
    monkeypatch.delenv("PYTHONPATH")
    path = tmp_path / "upload"
    path.write_bytes(raw)

    assert sandbox.file_holds_transcript(path, file_type) is expected


def test_a_check_has_a_time_limit_of_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sandbox, "_CHECK_TIMEOUT_SECONDS", 1)
    monkeypatch.setitem(os.environ, "PYTHONPATH", str(tmp_path / "slow"))
    (tmp_path / "slow").mkdir()
    (tmp_path / "slow" / "sitecustomize.py").write_text("import time; time.sleep(30)")

    with pytest.raises(ParseFailedError, match="longer than 1 seconds"):
        sandbox.count_pdf_pages(_pdf(tmp_path / "a.pdf", 1))
