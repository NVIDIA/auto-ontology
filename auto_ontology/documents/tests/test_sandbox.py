# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for :mod:`auto_ontology.documents.sandbox`, with a real child process.

The child is a fresh interpreter, so nothing patched here reaches it. A
``sitecustomize`` module on its path puts a fake parser in place instead, whose
behaviour the "file" itself names.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pytest

from auto_ontology.documents.errors import InvalidFileError, ParseFailedError
from auto_ontology.documents.model import ElementKind, FileType, Locator
from auto_ontology.documents.sandbox import parse_file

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
            if script == "refuse":
                raise InvalidFileError("Line 3, column 7: broken")
            if script == "bug":
                raise KeyError("a parser bug")
            if script == "crash":
                os.abort()
            if script == "memory":
                raise MemoryError
            if script == "allocate":
                bytearray(8 * 1024 ** 3)
            if script.startswith("hang"):
                if os.fork() == 0:
                    time.sleep(3)
                    open(script.split(" ", 1)[1], "w").close()
                    os._exit(0)
                time.sleep(60)
            print("noise on stdout")
            return ParsedDocument(
                file_type=self.file_type,
                elements=(
                    Element(
                        ElementKind.HEADING, "T\\ud800",
                        Locator(section_path=("T",)), level=2,
                    ),
                    Element(ElementKind.FIGURE, "", Locator(slide=2), image=b"png"),
                ),
                parser="fake", parser_version="1", title="T", page_count=2,
                picture_count=1,
            )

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


def test_the_document_comes_back_without_its_picture_bytes(tmp_path: Path) -> None:
    parsed = parse_file(_file(tmp_path, "ok"), FileType.TXT)

    heading, figure = parsed.elements
    assert parsed.file_type is FileType.TXT
    assert (parsed.parser, parsed.parser_version) == ("fake", "1")
    assert (parsed.title, parsed.page_count, parsed.picture_count) == ("T", 2, 1)
    assert heading.kind is ElementKind.HEADING
    assert heading.text == "T\ud800"
    assert heading.level == 2
    assert heading.locator == Locator(section_path=("T",))
    assert figure.locator == Locator(slide=2)
    assert figure.image is None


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
    assert parse_file(_file(tmp_path, "ok"), file_type).pictures_read == read


def test_a_parsers_own_error_keeps_its_type_and_message(tmp_path: Path) -> None:
    with pytest.raises(InvalidFileError, match="Line 3, column 7: broken"):
        parse_file(_file(tmp_path, "refuse"), FileType.TXT)


@pytest.mark.parametrize("script", ["bug", "crash"])
def test_a_crash_is_a_failed_parse_that_shows_no_internals(
    tmp_path: Path, script: str
) -> None:
    with pytest.raises(ParseFailedError, match="could not be read"):
        parse_file(_file(tmp_path, script), FileType.TXT)


def test_running_out_of_memory_says_so(tmp_path: Path) -> None:
    with pytest.raises(ParseFailedError, match="too much memory"):
        parse_file(_file(tmp_path, "memory"), FileType.TXT)


@pytest.mark.skipif(sys.platform != "linux", reason="macOS does not enforce the cap")
def test_the_memory_cap_is_enforced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DOCUMENTS_PARSE_MEMORY_BYTES", str(4 * 1024**3))

    with pytest.raises(ParseFailedError, match="too much memory"):
        parse_file(_file(tmp_path, "allocate"), FileType.TXT)


def test_a_parser_that_hangs_is_killed_with_everything_it_started(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DOCUMENTS_PARSE_TIMEOUT_SECONDS", "2")
    survived = tmp_path / "survived"

    started = time.monotonic()
    with pytest.raises(ParseFailedError, match="longer than 2 seconds"):
        parse_file(_file(tmp_path, f"hang {survived}"), FileType.TXT)

    assert time.monotonic() - started < 20
    time.sleep(3.5)
    assert not survived.exists()
