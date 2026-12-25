# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parse an untrusted file in a process that can be killed.

A crafted file can make a parsing library loop, exhaust memory or crash, and
the ingestion service must survive all three. So the parser runs in a fresh
interpreter with a time limit and a memory cap, and hands its result back as
JSON. Not as a pickle: unpickling runs what the pickle says, and that process
has just been reading a stranger's file.
"""

from __future__ import annotations

import json
import logging
import os
import resource
import signal
import subprocess
import sys
import tempfile
from contextlib import suppress
from pathlib import Path
from typing import Any

from auto_ontology.documents import limits
from auto_ontology.documents.errors import (
    DocumentError,
    InvalidFileError,
    ParseFailedError,
    ParserUnavailableError,
    UnsupportedFileError,
)
from auto_ontology.documents.model import (
    Element,
    ElementKind,
    FileType,
    Locator,
    ParsedDocument,
)

logger = logging.getLogger(__name__)

__all__ = ["parse_file"]

_ERRORS: dict[str, type[DocumentError]] = {
    error.__name__: error
    for error in (
        InvalidFileError,
        ParseFailedError,
        ParserUnavailableError,
        UnsupportedFileError,
    )
}

#: Largest file the child may write, its result included. Several times the
#: text of any document under the chunk limit.
_MAX_RESULT_BYTES = 256 * 1024 * 1024

#: The child's own alarm, later than the parent's timeout. It only fires when
#: the parent died and nobody is left to kill the child.
_ORPHAN_GRACE_SECONDS = 30

_WITH_PICTURES = (FileType.DOCX, FileType.PPTX)


def parse_file(path: Path, file_type: FileType) -> ParsedDocument:
    """Parse *path*, and read the pictures in it when it is an Office file.

    Raises the parser's own :class:`DocumentError`, or
    :class:`ParseFailedError` when it crashed or ran out of time or memory.
    """
    timeout = limits.parse_timeout_seconds()
    with tempfile.TemporaryDirectory(prefix="auto-ontology-parse-") as directory:
        result = Path(directory) / "result.json"
        child = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "auto_ontology.documents.sandbox",
                str(path),
                file_type.value,
                str(result),
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            # Its own group, so that whatever a parser starts dies with it.
            start_new_session=True,
        )
        try:
            code = child.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            raise ParseFailedError(
                f"Reading the file took longer than {timeout} seconds."
            ) from None
        finally:
            if child.poll() is None:
                with suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        if code != 0:
            logger.error("Parsing a %s file ended with code %d", file_type.value, code)
            raise ParseFailedError(
                "The file could not be read. It may be damaged, or too large to process."
            )
        outcome = json.loads(result.read_bytes())
    if "error" in outcome:
        raise _ERRORS.get(outcome["error"], ParseFailedError)(outcome["message"])
    return _from_json(outcome)


def _to_json(document: ParsedDocument) -> dict[str, Any]:
    """*document* without picture bytes, which nothing after parsing reads."""
    return {
        "file_type": document.file_type.value,
        "parser": document.parser,
        "parser_version": document.parser_version,
        "title": document.title,
        "page_count": document.page_count,
        "picture_count": document.picture_count,
        "pictures_read": document.pictures_read,
        "pictures_skipped": document.pictures_skipped,
        "elements": [
            {
                "kind": element.kind.value,
                "text": element.text,
                "locator": element.locator.to_json(),
                "level": element.level,
                "from_image": element.from_image,
            }
            for element in document.elements
        ],
    }


def _from_json(stored: dict[str, Any]) -> ParsedDocument:
    elements = tuple(
        Element(
            **{
                **element,
                "kind": ElementKind(element["kind"]),
                "locator": Locator.from_json(element["locator"]),
            }
        )
        for element in stored["elements"]
    )
    return ParsedDocument(
        **{
            **stored,
            "file_type": FileType(stored["file_type"]),
            "elements": elements,
        }
    )


# ── In the child ─────────────────────────────────────────────────────────────


def _limit_resources() -> None:
    """Cap this process before it opens the file.

    The memory cap is on address space, which Linux enforces and macOS mostly
    refuses to set. There a parser is bounded by the time limit alone, which is
    enough for development and would not be for a service.
    """
    signal.alarm(limits.parse_timeout_seconds() + _ORPHAN_GRACE_SECONDS)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    _lower(resource.RLIMIT_FSIZE, _MAX_RESULT_BYTES)
    try:
        _lower(resource.RLIMIT_AS, limits.parse_memory_bytes())
    except (ValueError, OSError):
        if sys.platform == "linux":
            raise
        logger.debug("No memory cap: %s does not support it", sys.platform)


def _lower(which: int, value: int) -> None:
    """Set a limit, keeping a stricter one the environment already has."""
    _, hard = resource.getrlimit(which)
    if hard != resource.RLIM_INFINITY:
        value = min(value, hard)
    resource.setrlimit(which, (value, value))


def _parse(path: Path, file_type: FileType) -> ParsedDocument:
    from auto_ontology.documents.parsers import create_parser

    document = create_parser(file_type).parse(path)
    if file_type in _WITH_PICTURES:
        from auto_ontology.documents.pictures import read_pictures

        document = read_pictures(document)
    return document


def _main(path: str, file_type: str, result: str) -> None:
    _limit_resources()
    try:
        outcome = _to_json(_parse(Path(path), FileType(file_type)))
    except DocumentError as exc:
        outcome = {"error": type(exc).__name__, "message": str(exc)}
    except MemoryError:
        outcome = {
            "error": ParseFailedError.__name__,
            "message": "Reading the file needs too much memory. Split it.",
        }
    with Path(result).open("w", encoding="ascii") as out:
        json.dump(outcome, out)


if __name__ == "__main__":
    _main(*sys.argv[1:])
