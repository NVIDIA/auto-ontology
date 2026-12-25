# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parse and chunk an untrusted file in a process that can be killed.

A crafted file can make a parsing library loop, exhaust memory or crash, and
the ingestion service must survive all three. So the parser runs in a fresh
interpreter with a time limit and a memory cap, and hands its result back as
JSON. Not as a pickle: unpickling runs what the pickle says, and that process
has just been reading a stranger's file.

Chunking happens there too. A few megabytes of short lines are a million
elements, which would take a gigabyte in the service, where nothing caps them.
The chunks are few, and each is small.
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
from auto_ontology.documents.chunking import chunk_document
from auto_ontology.documents.errors import (
    DocumentError,
    InvalidFileError,
    ParseFailedError,
    ParserUnavailableError,
    UnsupportedFileError,
)
from auto_ontology.documents.model import (
    Chunk,
    ChunkKind,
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
#: chunks of any document under the chunk limit.
_MAX_FILE_BYTES = 256 * 1024 * 1024

#: The child's own alarm, later than the parent's timeout. It only fires when
#: the parent died and nobody is left to kill the child.
_ORPHAN_GRACE_SECONDS = 30

_WITH_PICTURES = (FileType.DOCX, FileType.PPTX)


def parse_file(
    path: Path, file_type: FileType, *, title: str
) -> tuple[ParsedDocument, list[Chunk]]:
    """Parse *path*, reading the pictures in an Office file, and chunk it.

    *title* is the document's stored name, which every chunk carries. The
    document comes back without its elements: the chunks have their text.

    Raises the parser's or chunker's own :class:`DocumentError`, or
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
                title,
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
            # Also when the child ended by itself: what it started has not. The
            # group is normally empty by then, and macOS answers EPERM for one
            # that has only zombies left.
            with suppress(ProcessLookupError, PermissionError):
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


def _to_json(document: ParsedDocument, chunks: list[Chunk]) -> dict[str, Any]:
    """The result as the child writes it, without the elements."""
    return {
        "document": {
            "file_type": document.file_type.value,
            "parser": document.parser,
            "parser_version": document.parser_version,
            "title": document.title,
            "page_count": document.page_count,
            "picture_count": document.picture_count,
            "pictures_read": document.pictures_read,
            "pictures_skipped": document.pictures_skipped,
        },
        "chunks": [
            {
                "ordinal": chunk.ordinal,
                "kind": chunk.kind.value,
                "content": chunk.content,
                "locator": chunk.locator.to_json(),
                "content_hash": chunk.content_hash,
            }
            for chunk in chunks
        ],
    }


def _from_json(stored: dict[str, Any]) -> tuple[ParsedDocument, list[Chunk]]:
    document = stored["document"]
    return (
        ParsedDocument(
            **{
                **document,
                "file_type": FileType(document["file_type"]),
                "elements": (),
            }
        ),
        [
            Chunk(
                **{
                    **chunk,
                    "kind": ChunkKind(chunk["kind"]),
                    "locator": Locator.from_json(chunk["locator"]),
                }
            )
            for chunk in stored["chunks"]
        ],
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
    _lower(resource.RLIMIT_FSIZE, _MAX_FILE_BYTES)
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


def _main(path: str, file_type: str, result: str, title: str) -> None:
    _limit_resources()
    try:
        document = _parse(Path(path), FileType(file_type))
        outcome = _to_json(document, chunk_document(document, title=title))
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
