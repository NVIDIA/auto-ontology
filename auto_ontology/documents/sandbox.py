# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Open an untrusted file in a process that can be killed.

A crafted file can make a parsing library loop, exhaust memory or crash, and
the ingestion service must survive all three. So the parser runs in a fresh
interpreter with a time limit and a memory cap, and hands its result back as
JSON. Not as a pickle: unpickling runs what the pickle says, and that process
has just been reading a stranger's file.

Chunking happens there too. A few megabytes of short lines are a million
elements, which would take a gigabyte in the service, where nothing caps them.
The chunks are few, and each is small.

The API server uses it for the checks that need a library or a lot of memory:
how many pages a pdf has, and whether a large JSON file is a transcript.

The child is given the settings it reads and no others, so a file that takes a
parser over does not find the database password in its environment.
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
from collections.abc import Callable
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
    Chunk,
    ChunkKind,
    FileType,
    Locator,
    ParsedDocument,
)

logger = logging.getLogger(__name__)

__all__ = ["count_pdf_pages", "file_holds_transcript", "parse_file"]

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

#: What a check may use. The API server runs it while the uploader waits, next
#: to every other request, so this is much less than a parse may.
_CHECK_TIMEOUT_SECONDS = 60
_CHECK_MEMORY_BYTES = 1024 * 1024 * 1024

#: The settings the child is given: what Python and its libraries need to start
#: and to reach the page reader, and the parsers' own.
_PASSED_ON = frozenset(
    {
        "HOME",
        "LANG",
        "LD_LIBRARY_PATH",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "PATH",
        "TMPDIR",
        "TZ",
        "ALL_PROXY",
        "HTTPS_PROXY",
        "HTTP_PROXY",
        "NO_PROXY",
        "SSL_CERT_DIR",
        "SSL_CERT_FILE",
    }
)
_PASSED_ON_PREFIXES = ("DOCUMENTS_", "LC_", "OPENSSL_", "PARSE_", "PYTHON")


def parse_file(
    path: Path, file_type: FileType, *, title: str
) -> tuple[ParsedDocument, list[Chunk]]:
    """Parse *path*, reading the pictures in an Office file, and chunk it.

    *title* is the document's stored name, which every chunk carries. The
    document comes back without its elements: the chunks have their text.

    Raises the parser's or chunker's own :class:`DocumentError`, or
    :class:`ParseFailedError` when it crashed or ran out of time or memory.
    """
    pages = count_pdf_pages(path) if file_type is FileType.PDF else 0
    return _from_json(
        _run(
            "parse",
            path,
            file_type,
            title,
            timeout=limits.parse_timeout_seconds(pages),
            memory=limits.parse_memory_bytes(),
        )
    )


def count_pdf_pages(path: Path) -> int:
    """How many pages the pdf at *path* has.

    Raises :class:`DocumentError` when it cannot be opened.
    """
    return _check("count_pages", path, FileType.PDF)


def file_holds_transcript(path: Path, file_type: FileType) -> bool:
    """:func:`~auto_ontology.documents.transcripts.holds_transcript`, for a file
    too large to parse in the caller's own process."""
    return _check("find_transcript", path, file_type)


def _check(operation: str, path: Path, file_type: FileType) -> Any:
    return _run(
        operation,
        path,
        file_type,
        timeout=_CHECK_TIMEOUT_SECONDS,
        memory=_CHECK_MEMORY_BYTES,
    )["answer"]


def _run(
    operation: str,
    path: Path,
    file_type: FileType,
    *arguments: str,
    timeout: int,
    memory: int,
) -> dict[str, Any]:
    """Run one of :data:`_OPERATIONS` on *path* in a child and return its result."""
    with tempfile.TemporaryDirectory(prefix="auto-ontology-parse-") as directory:
        result = Path(directory) / "result.json"
        child = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "auto_ontology.documents.sandbox",
                operation,
                str(result),
                str(timeout),
                str(memory),
                str(path),
                file_type.value,
                *arguments,
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            env=_child_environment(),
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
            logger.error(
                "The %s of a %s file ended with code %d",
                operation,
                file_type.value,
                code,
            )
            raise ParseFailedError(
                "The file could not be read. It may be damaged, or too large to process."
            )
        outcome = json.loads(result.read_bytes())
    if "error" in outcome:
        raise _ERRORS.get(outcome["error"], ParseFailedError)(outcome["message"])
    return outcome


def _child_environment() -> dict[str, str]:
    """This process's environment, without what the parsers have no use for."""
    # Imported here, as the package it is in takes the child seconds to load.
    from auto_ontology.utils.model_config import resolve

    passed = {
        name: value
        for name, value in os.environ.items()
        # Proxy settings are read in either case.
        if name.upper() in _PASSED_ON or name.startswith(_PASSED_ON_PREFIXES)
    }
    # The page reader's key may be one shared with the other models. Resolved
    # here, so that the child gets that key alone and under its own name. Without
    # an endpoint it gets none: it cannot see whose key it is, and would use it
    # with the built-in endpoint.
    if resolve("PARSE", "ENDPOINT") and (key := resolve("PARSE", "API_KEY")):
        passed["PARSE_API_KEY"] = key
    return passed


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


def _limit_resources(timeout: int, memory: int) -> None:
    """Cap this process before it opens the file.

    The memory cap is on address space, which Linux enforces and macOS mostly
    refuses to set. There a parser is bounded by the time limit alone, which is
    enough for development and would not be for a service.
    """
    signal.alarm(timeout + _ORPHAN_GRACE_SECONDS)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    _lower(resource.RLIMIT_FSIZE, _MAX_FILE_BYTES)
    try:
        _lower(resource.RLIMIT_AS, memory)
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


def _parse(path: Path, file_type: str, title: str) -> dict[str, Any]:
    # The libraries are imported by the operation that needs them: a check is
    # waited for, and they take seconds.
    from auto_ontology.documents.chunking import chunk_document
    from auto_ontology.documents.parsers import create_parser

    document = create_parser(FileType(file_type)).parse(path)
    if document.file_type in _WITH_PICTURES:
        from auto_ontology.documents.pictures import read_pictures

        document = read_pictures(document)
    return _to_json(document, chunk_document(document, title=title))


def _count_pages(path: Path, _file_type: str) -> dict[str, Any]:
    from auto_ontology.documents.parsers.pdf_file import count_pages

    return {"answer": count_pages(path)}


def _find_transcript(path: Path, file_type: str) -> dict[str, Any]:
    from auto_ontology.documents.transcripts import holds_transcript

    return {"answer": holds_transcript(path.read_bytes(), FileType(file_type))}


_OPERATIONS: dict[str, Callable[..., dict[str, Any]]] = {
    "parse": _parse,
    "count_pages": _count_pages,
    "find_transcript": _find_transcript,
}


def _main(
    operation: str, result: str, timeout: str, memory: str, path: str, *arguments: str
) -> None:
    _limit_resources(int(timeout), int(memory))
    try:
        outcome = _OPERATIONS[operation](Path(path), *arguments)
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
