# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One way in for every uploaded file, and one shape out.

A chat transcript goes to the conversation ingest
(:mod:`auto_ontology.server.conversation_uploads.service`), which stores it as
its uploader's memory before it returns. Any other file is a document: checked
here, then streamed to the ingestion service, which keeps it on its own disk
while it is processed. Nothing is recorded for a file refused here.
"""

from __future__ import annotations

import json
import logging
import tempfile
import threading
import unicodedata
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO

from auto_ontology.conversations.transcript import is_transcript
from auto_ontology.dal import documents as documents_dal
from auto_ontology.dal.documents import DeletedDocument, DocumentInProgressError
from auto_ontology.dal.uploaded_files import CONVERSATION, DOCUMENT, file_extension
from auto_ontology.documents import limits
from auto_ontology.documents.detect import detect_file_type
from auto_ontology.documents.errors import InvalidFileError, ParserUnavailableError
from auto_ontology.documents.model import FileType
from auto_ontology.server.conversation_uploads import service as conversations
from auto_ontology.server.ingestion import proxy as ingestion

logger = logging.getLogger(__name__)

__all__ = [
    "FileTooLargeError",
    "Upload",
    "delete_document",
    "public_conversation",
    "public_document",
    "received",
    "unavailable_types",
    "upload_file",
]

_COPY_BYTES = 1024 * 1024

#: pdfium is not thread-safe, and uploads are handled on several threads.
_pdfium = threading.Lock()


class FileTooLargeError(Exception):
    """The file is over the limit for what it is."""


@dataclass(frozen=True)
class Upload:
    """What became of a file: its ``UploadedFile``, and whether work was queued."""

    file: dict[str, Any]
    status_code: int


@contextmanager
def received(file: BinaryIO) -> Iterator[Path]:
    """*file* on disk while the block runs; refused when over the upload limit."""
    limit = limits.max_upload_bytes()
    with tempfile.NamedTemporaryFile(prefix="auto-ontology-upload-") as copy:
        size = 0
        while chunk := file.read(_COPY_BYTES):
            size += len(chunk)
            if size > limit:
                raise FileTooLargeError(f"The file is larger than {limit} bytes.")
            copy.write(chunk)
        copy.flush()
        yield Path(copy.name)


def upload_file(
    path: Path,
    *,
    file_name: str,
    database_name: str | None,
    conversation_id: str | None,
    replace: bool,
    uploaded_by: str,
) -> Upload:
    """Take the file at *path* as whichever of the two it is.

    A file with the shape of a transcript is always a conversation; there is no
    way to ask for the other, which would put a private chat where everyone on
    the database can search it.
    """
    file_type = detect_file_type(path, file_name)
    if file_type in (FileType.JSON, FileType.TXT, FileType.MD):
        raw = path.read_bytes()
        if _holds_transcript(raw, file_type):
            if len(raw) > conversations.MAX_UPLOAD_BYTES:
                raise FileTooLargeError(
                    "A conversation transcript can be at most "
                    f"{conversations.MAX_UPLOAD_BYTES} bytes."
                )
            upload = conversations.upload_conversation(
                raw=raw,
                file_name=file_name,
                database_name=database_name,
                conversation_id=conversation_id,
                replace=replace,
                uploaded_by=uploaded_by,
            )
            return Upload(public_conversation(upload), 201)

    if (conversation_id or "").strip():
        raise InvalidFileError(
            "conversation_id is only for a chat transcript, and this file is not one."
        )
    if file_type is FileType.PDF:
        _check_pdf(path)
    name = _bare_name(file_name)
    queued = ingestion.send_document(
        path,
        ingestion.DocumentUpload(
            database_name=conversations.resolve_scope(database_name, name),
            name=name,
            file_name=name,
            file_type=file_type,
            uploaded_by=uploaded_by,
            replace=replace,
        ),
    )
    return Upload(public_document(queued.document), 202 if queued.created else 200)


def _holds_transcript(raw: bytes, file_type: FileType) -> bool:
    """Whether *raw* is a transcript, which chat exports also save as txt or md.

    Raises :class:`InvalidFileError` for a json file that is not valid JSON. In
    the other two that is no fault: most of them are not JSON at all.
    """
    if file_type is FileType.JSON:
        # Imported here, as the parser is of no use to any other route.
        from auto_ontology.documents.parsers.json_file import load_json

        return is_transcript(load_json(raw))
    try:
        text = raw.decode("utf-8-sig").lstrip()
        # Every transcript is an object or a list; prose is not worth parsing.
        return text.startswith(("{", "[")) and is_transcript(json.loads(text))
    except (ValueError, RecursionError):
        return False


def _bare_name(file_name: str) -> str:
    """*file_name* without a path, which some clients send, or control characters.

    The name is the document's identity, so as little as possible is dropped:
    two files whose names became one would replace each other. Any space is
    written as a plain one, as no one can tell them apart.
    """
    name = PurePosixPath(file_name.replace("\\", "/")).name
    name = "".join(
        " " if char.isspace() else char
        for char in name
        # Control characters, and surrogates, which cannot be stored.
        if unicodedata.category(char) not in ("Cc", "Cs")
    ).strip()
    if not name:
        raise InvalidFileError("The file has no name.")
    if len(name) > ingestion.MAX_FILE_NAME_CHARS:
        raise InvalidFileError(
            f"The file's name is longer than {ingestion.MAX_FILE_NAME_CHARS} characters."
        )
    return name


def _check_pdf(path: Path) -> None:
    """Refuse a pdf that could only fail, before it is queued."""
    from auto_ontology.documents.parsers.pdf import count_pages

    if FileType.PDF.value.upper() in unavailable_types():
        raise ParserUnavailableError(
            "Reading pdf files is not set up here. An administrator should set "
            "PARSE_ENDPOINT, PARSE_MODEL and PARSE_API_KEY."
        )
    with _pdfium:
        pages = count_pages(path)
    if pages > limits.max_pdf_pages():
        raise InvalidFileError(
            f"The pdf has {pages} pages, and the limit is {limits.max_pdf_pages()}. "
            "Split it and upload the parts."
        )


def unavailable_types() -> list[str]:
    """The file types this deployment cannot read as it is configured."""
    from auto_ontology.documents.parsers.nemotron_parse import parsing_available

    return [] if parsing_available() else [FileType.PDF.value.upper()]


def public_conversation(upload: Mapping[str, Any]) -> dict[str, Any]:
    """A transcript's row as the API returns it, without the schedulers' fields."""
    return {
        **_shared(upload),
        "kind": CONVERSATION,
        "name": upload["conversation_id"],
        "file_type": file_extension(upload["file_name"]),
        "conversation": {
            key: upload[key]
            for key in ("conversation_id", "turns", "graph_built_at", "origin")
        },
        "document": None,
    }


def public_document(document: Mapping[str, Any]) -> dict[str, Any]:
    """A document's row as the API returns it, without the worker's fields."""
    return {
        **_shared(document),
        "kind": DOCUMENT,
        "name": document["name"],
        "file_type": document["file_type"].upper(),
        "conversation": None,
        "document": {
            key: document[key]
            for key in (
                "document_key",
                "replaces_id",
                "page_count",
                "chunk_count",
                "chunks_reused",
                "picture_count",
                "pictures_read",
                "pictures_skipped",
                "parser",
                "parser_version",
                "embedding_model",
            )
        },
    }


def _shared(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: row[key]
        for key in (
            "id",
            "database_name",
            "file_name",
            "size_bytes",
            "status",
            "error",
            "uploaded_by",
            "uploaded_at",
        )
    }


def delete_document(document_id: str) -> DeletedDocument | None:
    """Delete a document with its chunks and vectors, whatever it is doing.

    Deleting the current version takes a pending update with it; deleting an
    update leaves the current version. ``None`` when there is no such document.

    The row is held first, so a worker processing it stops writing, then the
    vectors go, then the rows. A delete that fails part way keeps the row,
    ``deleting`` with its error, and is retried by deleting again: the chunk
    ids are the only record of which vectors to clear.
    """
    held = documents_dal.hold_for_delete(document_id)
    if held is None:
        return None
    try:
        from auto_ontology.vdb import get_document_vdb

        get_document_vdb().delete_by_ids(held["chunk_ids"])
    except Exception as exc:
        logger.exception("Could not delete the vectors of document %s", document_id)
        error = (
            f"Could not clear the vectors of {held['name']!r} in "
            f"{held['database_name']!r}; the document is kept. Try again."
        )
        documents_dal.fail_delete(held, error=error)
        raise conversations.VectorCleanupError(error) from exc
    deleted = documents_dal.delete_document(held)
    if deleted is None:
        raise DocumentInProgressError(held["database_name"], held["name"])
    # Its file is on the ingestion service's disk if it was still in the queue.
    ingestion.trigger_document_file_cleanup()
    return deleted
