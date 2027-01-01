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

import logging
import tempfile
import unicodedata
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO

from auto_ontology.dal import documents as documents_dal
from auto_ontology.dal.documents import DeletedDocument, DocumentInProgressError
from auto_ontology.dal.uploaded_files import (
    CONVERSATION,
    DOCUMENT,
    UPLOADS_SCOPE,
    file_extension,
)
from auto_ontology.documents import limits
from auto_ontology.documents.detect import detect_file_type
from auto_ontology.documents.errors import InvalidFileError, ParserUnavailableError
from auto_ontology.documents.model import FileType
from auto_ontology.documents.sandbox import count_pdf_pages, file_holds_transcript
from auto_ontology.documents.transcripts import holds_transcript
from auto_ontology.infra.feature_flags import (
    DOCUMENT_CHAT_ENABLED_KEY,
    is_flag_enabled,
)
from auto_ontology.server.conversation_uploads import service as conversations
from auto_ontology.server.ingestion import proxy as ingestion

logger = logging.getLogger(__name__)

__all__ = [
    "FileTooLargeError",
    "Upload",
    "cited_passage",
    "delete_document",
    "public_conversation",
    "public_document",
    "received",
    "unavailable_types",
    "upload_file",
]

_COPY_BYTES = 1024 * 1024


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
    limit = limits.MAX_UPLOAD_BYTES
    with tempfile.NamedTemporaryFile(prefix="auto-ontology-upload-") as copy:
        size = 0
        while chunk := file.read(_COPY_BYTES):
            size += len(chunk)
            if size > limit:
                raise FileTooLargeError(
                    f"The file is larger than {limits.megabytes(limit)}."
                )
            copy.write(chunk)
        copy.flush()
        yield Path(copy.name)


def upload_file(
    path: Path,
    *,
    file_name: str,
    conversation_id: str | None,
    replace: bool,
    uploaded_by: str,
) -> Upload:
    """Take the file at *path* as whichever of the two it is.

    A file with the shape of a transcript is always a conversation; there is no
    way to ask for the other, which would put a private chat where everyone can
    search it.
    """
    file_type = detect_file_type(path, file_name)
    if file_type in (FileType.JSON, FileType.TXT, FileType.MD):
        if _is_transcript(path, file_type):
            if path.stat().st_size > conversations.MAX_UPLOAD_BYTES:
                raise FileTooLargeError(
                    "A conversation transcript can be at most "
                    f"{limits.megabytes(conversations.MAX_UPLOAD_BYTES)}."
                )
            upload = conversations.upload_conversation(
                raw=path.read_bytes(),
                file_name=file_name,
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
            database_name=UPLOADS_SCOPE,
            name=name,
            file_name=name,
            file_type=file_type,
            uploaded_by=uploaded_by,
            replace=replace,
        ),
    )
    return Upload(public_document(queued.document), 202 if queued.created else 200)


def _is_transcript(path: Path, file_type: FileType) -> bool:
    """Whether the file is a transcript.

    Raises for json that is not valid, and for a chat in a shape that is not read.

    One over a transcript's limit is parsed in a child process. As objects it
    can take gigabytes, and parsing it here would hold up every other request.
    """
    if path.stat().st_size > conversations.MAX_UPLOAD_BYTES:
        return file_holds_transcript(path, file_type)
    return holds_transcript(path.read_bytes(), file_type)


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
    if FileType.PDF.value.upper() in unavailable_types():
        raise ParserUnavailableError(
            "Reading pdf files is not set up here. An administrator should set "
            "PARSE_ENDPOINT, PARSE_MODEL and PARSE_API_KEY."
        )
    pages = count_pdf_pages(path)
    if pages > limits.MAX_PDF_PAGES:
        raise InvalidFileError(
            f"The pdf has {pages} pages, and the limit is {limits.MAX_PDF_PAGES}. "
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
                "has_update",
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
            f"Could not clear the vectors of {held['name']!r}; the document is "
            "kept. Try again."
        )
        documents_dal.fail_delete(held, error=error)
        raise conversations.VectorCleanupError(error) from exc
    deleted = documents_dal.delete_document(held)
    if deleted is None:
        raise DocumentInProgressError(held["database_name"], held["name"])
    # Its file is on the ingestion service's disk if it was still in the queue.
    ingestion.trigger_document_file_cleanup()
    return deleted


def cited_passage(
    document_key: str, ordinal: int, content_hash: str
) -> dict[str, str | None]:
    """The passage an answer cited, as a ``DocumentPassage``.

    ``disabled`` while chat does not answer from documents: nothing is read
    then, so it says nothing about whether the document still exists.
    """
    if not is_flag_enabled(DOCUMENT_CHAT_ENABLED_KEY):
        return {"status": "disabled"}
    # Importing the reader is what registers it.
    from auto_ontology.documents.evidence import DOCUMENT as DOCUMENT_REFERENCE
    from auto_ontology.retrieval.evidence import Reference, resolve

    excerpt = resolve(
        Reference(DOCUMENT_REFERENCE, document_key, str(ordinal), content_hash),
        scope=None,
        owner=None,
    )
    if excerpt is None:
        return {"status": "unavailable"}
    if excerpt.truncated:
        return {"status": "changed", "label": excerpt.label}
    return {"status": "current", "label": excerpt.label, "text": excerpt.text}
