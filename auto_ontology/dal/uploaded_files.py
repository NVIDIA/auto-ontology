# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Everything uploaded through the app, transcripts and documents, as one list.

The two are stored apart (:mod:`auto_ontology.dal.conversation_uploads`,
:mod:`auto_ontology.dal.documents`) and the uploaded-files page shows them
together. They are joined in the database rather than by the caller, because a
page of the joined order cannot be cut from two separately paged lists.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any, Literal, get_args

from sqlalchemy import (
    Boolean,
    ColumnElement,
    Select,
    Subquery,
    and_,
    case,
    func,
    literal,
    null,
    select,
    union_all,
)

from auto_ontology.dal import schema as s
from auto_ontology.dal.conversation_uploads import (
    DELETE_LEASE as TRANSCRIPT_DELETE_LEASE,
)
from auto_ontology.dal.conversation_uploads import INGEST_LEASE
from auto_ontology.dal.documents import DELETE_LEASE as DOCUMENT_DELETE_LEASE
from auto_ontology.dal.documents import has_update
from auto_ontology.dal.groups import account_name_expr
from auto_ontology.dal.schema import (
    ConversationOrigin,
    ConversationUploadStatus,
    DocumentStatus,
)
from auto_ontology.dal.session import store
from auto_ontology.dal.sql_fragments import name_contains

__all__ = [
    "CONVERSATION",
    "DOCUMENT",
    "FILE_KINDS",
    "FILE_SORTS",
    "FILE_STATES",
    "NO_FILE_TYPE",
    "UPLOADS_SCOPE",
    "count_files",
    "file_extension",
    "files_summary",
    "page_files",
    "shown_error",
]

CONVERSATION = "conversation"
DOCUMENT = "document"
FILE_KINDS = (CONVERSATION, DOCUMENT)

#: The ``catalog_database`` name every uploaded file is stored under. A file is
#: not about one database, so users never see or choose this. Distinctive, as a
#: source database of the same name would share its row, and resetting that
#: database would delete the files.
UPLOADS_SCOPE = "auto_ontology_uploads"

#: What the uploaded-files page can be ordered by.
FileSort = Literal["name", "type", "status", "size", "uploaded_by", "uploaded_at"]
FILE_SORTS: tuple[str, ...] = get_args(FileSort)

#: The file-type filter's value for a name without an extension. Types are
#: upper case, so no extension can be mistaken for it.
NO_FILE_TYPE = "none"

#: What the page tells apart about a file, in the order files move through
#: them; the status sort follows this order. Finer than ``status``: a
#: transcript's failure says whether the ingest or the build failed, an ingest
#: past its lease is stalled, and a delete that recorded an error or outlived its
#: lease has stopped.
FILE_STATES = (
    "queued",
    "ingesting",
    "ingest_stalled",
    "parsing",
    "embedding",
    "ingested",
    "building",
    "ready",
    "build_failed",
    "ingest_failed",
    "failed",
    "deleting",
    "delete_failed",
)

#: The states still on their way somewhere without anyone acting.
_PROCESSING_STATES = frozenset(
    {
        "queued",
        "ingesting",
        "parsing",
        "embedding",
        "ingested",
        "building",
        "deleting",
    }
)

#: A name ending in an extension, captured; the page reads names the same way.
_EXTENSION_PATTERN = r"^.+\.([A-Za-z0-9_-]+)$"

#: The columns of one table only, null on the other's rows.
_CONVERSATION_COLUMNS = (
    s.conversation_upload.c.conversation_id,
    s.conversation_upload.c.turns,
    s.conversation_upload.c.graph_built_at,
    s.conversation_upload.c.origin,
)
_DOCUMENT_COLUMNS = (
    s.document.c.name,
    s.document.c.document_key,
    s.document.c.replaces_id,
    s.document.c.page_count,
    s.document.c.chunk_count,
    s.document.c.chunks_reused,
    s.document.c.picture_count,
    s.document.c.pictures_read,
    s.document.c.pictures_skipped,
    s.document.c.parser,
    s.document.c.parser_version,
    s.document.c.embedding_model,
)


def file_extension(file_name: str) -> str:
    """The extension in upper case (``CSV``), or empty; what the filter reads."""
    match = re.fullmatch(_EXTENSION_PATTERN, file_name, re.DOTALL)
    return match.group(1).upper() if match else ""


def _conversation_type() -> ColumnElement[str]:
    """The extension in upper case (``CSV``), or :data:`NO_FILE_TYPE`.

    The letters, digits, ``_`` and ``-`` after the last dot, when something
    precedes the dot: ``.env`` is a name without an extension, as on the page.
    So is ``report.data,old``, whose type a comma-separated filter could not
    carry.
    """
    return func.coalesce(
        func.upper(
            func.substring(s.conversation_upload.c.file_name, _EXTENSION_PATTERN)
        ),
        NO_FILE_TYPE,
    )


#: The error shown for a delete whose process died, which recorded none.
DELETE_LAPSED = "The delete did not finish. Delete the file again."


def _conversation_error() -> ColumnElement[str]:
    upload = s.conversation_upload.c
    return _error(upload, upload.uploaded_at < func.now() - TRANSCRIPT_DELETE_LEASE)


def _document_error() -> ColumnElement[str]:
    document = s.document.c
    return _error(document, document.claimed_at < func.now() - DOCUMENT_DELETE_LEASE)


def shown_error(kind: str, file_id: str) -> str | None:
    """The error the list shows for one file: its own, or that its delete died."""
    table, error = (
        (s.document, _document_error())
        if kind == DOCUMENT
        else (s.conversation_upload, _conversation_error())
    )
    rows = store().query_read(select(error.label("error")).where(table.c.id == file_id))
    return rows[0]["error"] if rows else None


def _error(table: Any, lapsed: ColumnElement[bool]) -> ColumnElement[str]:
    """The row's error, or :data:`DELETE_LAPSED` for a delete past its lease.

    Told as an error because that is what a stopped delete is known by, here
    and on the page.
    """
    return case(
        (
            and_(
                # The status values of both tables spell this the same.
                table.status == DocumentStatus.DELETING.value,
                table.error.is_(None),
                lapsed,
            ),
            DELETE_LAPSED,
        ),
        else_=table.error,
    )


def _conversation_state() -> ColumnElement[str]:
    """The transcript's entry in :data:`FILE_STATES`, on the database's clock."""
    upload = s.conversation_upload.c
    return case(
        (
            and_(
                upload.status == ConversationUploadStatus.DELETING.value,
                _conversation_error().is_not(None),
            ),
            "delete_failed",
        ),
        (
            and_(
                upload.status == ConversationUploadStatus.INGESTING.value,
                upload.uploaded_at < func.now() - INGEST_LEASE,
            ),
            "ingest_stalled",
        ),
        (
            and_(
                upload.status == ConversationUploadStatus.FAILED.value,
                upload.turns > 0,
            ),
            "build_failed",
        ),
        (upload.status == ConversationUploadStatus.FAILED.value, "ingest_failed"),
        else_=upload.status,
    )


def _document_state() -> ColumnElement[str]:
    document = s.document.c
    return case(
        (
            and_(
                document.status == DocumentStatus.DELETING.value,
                _document_error().is_not(None),
            ),
            "delete_failed",
        ),
        else_=document.status,
    )


def _files() -> Subquery:
    """Both kinds in one shape, with the type and state the filters go by.

    Transcripts are listed only when someone uploaded them. App chats are kept
    in step with the chats by the ingestion service, and any origin added later
    stays private until it is listed here on purpose.
    """

    def common(table: Any, error: ColumnElement[str]) -> list[ColumnElement[Any]]:
        return [
            table.c.id,
            s.catalog_database.c.name.label("database_name"),
            table.c.file_name,
            table.c.size_bytes,
            table.c.status,
            error.label("error"),
            table.c.uploaded_by,
            table.c.uploaded_at,
        ]

    def absent(columns: Sequence[Any]) -> list[ColumnElement[Any]]:
        return [null().cast(column.type).label(column.name) for column in columns]

    conversations: Select[Any] = (
        select(
            literal(CONVERSATION).label("kind"),
            _conversation_type().label("file_type"),
            _conversation_state().label("state"),
            *common(s.conversation_upload, _conversation_error()),
            *_CONVERSATION_COLUMNS,
            *absent(_DOCUMENT_COLUMNS),
            null().cast(Boolean).label("has_update"),
        )
        .join_from(
            s.conversation_upload,
            s.catalog_database,
            s.catalog_database.c.id == s.conversation_upload.c.database_id,
        )
        .where(s.conversation_upload.c.origin == ConversationOrigin.UPLOAD.value)
    )
    documents: Select[Any] = select(
        literal(DOCUMENT).label("kind"),
        func.upper(s.document.c.file_type).label("file_type"),
        _document_state().label("state"),
        *common(s.document, _document_error()),
        *absent(_CONVERSATION_COLUMNS),
        *_DOCUMENT_COLUMNS,
        has_update().label("has_update"),
    ).join_from(
        s.document,
        s.catalog_database,
        s.catalog_database.c.id == s.document.c.database_id,
    )
    return union_all(conversations, documents).subquery("files")


def _matching(
    files: Subquery,
    search: str | None,
    kinds: Sequence[str],
    file_types: Sequence[str],
    states: Sequence[str],
) -> list[ColumnElement[bool]]:
    where: list[ColumnElement[bool]] = []
    if search and search.strip():
        where.append(name_contains(files.c.file_name, search))
    if kinds:
        where.append(files.c.kind.in_(list(kinds)))
    if file_types:
        where.append(files.c.file_type.in_(list(file_types)))
    if states:
        where.append(files.c.state.in_(list(states)))
    return where


def _order(files: Subquery, sort_by: str, descending: bool) -> list[Any]:
    """The ORDER BY for *sort_by*; ties fall to the newest upload, then the id.

    ``uploaded_by`` orders by the uploader's account name, case-insensitively,
    with no uploader or a deleted account last either way. Before Prisma has
    installed the account table it falls back to the id, which groups an
    uploader's files but is not alphabetical.
    """
    if sort_by not in FILE_SORTS:
        raise ValueError(f"unknown file sort {sort_by!r}")
    if sort_by == "uploaded_at":
        key: Any = files.c.uploaded_at
        return [key.desc() if descending else key.asc(), files.c.id]
    if sort_by == "uploaded_by":
        uploader = account_name_expr(files.c.uploaded_by)
        key = files.c.uploaded_by if uploader is None else func.lower(uploader)
    elif sort_by == "name":
        # Without the extension, which is what the type sort is for.
        key = func.lower(
            func.regexp_replace(files.c.file_name, r"^(.+)\.[A-Za-z0-9_-]+$", r"\1")
        )
    elif sort_by == "type":
        key = files.c.file_type
    elif sort_by == "size":
        key = files.c.size_bytes
    else:
        key = case(
            {state: rank for rank, state in enumerate(FILE_STATES)},
            value=files.c.state,
            else_=len(FILE_STATES),
        )
    return [
        key.desc().nulls_last() if descending else key.asc().nulls_last(),
        files.c.uploaded_at.desc(),
        files.c.id,
    ]


def page_files(
    *,
    search: str | None = None,
    kinds: Sequence[str] = (),
    file_types: Sequence[str] = (),
    states: Sequence[str] = (),
    sort_by: str = "uploaded_at",
    descending: bool = True,
    skip: int = 0,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """One page of the uploaded files matching the filters, in *sort_by* order.

    *search* is a case-insensitive substring of the file name; *kinds*,
    *file_types* and *states* keep files of any of the given values. Omitting
    *limit* returns every match. A row has the columns of both kinds, null
    where the other kind's are.
    """
    files = _files()
    query = (
        select(files)
        .where(*_matching(files, search, kinds, file_types, states))
        .order_by(*_order(files, sort_by, descending))
        .offset(skip)
    )
    if limit is not None:
        query = query.limit(limit)
    return store().query_read(query)


def count_files(
    *,
    search: str | None = None,
    kinds: Sequence[str] = (),
    file_types: Sequence[str] = (),
    states: Sequence[str] = (),
) -> int:
    """How many uploaded files :func:`page_files` would page through."""
    files = _files()
    rows = store().query_read(
        select(func.count().label("n"))
        .select_from(files)
        .where(*_matching(files, search, kinds, file_types, states))
    )
    return int(rows[0]["n"])


def files_summary() -> dict[str, Any]:
    """What the page needs about every uploaded file, whatever the filters.

    The file types and states present, for the filters to offer, and how many
    files are still processing, for the page to know whether to look again.
    """
    files = _files()
    rows = store().query_read(
        select(files.c.file_type, files.c.state, func.count().label("n")).group_by(
            files.c.file_type, files.c.state
        )
    )
    states = {row["state"] for row in rows}
    return {
        "file_types": sorted({row["file_type"] for row in rows}),
        "states": [state for state in FILE_STATES if state in states],
        "processing": sum(
            int(row["n"]) for row in rows if row["state"] in _PROCESSING_STATES
        ),
    }
