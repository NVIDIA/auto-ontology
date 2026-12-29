# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An uploaded file becomes a searchable transcript, and stops being one.

The file is parsed in memory into turns, never written to disk: the turns are
what ingest stores and what a graph rebuild reads back, so the bytes have no
later use. Two shapes are read, because they are what transcripts arrive in:

* ``{"chat": [[message, ...], ...]}`` -- sessions of messages, BEAM's format,
  where the session boundary is kept on every turn;
* ``{"messages": [message, ...]}`` or a bare ``[message, ...]`` -- one flat
  list, which is what most chat exports produce.

A message is a ``role`` and a ``content``; roles are read as the library reads
them (:mod:`auto_ontology.conversations.model`), and system or tool messages
are skipped there.

**The scope** is the catalog database the turns are written under, which is
what chat searches them from. A name that matches an existing database,
ignoring case, attaches to it; anything else becomes a new scope named by the
same rule a conversation id is. With no name given, the file's name is used.

**The owner** is the user who uploaded the transcript, or who had the app
chat. Chat recalls a transcript for its owner alone, whatever scope it is in,
and only the owner may replace it; admins list and delete every upload but
never read one back.

**The graph** is built after the upload returns, by the ingestion service: an
``ingested`` upload is waiting for it, and the service is nudged to start.
Replacing a transcript drops the graph and notes it had, unless every stored
turn is unchanged and new ones only follow them: then both keep answering, a
few turns behind, until the build replaces them.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import PurePosixPath
from typing import Any

from auto_ontology.conversations import (
    Conversation,
    Turn,
    only_adds_turns,
    run_conversation_ingest,
    turns_from_messages,
    turns_from_sessions,
)
from auto_ontology.dal import conversation_uploads as uploads_dal
from auto_ontology.dal.conversation_uploads import (
    DeletedUpload,
    NotBuildableError,
    UploadConflictError,
)
from auto_ontology.dal.schema import ConversationOrigin, ConversationUploadStatus
from auto_ontology.dal.scope_lock import share_scope
from auto_ontology.server.ingestion import proxy as ingestion

logger = logging.getLogger(__name__)

__all__ = [
    "MAX_UPLOAD_BYTES",
    "UPLOAD_SOURCE",
    "AmbiguousScopeError",
    "ConversationExistsError",
    "ConversationOwnedError",
    "IngestFailedError",
    "InvalidUploadError",
    "NotBuildableError",
    "UploadInProgressError",
    "UploadLostError",
    "UploadSupersededError",
    "VectorCleanupError",
    "delete_conversation_upload",
    "name_from",
    "parse_transcript",
    "rebuild_conversation_graph",
    "resolve_conversation_id",
    "resolve_scope",
    "upload_conversation",
]

#: A 100K-token BEAM conversation is about 560 KB, so this admits transcripts
#: well past a million tokens while refusing a file that is not one.
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

#: Every shape :func:`parse_transcript` reads is role-tagged messages, the
#: format the ``chat`` source reads from disk, so an upload is stored as one.
UPLOAD_SOURCE = "chat"

#: Postgres truncates identifiers at 63 bytes, and a scope name is used as one
#: in places; keeping to that avoids two long names colliding after the cut.
_MAX_NAME_CHARS = 63

#: How far :func:`_own_transcript` counts past a name other users hold.
_MAX_NAME_SUFFIX = 50

_NOT_A_NAME_CHAR = re.compile(r"[^a-z0-9]+")

#: Stored with a failed upload. An embedding endpoint can answer with a whole
#: HTML page; the row only needs enough to say what went wrong.
_MAX_ERROR_CHARS = 500


class InvalidUploadError(ValueError):
    """The file or the names given with it cannot be ingested as they are."""


class ConversationExistsError(Exception):
    """The transcript is already in the scope and replacing was not asked for."""

    def __init__(self, database_name: str, conversation_id: str) -> None:
        self.database_name = database_name
        self.conversation_id = conversation_id
        super().__init__(
            f"Conversation {conversation_id!r} already exists in {database_name!r}. "
            "Upload again with replace=true to replace it."
        )


class ConversationOwnedError(Exception):
    """The transcript is another user's, so this one cannot replace it."""

    def __init__(self, database_name: str, conversation_id: str) -> None:
        self.database_name = database_name
        self.conversation_id = conversation_id
        super().__init__(
            f"Conversation {conversation_id!r} in {database_name!r} belongs to "
            "another user. Upload it under a different conversation_id."
        )


class UploadInProgressError(Exception):
    """The transcript is being ingested, built or deleted, so it cannot be taken."""

    def __init__(self, database_name: str, conversation_id: str) -> None:
        self.database_name = database_name
        self.conversation_id = conversation_id
        super().__init__(
            f"Conversation {conversation_id!r} in {database_name!r} is still "
            "being ingested, having its graph built, or deleted. Try again once "
            "it has finished."
        )


class AmbiguousScopeError(Exception):
    """The file was uploaded to several scopes, and none was named to replace."""

    def __init__(self, file_name: str, scopes: Sequence[str]) -> None:
        self.file_name = file_name
        self.scopes = sorted(scopes)
        super().__init__(
            f"{file_name!r} is already uploaded in {', '.join(map(repr, self.scopes))}, "
            "so which copy to replace is not clear. Delete the copies you do not "
            "want and upload it again, or give database_name."
        )


class UploadSupersededError(Exception):
    """The transcript already holds a newer version of the source than this write."""

    def __init__(self, database_name: str, conversation_id: str) -> None:
        self.database_name = database_name
        self.conversation_id = conversation_id
        super().__init__(
            f"Conversation {conversation_id!r} in {database_name!r} already holds "
            "a newer version of its source; the older one was not written."
        )


class UploadLostError(Exception):
    """The ingest ran, and the upload was replaced, deleted or reset meanwhile."""

    def __init__(self, database_name: str, conversation_id: str) -> None:
        self.database_name = database_name
        self.conversation_id = conversation_id
        super().__init__(
            f"Conversation {conversation_id!r} in {database_name!r} was replaced, "
            "deleted or reset while this upload was ingesting, so it was not "
            "recorded. Check the upload list before uploading again."
        )


class IngestFailedError(Exception):
    """The upload was recorded, and writing or embedding its turns failed."""

    def __init__(self, upload: dict[str, Any]) -> None:
        self.upload = upload
        super().__init__(upload.get("error") or "Ingesting the conversation failed.")


class VectorCleanupError(Exception):
    """A vector collection could not be cleared; the rows were left in place."""


def _conflict(exc: UploadConflictError) -> Exception:
    if exc.owned_by_another:
        return ConversationOwnedError(exc.database_name, exc.conversation_id)
    if exc.superseded:
        return UploadSupersededError(exc.database_name, exc.conversation_id)
    if exc.in_progress:
        return UploadInProgressError(exc.database_name, exc.conversation_id)
    return ConversationExistsError(exc.database_name, exc.conversation_id)


def parse_transcript(raw: bytes) -> list[Turn]:
    """Read *raw* as one of the two accepted shapes and pair it into turns."""
    try:
        payload = json.loads(raw.decode("utf-8-sig"))
    except UnicodeDecodeError as exc:
        raise InvalidUploadError("The file is not UTF-8 text.") from exc
    except json.JSONDecodeError as exc:
        raise InvalidUploadError(
            f"The file is not valid JSON: {exc.msg} (line {exc.lineno})."
        ) from exc
    except (RecursionError, ValueError) as exc:
        raise InvalidUploadError(
            "The file cannot be read as JSON: it is nested too deeply or holds "
            "a number too long to parse."
        ) from exc

    if isinstance(payload, Mapping) and "chat" in payload:
        sessions = payload["chat"]
        if not isinstance(sessions, list) or not all(
            _is_message_list(session) for session in sessions
        ):
            raise InvalidUploadError(
                "'chat' must be a list of sessions, each a list of messages "
                "with 'role' and 'content'."
            )
        turns = turns_from_sessions(sessions)
    else:
        messages = payload.get("messages") if isinstance(payload, Mapping) else payload
        if not _is_message_list(messages):
            raise InvalidUploadError(
                "Expected a 'chat' list of sessions, a 'messages' list, or a list "
                "of messages, each with 'role' and 'content'."
            )
        turns = turns_from_messages(messages)

    if not turns:
        raise InvalidUploadError("The file has no user or assistant messages.")
    if not any(_has_text(turn) for turn in turns):
        raise InvalidUploadError("Every user and assistant message is empty.")
    return turns


def _is_message_list(value: Any) -> bool:
    # ``content`` must be present, and may be empty: a message that said
    # nothing is still a message, a message without the field is a broken one.
    return (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes))
        and all(
            isinstance(message, Mapping) and "role" in message and "content" in message
            for message in value
        )
    )


def _has_text(turn: Turn) -> bool:
    """Whether ingest embeds *turn*, by the rule its embedding rows are built by."""
    return bool((turn.question or "").strip() or (turn.answer or "").strip())


def name_from(value: str) -> str:
    """*value* as a scope or conversation name: lower case, ``a-z0-9_`` only.

    ``Support Chat (June)`` becomes ``support_chat_june``. Empty when nothing
    usable is left, which the callers refuse.
    """
    name = _NOT_A_NAME_CHAR.sub("_", value.lower()).strip("_")
    return name[:_MAX_NAME_CHARS].rstrip("_")


def _file_stem(file_name: str) -> str:
    # Browsers send a bare name, but some clients send the path they read from.
    return PurePosixPath(file_name.replace("\\", "/")).stem


def resolve_scope(requested: str | None, file_name: str) -> str:
    """The scope the turns go under: an existing database, or a new name.

    The requested name, or the file's name without one, is first matched as
    given, so ``Sales-DB`` is found from a pick or from ``sales-db.json`` even
    though its name would not survive :func:`name_from`.
    """
    source = (requested or "").strip() or _file_stem(file_name).strip()
    if source:
        existing = uploads_dal.find_database_name(source)
        if existing is not None:
            return existing
    name = name_from(source)
    if not name:
        raise InvalidUploadError(
            "Cannot make a scope name from "
            f"{source or file_name!r}; give database_name with letters or digits."
        )
    return uploads_dal.find_database_name(name) or name


def resolve_conversation_id(requested: str | None, file_name: str) -> str:
    """The transcript's id in its scope: the requested one, or the file's name."""
    source = (requested or "").strip() or _file_stem(file_name)
    name = name_from(source)
    if not name:
        raise InvalidUploadError(
            f"Cannot make a conversation id from {source!r}; "
            "give conversation_id with letters or digits."
        )
    return name


def _same_file(stored: str, sent: str) -> bool:
    """Whether a row's file is the one being sent, by its name without a path."""
    return (
        PurePosixPath(stored.replace("\\", "/")).name
        == PurePosixPath(sent.replace("\\", "/")).name
    )


def _candidates(name: str) -> list[str]:
    """*name*, then ``name_2``, ``name_3``... as :func:`_own_transcript` tries them."""
    return [name] + [
        f"{name[: _MAX_NAME_CHARS - len(suffix)].rstrip('_')}{suffix}"
        for suffix in (f"_{n}" for n in range(2, _MAX_NAME_SUFFIX + 1))
    ]


def _own_transcript(scope: str, name: str, owner: str, file_name: str) -> str:
    """*name*, or ``name_2``, ``name_3``... -- the first another user does not own.

    Two users' files of one name become two transcripts, and each user's next
    upload of that name lands on their own again, so replacing still works --
    even when a name before theirs has since been freed. Their own is the one
    *file_name* made: ``plan_2`` that the uploader's ``plan.json`` was moved
    to is theirs to replace with it, ``plan_2`` from their ``plan_2.json`` is
    another file and is not.
    """
    candidates = _candidates(name)
    owners = uploads_dal.transcript_owners(scope, candidates)
    for upload in uploads_dal.uploader_files(owner, candidates, database_name=scope):
        if _same_file(upload["file_name"], file_name):
            return upload["conversation_id"]
    for candidate in candidates:
        if owners.get(candidate) is None:
            return candidate
    raise InvalidUploadError(
        f"Too many other users' transcripts are named {name!r} in {scope!r}; "
        "give a conversation_id."
    )


def _own_upload_scope(
    owner: str, names: list[str], file_name: str | None
) -> str | None:
    """The scope holding the file *owner* is sending again, under one of *names*.

    For an upload that names no scope: the file may be in one picked when it
    was first uploaded, which the file's name would not lead back to, and
    replacing it must reach that copy rather than write a second. *file_name*
    is the file whose copy counts; ``None`` counts any under *names*, for an
    id the caller chose. ``None`` when there is no such scope. Raises
    :class:`AmbiguousScopeError` when there are several: writing to the file's
    own scope then would add a copy beside them, not replace one.
    """
    scopes = {
        upload["database_name"]
        for upload in uploads_dal.uploader_files(owner, names)
        if file_name is None or _same_file(upload["file_name"], file_name)
    }
    if len(scopes) > 1:
        raise AmbiguousScopeError(file_name or names[0], scopes)
    return next(iter(scopes), None)


def upload_conversation(
    *,
    raw: bytes,
    file_name: str,
    database_name: str | None,
    conversation_id: str | None,
    replace: bool,
    uploaded_by: str,
) -> dict[str, Any]:
    """Parse, record, and ingest one transcript. Returns the upload row.

    *uploaded_by* owns the transcript: it is recalled into their chats alone,
    and only they may replace it. An id taken from the file's name moves past
    other users' transcripts of that name (:func:`_own_transcript`); one asked
    for by name is refused with :class:`ConversationOwnedError` instead, since
    the caller chose it. With no *database_name*, a file the uploader already
    has in one scope goes back to it, and one they have in several is refused
    with :class:`AmbiguousScopeError` (:func:`_own_upload_scope`).

    Everything that can be refused is refused before anything is written, so a
    rejected file leaves no row and no scope behind. A failed ingest is undone
    the same way: its turns, vectors and row are deleted, and the error is told
    to the uploader only. The row is kept, as failed, only when that cleanup
    fails -- it is the record of what is left to delete.

    Done means every turn with text has its vector. The embedder records a
    failed batch and carries on, so an ingest can return with turns written
    and nothing for search to find them by; that is a failure here.

    The scope is shared from the reservation to the last status write, so a
    reset cannot clear it while the turns and their vectors are written.
    """
    turns = parse_transcript(raw)
    transcript = resolve_conversation_id(conversation_id, file_name)
    named = bool((conversation_id or "").strip())
    scope = (database_name or "").strip() and resolve_scope(database_name, file_name)
    if not scope:
        scope = _own_upload_scope(
            uploaded_by,
            [transcript] if named else _candidates(transcript),
            None if named else file_name,
        ) or resolve_scope(None, file_name)
    if not named:
        transcript = _own_transcript(scope, transcript, uploaded_by, file_name)
    with share_scope(scope):
        upload = _ingest(
            turns,
            scope=scope,
            transcript=transcript,
            file_name=file_name,
            size_bytes=len(raw),
            uploaded_by=uploaded_by,
            replace=replace,
        )
    ingestion.trigger_conversation_graph_build()
    return upload


def remember_conversation(
    turns: list[Turn],
    *,
    scope: str,
    transcript: str,
    label: str,
    origin: str,
    owner: str,
    source_version: datetime | None = None,
    source: str = UPLOAD_SOURCE,
) -> dict[str, Any]:
    """Write a transcript the app produced itself, replacing the copy it had.

    For an app chat, whose turns grow as it goes on: each call takes the whole
    transcript again, and the graph is queued as an upload's is. Starting its
    build is the caller's, which may be remembering several at once. Refused
    as an upload would be while the transcript is being ingested, built or
    deleted. *owner* is the user who had the chat, the only one it is
    recalled for. *source_version* is how new the chat was when *turns* were
    read; a copy holding a newer one is kept, and :class:`UploadSupersededError`
    raised. *source* is the format the turns were read from, stored on each of
    them: ``"chat"`` for an app chat, ``"slack"`` for a channel read live.
    """
    with share_scope(scope):
        return _ingest(
            turns,
            scope=scope,
            transcript=transcript,
            file_name=label,
            size_bytes=sum(len(turn.question) + len(turn.answer) for turn in turns),
            uploaded_by=owner,
            replace=True,
            origin=origin,
            source_version=source_version,
            source=source,
        )


def _ingest(
    turns: list[Turn],
    *,
    scope: str,
    transcript: str,
    file_name: str,
    size_bytes: int,
    uploaded_by: str | None,
    replace: bool,
    origin: str = ConversationOrigin.UPLOAD.value,
    source_version: datetime | None = None,
    source: str = UPLOAD_SOURCE,
) -> dict[str, Any]:
    try:
        started = uploads_dal.start_upload(
            database_name=scope,
            conversation_id=transcript,
            file_name=file_name,
            size_bytes=size_bytes,
            uploaded_by=uploaded_by,
            replace=replace,
            origin=origin,
            source_version=source_version,
        )
    except UploadConflictError as exc:
        raise _conflict(exc) from exc

    upload = started.upload
    expected = sum(1 for turn in turns if _has_text(turn))
    try:
        # Turns only added at the end leave the graph and notes true, only
        # behind: they answer until the build this queues replaces them.
        if started.replacing and not only_adds_turns(scope, transcript, turns):
            _forget_graph(scope, transcript)
        embedded = run_conversation_ingest(
            Conversation(conversation_id=transcript, turns=tuple(turns), source=source),
            database_name=scope,
        )
        if embedded < expected:
            raise RuntimeError(
                f"Only {embedded} of {expected} turns were embedded; the rest "
                "cannot be found by search. Check the embedding endpoint and "
                "upload again with replace=true."
            )
    except Exception as exc:
        logger.exception(
            "Ingesting uploaded conversation %s into %s failed", transcript, scope
        )
        error = (str(exc) or type(exc).__name__)[:_MAX_ERROR_CHARS]
        failed = uploads_dal.fail_upload(upload, error=error)
        if failed is None:
            # Another attempt has the row now: what it describes is not ours.
            status = ConversationUploadStatus.FAILED.value
            raise IngestFailedError(
                {**upload, "status": status, "error": error}
            ) from exc
        _discard(failed)
        raise IngestFailedError(failed) from exc
    finished = uploads_dal.finish_ingest(upload, turns=len(turns))
    if finished is None:
        raise UploadLostError(scope, transcript)
    return finished


def _discard(upload: Mapping[str, Any]) -> None:
    """Delete what a failed ingest wrote; on failure the failed row stays listed."""
    try:
        delete_conversation_upload(str(upload["id"]), attempt=upload)
    except Exception:
        logger.exception(
            "Could not clear the failed upload %s/%s; it is kept so it can be deleted",
            upload.get("database_name"),
            upload.get("conversation_id"),
        )


def rebuild_conversation_graph(upload_id: str) -> dict[str, Any] | None:
    """Queue an upload's graph to be built again. ``None`` when there is no such upload.

    For a build that failed, or a graph built under settings since changed.
    The turns are not touched: they are what the build reads.
    """
    try:
        upload = uploads_dal.request_rebuild(upload_id)
    except UploadConflictError as exc:
        raise _conflict(exc) from exc
    if upload is not None:
        ingestion.trigger_conversation_graph_build()
    return upload


def _forget_graph(database_name: str, conversation_id: str) -> None:
    """Drop the graph and notes of a transcript about to be written differently.

    Both cite turns by index and quote what they said, so once a stored turn
    is edited, moved or gone they would, until a rebuild, send retrieval to
    the wrong turns or repeat text that was removed. None is better.
    """
    removed = uploads_dal.delete_conversation_graph(database_name, conversation_id)
    _forget_vectors(database_name, conversation_id, include_turns=False)
    logger.info(
        "Dropped %d graph node(s) of %s/%s before re-ingesting it",
        removed,
        database_name,
        conversation_id,
    )


def delete_conversation_upload(
    upload_id: str, *, attempt: Mapping[str, Any] | None = None
) -> DeletedUpload | None:
    """Delete an upload, its turns, its graph and their vectors.

    With *attempt*, only while the row is still that attempt: ``None`` once a
    later one, such as a replace, has taken it.

    The row is held first, so a replace cannot take it between the vectors and
    the rows and lose its own vectors to this delete, and the scope is shared
    throughout, so a reset cannot remove the row and let a new upload's vectors
    be the ones cleared. Vectors next. Clearing them twice is harmless, so a
    delete that fails part way leaves the upload ``deleting`` with its error,
    never rebuilt from what is left, and is retried by deleting again -- which
    needs the upload row, the only record of which transcript the vectors
    belong to, to still be there.
    """
    upload = uploads_dal.get_upload(upload_id)
    if upload is None:
        return None
    with share_scope(upload["database_name"]):
        return _delete(upload_id, attempt)


def _delete(upload_id: str, attempt: Mapping[str, Any] | None) -> DeletedUpload | None:
    try:
        held = uploads_dal.hold_for_delete(upload_id, attempt=attempt)
    except UploadConflictError as exc:
        raise _conflict(exc) from exc
    if held is None:
        return None
    try:
        with uploads_dal.holding_delete(held) as still_held:
            if not still_held:
                raise UploadInProgressError(
                    held["database_name"], held["conversation_id"]
                )
            _forget_vectors(
                held["database_name"], held["conversation_id"], include_turns=True
            )
            deleted = uploads_dal.delete_upload(held)
    except VectorCleanupError as exc:
        uploads_dal.fail_delete(held, error=str(exc)[:_MAX_ERROR_CHARS])
        raise
    if deleted is None:
        raise UploadInProgressError(held["database_name"], held["conversation_id"])
    return deleted


def _forget_vectors(
    database_name: str, conversation_id: str, *, include_turns: bool
) -> None:
    """Delete one transcript's vectors from each collection that holds them.

    Every collection is tried, then :class:`VectorCleanupError` is raised if
    any failed, so one that is down does not leave the others' vectors behind.
    """
    from auto_ontology.vdb import (
        get_conversation_semantic_vdb,
        get_conversation_vdb,
        get_one_hop_path_vdb,
    )

    collections = [
        ("graph", get_conversation_semantic_vdb),
        ("path", get_one_hop_path_vdb),
    ]
    if include_turns:
        collections.insert(0, ("turn", get_conversation_vdb))
    failed: list[str] = []
    for label, factory in collections:
        try:
            factory().delete_by_conversation(database_name, conversation_id)
        except Exception:
            logger.exception(
                "Could not delete the %s vectors of %s/%s",
                label,
                database_name,
                conversation_id,
            )
            failed.append(label)
    if failed:
        raise VectorCleanupError(
            f"Could not clear the {', '.join(failed)} vectors of {conversation_id!r} "
            f"in {database_name!r}; the upload and its turns are kept. Try again."
        )
