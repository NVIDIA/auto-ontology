# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The document write path: parse, chunk, store, embed, take over.

The counterpart of :mod:`auto_ontology.conversations.ingest` for an uploaded
file, run by the worker on a row it has claimed.

**A vector belongs to a chunk row.** Chunk ids are new on every attempt, so two
attempts at one document never write the same vector, and a vector whose chunk
row is gone is garbage whoever wrote it. All the cleanup here follows that rule.

**All or nothing.** A chunk the embedder refused fails the document. Indexing
the rest would leave a gap that a search cannot see and nobody is told about.
A failed replacement leaves the version it was to replace as it was.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from auto_ontology.dal.session import write_transaction
from auto_ontology.documents.embedding_rows import DocumentEmbeddingRowsOp
from auto_ontology.documents.errors import DocumentError, ParseFailedError
from auto_ontology.documents.model import Chunk, FileType
from auto_ontology.documents.sandbox import parse_file
from auto_ontology.utils import get_embed_params
from auto_ontology.utils.embedding import (
    SETTINGS_ERROR_ATTR,
    EmbedParams,
    batch_embed_chunks,
    stamp_embed_model,
)
from auto_ontology.vdb.records import to_vdb_records

if TYPE_CHECKING:
    from auto_ontology.dal.documents import FinishedDocument
    from auto_ontology.vdb.postgres import PostgresVDB

logger = logging.getLogger(__name__)

__all__ = ["UPLOAD_LOST", "run_document_ingest"]

UPLOAD_LOST = "Upload lost, please upload again."
#: How often a document is started. One that ends in an error is not started
#: again, so a second start means the process died, perhaps because of the file.
MAX_ATTEMPTS = 3
GAVE_UP = (
    f"Processing stopped unexpectedly {MAX_ATTEMPTS} times. The file may be too "
    "large or complex to read: split it, or save it again, and upload it."
)
_UNEXPECTED = "The document could not be processed. Please upload it again."


class _AttemptLost(Exception):
    """The row is no longer this attempt's: taken over, or deleted."""


def run_document_ingest(document: dict[str, Any], path: Path) -> dict[str, Any] | None:
    """Process the claimed *document*, whose file is at *path*.

    Returns the row as it ended, ``ready`` or ``failed``, or ``None`` when the
    attempt was lost and the row is someone else's to finish. The caller keeps
    the heartbeat going meanwhile, and deletes the file when a row is returned.
    """
    from auto_ontology.dal import documents as dal

    started = time.monotonic()
    chunk_ids: list[str] = []
    try:
        finished = _ingest(document, path, chunk_ids)
    except _AttemptLost:
        logger.warning("Document %s: this attempt was superseded", document["id"])
        _forget_vectors(chunk_ids)
        return None
    except DocumentError as exc:
        logger.warning("Document %s failed: %s", document["id"], exc)
        error = str(exc)
    except Exception:
        logger.exception("Document %s failed", document["id"])
        error = _UNEXPECTED
    else:
        _forget_vectors(finished.replaced_chunk_ids)
        logger.info(
            "Document %s ready: %d chunk(s) in %.1fs",
            document["id"],
            len(chunk_ids),
            time.monotonic() - started,
        )
        return finished.document

    failed = dal.fail_document(document, error=error)
    _forget_vectors([*chunk_ids, *(failed.chunk_ids if failed else ())])
    return failed.document if failed else None


def _ingest(
    document: dict[str, Any], path: Path, chunk_ids: list[str]
) -> FinishedDocument:
    """Every step up to the swap. *chunk_ids* gets the ids as they are assigned."""
    from auto_ontology.dal import documents as dal
    from auto_ontology.vdb import get_document_vdb

    if document["attempts"] > MAX_ATTEMPTS:
        raise DocumentError(GAVE_UP)
    if not path.exists():
        raise DocumentError(UPLOAD_LOST)
    parsed, chunks = parse_file(
        path, FileType(document["file_type"]), title=document["name"]
    )
    if not chunks:
        raise ParseFailedError("No text was found in the file.")
    if not dal.set_embedding(
        document,
        parser=parsed.parser,
        parser_version=parsed.parser_version,
        page_count=parsed.page_count,
        picture_count=parsed.picture_count,
        pictures_read=parsed.pictures_read,
        pictures_skipped=parsed.pictures_skipped,
    ):
        raise _AttemptLost

    # Left by an attempt whose process died before it could clean up.
    abandoned = [str(row["id"]) for row in dal.get_chunks(document["id"])]
    stored = [(str(uuid.uuid4()), chunk) for chunk in chunks]
    chunk_ids.extend(chunk_id for chunk_id, _ in stored)
    if not dal.store_chunks(document, stored):
        raise _AttemptLost
    _forget_vectors(abandoned)

    params = get_embed_params()
    rows = DocumentEmbeddingRowsOp(document)(stored).to_dict(orient="records")
    stamp_embed_model(rows, params)
    vdb = get_document_vdb()
    reused = _reuse_vectors(document, stored, rows, params, vdb)
    _embed_and_write(
        document,
        [row for row in rows if row["metadata"]["id"] not in reused],
        params,
        vdb,
    )
    finished = dal.finish_document(
        document,
        embedding_model=params.model_name,
        chunk_count=len(stored),
        chunks_reused=len(reused),
    )
    if finished is None:
        raise _AttemptLost
    return finished


def _reuse_vectors(
    document: Mapping[str, Any],
    stored: Sequence[tuple[str, Chunk]],
    rows: Sequence[dict[str, Any]],
    params: EmbedParams,
    vdb: PostgresVDB,
) -> set[str]:
    """Copy the vectors of unchanged chunks from the version being replaced.

    Returns the chunk ids that now have one. A vector made by another model is
    not comparable with this model's, so a model change reuses nothing.
    """
    from auto_ontology.dal import documents as dal

    if not document.get("replaces_id"):
        return set()
    replaced = dal.get_document(document["replaces_id"])
    if replaced is None or replaced["embedding_model"] != params.model_name:
        return set()
    old_ids = {
        row["content_hash"]: str(row["id"]) for row in dal.get_chunks(replaced["id"])
    }
    pairs = [
        (old_ids[chunk.content_hash], chunk_id)
        for chunk_id, chunk in stored
        if chunk.content_hash in old_ids
    ]
    if not pairs:
        return set()
    by_id = {row["metadata"]["id"]: row for row in rows}
    return vdb.copy_vectors(
        pairs, {new_id: _stored_metadata(by_id[new_id]) for _, new_id in pairs}
    )


def _stored_metadata(row: Mapping[str, Any]) -> dict[str, Any]:
    """The metadata an embedded *row* is stored with, for one that is copied.

    Made by the same function as a written row's, so the two cannot differ. It
    drops rows with no embedding, hence the stand-in.
    """
    stand_in = {**row, "metadata": {**row["metadata"], "embedding": [0.0]}}
    record = to_vdb_records([stand_in])[0][0]
    metadata = {"document_type": record["document_type"], **record["metadata"]}
    del metadata["embedding"]
    return metadata


def _embed_and_write(
    document: dict[str, Any],
    rows: list[dict[str, Any]],
    params: EmbedParams,
    vdb: PostgresVDB,
) -> None:
    """Embed *rows* and write them, raising unless every one of them got there."""
    from auto_ontology.dal import documents as dal

    written = 0
    for part in batch_embed_chunks(rows, params, label=str(document["id"])):
        missing = sum(not metadata.get("embedding") for metadata in part["metadata"])
        if missing:
            if part.attrs.get(SETTINGS_ERROR_ATTR):
                raise DocumentError(
                    "The embedding model refused the request, so the document was "
                    "not indexed. An administrator should check EMBED_ENDPOINT, "
                    "EMBED_API_KEY and EMBED_MODEL."
                )
            raise _not_embedded(missing, len(rows))
        records = to_vdb_records(part)
        # The answer holds only while the transaction keeps the row locked, so
        # the write is inside it. The embedding is not: it can take minutes, and
        # the lock would block the heartbeat.
        with write_transaction():
            if not dal.holds_document(document):
                raise _AttemptLost
            written += vdb.run(records, upsert=True)
    if written != len(rows):
        # An embed that returned nothing at all yields no part to check.
        raise _not_embedded(len(rows) - written, len(rows))


def _not_embedded(missing: int, total: int) -> DocumentError:
    return DocumentError(
        f"The embedding model returned nothing for {missing} of {total} passages, "
        "so the document was not indexed. Please upload it again later."
    )


def _forget_vectors(chunk_ids: Sequence[str]) -> None:
    """Delete the vectors of those *chunk_ids* whose row is gone.

    The rows are looked up rather than assumed gone: when the connection drops
    as the swap commits, the attempt looks lost while its document is ready, and
    those vectors are in use.

    Best effort. What is left behind can cost a search a slot but is never
    shown, because the text is read from the chunk row.
    """
    from auto_ontology.dal import documents as dal
    from auto_ontology.vdb import get_document_vdb

    if not chunk_ids:
        return
    try:
        kept = {str(row["id"]) for row in dal.get_chunks_by_ids(list(chunk_ids))}
        gone = [chunk_id for chunk_id in chunk_ids if chunk_id not in kept]
        get_document_vdb().delete_by_ids(gone)
    except Exception:
        logger.exception(
            "Could not delete the vectors of %d removed chunk(s)", len(chunk_ids)
        )
