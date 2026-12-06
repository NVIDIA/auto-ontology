# SPDX-FileCopyrightText: Copyright (c) 2026, andersonlin
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Receive a standalone database snapshot into the shared upload volume."""

import errno
import hashlib
import os
import logging
from pathlib import Path
from typing import Literal

import anyio
import jwt
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from auto_ontology.connectors.file_database import file_connections_dir
from auto_ontology.infra.auth_settings import signing_key
from auto_ontology.server.connections import upload_files
from auto_ontology.connectors.connection_string_factory import build_connection_string
from auto_ontology.connectors.sqlite import SQLiteDatabase
from auto_ontology.connectors.duckdb import DuckDBDatabase

logger = logging.getLogger(__name__)
MAX_UPLOAD_BYTES = 1024**3


def require_file_grant(request: Request) -> None:
    """Verify the frontend checked permission for this exact method and route."""
    try:
        key = signing_key(b"auto-ontology:connection-uploads:v1")
    except ValueError as exc:
        raise HTTPException(503, str(exc)) from exc
    try:
        jwt.decode(
            request.headers.get("x-auto-ontology-upload-grant", ""),
            key,
            algorithms=["HS256"],
            issuer="auto-ontology-frontend",
            audience=f"{request.method} {request.url.path.rstrip('/')}",
            options={"require": ["exp", "iat", "sub", "aud", "iss"]},
        )
    except jwt.InvalidTokenError as exc:
        raise HTTPException(
            403,
            "The connection permission grant is missing or invalid. Verify the "
            "shared authentication secret on the frontend and API.",
        ) from exc


router = APIRouter(dependencies=[Depends(require_file_grant)])


class UploadedDatabase(BaseModel):
    file_path: str


def _publish(source: Path, root: Path, kind: str, digest: str) -> str:
    if upload_files.database_kind(source) != kind:
        raise HTTPException(422, "File format does not match the selected database.")
    try:
        url = build_connection_string(
            {"type": kind, "file_path": str(source.relative_to(root))}
        )
        driver = SQLiteDatabase if kind == "sqlite" else DuckDBDatabase
        with driver(url, staging_path=source) as connector:
            connector.get_tables()
    except Exception as exc:
        raise HTTPException(
            422, "The uploaded database catalog could not be read."
        ) from exc

    with upload_files.upload_lock():
        directory = source.parent.parent / digest
        directory.mkdir(exist_ok=True)
        target = directory / source.name
        try:
            os.link(source, target)
        except FileExistsError:
            # The same filename and digest already identify these exact bytes.
            pass
    return str(target.relative_to(root))


@router.post(
    "/connections/uploads",
    status_code=201,
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "application/octet-stream": {
                    "schema": {"type": "string", "format": "binary"}
                }
            },
        }
    },
)
async def upload_database(
    request: Request, kind: Literal["duckdb", "sqlite"], filename: str, size: int
) -> UploadedDatabase:
    """Upload a database snapshot and return the file_path used for testing and saving."""
    if (
        request.headers.get("content-type", "").split(";")[0]
        != "application/octet-stream"
    ):
        raise HTTPException(415, "Send the database as application/octet-stream.")
    if size > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Database uploads are limited to 1 GiB.")
    if size <= 0:
        raise HTTPException(422, "Choose a non-empty database file.")
    if (
        not filename.strip()
        or filename != filename.strip()
        or Path(filename).name != filename
        or "\\" in filename
        or Path(filename).stem in {".", ".."}
        or len(filename.encode()) > 255
        or any(ord(char) < 32 for char in filename)
    ):
        raise HTTPException(422, "Invalid database filename.")

    root = await run_in_threadpool(file_connections_dir)
    uploads = root / ".uploads"
    if not await run_in_threadpool(upload_files.storage_enabled):
        raise HTTPException(503, "Shared database upload storage is not configured.")
    try:
        staging = upload_files.stage_upload(uploads, size)
        directory = await run_in_threadpool(staging.__enter__)
        try:
            source = directory / filename
            digest = hashlib.sha256()
            received = 0
            async with await anyio.open_file(source, "xb") as output:
                async for chunk in request.stream():
                    received += len(chunk)
                    if received > size:
                        raise HTTPException(
                            422, "Uploaded byte count differs from the file size."
                        )
                    digest.update(chunk)
                    await output.write(chunk)
            if received != size:
                raise HTTPException(
                    422, "Uploaded byte count differs from the file size."
                )
            path = await run_in_threadpool(
                _publish, source, root, kind, digest.hexdigest()
            )
            return UploadedDatabase(file_path=path)
        finally:
            with anyio.CancelScope(shield=True):
                await run_in_threadpool(staging.__exit__, None, None, None)
    except OSError as exc:
        if exc.errno in (errno.ENOSPC, errno.EDQUOT):
            raise HTTPException(507, "Database upload storage is full.") from exc
        raise HTTPException(
            503, "Cannot write to shared database upload storage."
        ) from exc


class CleanupRequest(BaseModel):
    file_paths: list[str]


@router.get("/connections/uploads")
def list_retained_uploads() -> list[upload_files.RetainedUpload]:
    """List reusable uploaded databases which have no configured connection."""
    try:
        return upload_files.retained_uploads()
    except Exception as exc:
        logger.exception("Failed to list unused database uploads")
        raise HTTPException(503, "Could not load retained database files.") from exc


@router.post("/connections/uploads/cleanup")
def clean_uploaded_files(body: CleanupRequest) -> upload_files.CleanupResult:
    """Remove selected unused uploads and report files protected by a connection."""
    if not upload_files.storage_enabled():
        raise HTTPException(503, "Shared database upload storage is not configured.")
    try:
        return upload_files.cleanup_uploads(body.file_paths)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        logger.exception("Failed to clean up database uploads")
        raise HTTPException(
            503, "Could not clean up uploaded files. Please retry."
        ) from exc
