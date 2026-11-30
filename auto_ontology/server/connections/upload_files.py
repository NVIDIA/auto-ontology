# SPDX-FileCopyrightText: Copyright (c) 2026, andersonlin
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Manage immutable database snapshots shared by the API and ingestion workers."""

import errno
import fcntl
import logging
import os
import re
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from pathlib import Path
from typing import Any, Literal
from urllib.parse import unquote, urlsplit

from pydantic import BaseModel

from auto_ontology.connectors.file_database import (
    file_connections_dir,
    is_file_database,
)
from auto_ontology.connectors.registry import parse_connection_strings
from auto_ontology.dal.connections import list_connections_for_cleanup

logger = logging.getLogger(__name__)

DIGEST = re.compile(r"[a-f0-9]{64}")


class RetainedUpload(BaseModel):
    file_path: str
    kind: Literal["sqlite", "duckdb"]
    size: int
    modified_at: float


class CleanupResult(BaseModel):
    removed: list[str]
    already_missing: list[str]
    in_use: list[str]
    failed: list[str]


def upload_directory() -> Path:
    return file_connections_dir() / ".uploads"


def storage_enabled() -> bool:
    uploads = upload_directory()
    return (
        os.getenv("DATABASE_UPLOADS_ENABLED", "true").lower() != "false"
        and uploads.is_dir()
        and not uploads.is_symlink()
    )


@contextmanager
def upload_lock() -> Iterator[None]:
    # Coordinate catalog writes and file removal across API processes on the volume.
    with (upload_directory() / ".lifecycle.lock").open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        yield


def file_save_lock(connection: dict[str, Any]) -> AbstractContextManager[None]:
    if is_file_database(connection.get("type")) and connection.get("file_path"):
        path = (file_connections_dir() / str(connection["file_path"]).strip()).resolve()
        if path.is_relative_to(upload_directory()):
            return upload_lock()
    return nullcontext()


def database_kind(path: Path) -> Literal["sqlite", "duckdb"] | None:
    with path.open("rb") as stream:
        header = stream.read(16)
    if header == b"SQLite format 3\x00":
        return "sqlite"
    if header[8:12] == b"DUCK":
        return "duckdb"
    return None


def referenced_files() -> set[Path]:
    root = file_connections_dir()
    paths = {
        (root / str(conn["file_path"]).strip()).resolve()
        for conn in list_connections_for_cleanup()
        if is_file_database(conn.get("type")) and conn.get("file_path")
    }
    for url in parse_connection_strings(os.getenv("CONNECTION_STRINGS", "")):
        if url.startswith(("sqlite+file:///", "duckdb+file:///")):
            paths.add((root / unquote(urlsplit(url).path[1:])).resolve())
        elif url.startswith("sqlite:"):
            paths.add(Path(unquote(urlsplit(url).path)).resolve())
        elif url.startswith("duckdb://"):
            paths.add(Path(url.removeprefix("duckdb://")).resolve())
    return paths


def retained_uploads() -> list[RetainedUpload]:
    if not storage_enabled():
        return []
    uploads = upload_directory()
    results = []
    in_use = None
    for directory in uploads.iterdir():
        if (
            not DIGEST.fullmatch(directory.name)
            or directory.is_symlink()
            or not directory.is_dir()
        ):
            continue
        try:
            for path in directory.iterdir():
                if path.is_symlink() or not path.is_file():
                    continue
                if in_use is None:
                    in_use = referenced_files()
                if path in in_use:
                    continue
                try:
                    kind = database_kind(path)
                    stat = path.stat()
                except FileNotFoundError:
                    continue
                if kind:
                    results.append(
                        RetainedUpload(
                            file_path=path.relative_to(uploads.parent).as_posix(),
                            kind=kind,
                            size=stat.st_size,
                            modified_at=stat.st_mtime,
                        )
                    )
        except FileNotFoundError:
            continue  # A cleanup removed the directory during the scan.
    return sorted(results, key=lambda item: (-item.modified_at, item.file_path))


def cleanup_uploads(file_paths: list[str]) -> CleanupResult:
    """Remove unused snapshots and report what happened to each requested path."""
    uploads = upload_directory()
    targets = []
    for value in dict.fromkeys(file_paths):
        parts = value.split("/")
        if (
            len(parts) != 3
            or parts[0] != ".uploads"
            or not DIGEST.fullmatch(parts[1])
            or parts[2] in ("", ".", "..")
            or "\\" in parts[2]
            or "\x00" in parts[2]
        ):
            raise ValueError("Invalid uploaded database path.")
        targets.append((value, uploads / parts[1] / parts[2]))
    with upload_lock():
        in_use = referenced_files()
        result = CleanupResult(removed=[], already_missing=[], in_use=[], failed=[])
        deletable = []
        for value, path in targets:
            try:
                if path.parent.is_symlink() or path.is_symlink():
                    raise ValueError("Invalid uploaded database path.")
                if path in in_use:
                    result.in_use.append(value)
                elif not path.exists():
                    result.already_missing.append(value)
                elif path.is_file() and database_kind(path):
                    deletable.append((value, path))
                else:
                    raise ValueError("Invalid uploaded database path.")
            except OSError:
                logger.exception("Cannot inspect a selected database file")
                result.failed.append(value)
        for value, path in deletable:
            try:
                path.unlink()
            except FileNotFoundError:
                result.already_missing.append(value)
            except OSError:
                logger.exception("Cannot remove a selected database file")
                result.failed.append(value)
            else:
                result.removed.append(value)
                try:
                    path.parent.rmdir()
                except OSError as exc:
                    if exc.errno not in (errno.ENOENT, errno.ENOTEMPTY):
                        logger.warning(
                            "Could not remove an empty upload directory", exc_info=True
                        )
    return result
