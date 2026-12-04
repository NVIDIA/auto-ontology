# SPDX-FileCopyrightText: Copyright (c) 2026, andersonlin
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve UI-managed file databases within the deployment's shared source directory."""

import hashlib
import os
import re
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from urllib.parse import unquote, urlsplit


def is_file_database(kind: object) -> bool:
    return isinstance(kind, str) and kind.strip().lower() in ("duckdb", "sqlite")


def resolve_source_path(path: Path) -> Path:
    try:
        return path.resolve()
    except (OSError, RuntimeError) as exc:
        raise ValueError("Could not resolve the database source path.") from exc


def file_connections_dir() -> Path:
    return resolve_source_path(
        Path(os.environ.get("FILE_CONNECTIONS_DIR") or "/data/connections")
    )


def managed_file_paths(url: str, root: Path) -> tuple[Path, Path]:
    """Resolve the configured name and target without opening any file."""
    relative = Path(unquote(urlsplit(url).path.removeprefix("/")))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Use a relative path within the shared database directory.")
    requested = root / relative
    path = resolve_source_path(requested)
    if not path.is_relative_to(root):
        raise ValueError("Use a relative path within the shared database directory.")
    return requested, path


def managed_file_source(
    url: str, *, staging_path: Path | None = None
) -> tuple[Path, "SharedFile | None"]:
    root = file_connections_dir()
    requested, path = managed_file_paths(url, root)
    if not path.is_file():
        raise ValueError("Database file not found in the shared database directory.")
    if staging_path is not None and path == staging_path:
        return (
            path,
            None,
        )  # Only the upload receiver supplies its leased temporary path.
    uploads = root / ".uploads"
    expected_digest = None
    if path.is_relative_to(uploads) or requested.is_relative_to(uploads):
        canonical = path.relative_to(root).parts
        published = (
            len(canonical) == 3
            and canonical[0] == ".uploads"
            and re.fullmatch(r"[a-f0-9]{64}", canonical[1])
        )
        if not published or (requested.is_relative_to(uploads) and requested != path):
            raise ValueError(
                "Select a published database upload in the connection wizard."
            )
        expected_digest = canonical[1]
    # An operator-controlled alias can change targets, even if its current
    # target is an immutable upload. Keep verifying the alias on use.
    shared = SharedFile(
        requested, path, path.stat(), url.startswith("sqlite+file:///"), expected_digest
    )
    if expected_digest:
        shared.digest()  # Verify the published bytes before either driver opens them.
    else:
        shared.check_unchanged()
    return path, shared


@dataclass(frozen=True)
class SharedFile:
    """A managed source identified by the opened file and its verified bytes."""

    requested: Path
    path: Path
    opened: os.stat_result
    sqlite: bool
    expected_digest: str | None = None

    def check_unchanged(self) -> None:
        if self.sqlite:
            for suffix in ("-wal", "-journal"):
                sidecar = Path(str(self.path) + suffix)
                try:
                    if sidecar.stat().st_size:
                        raise ValueError(
                            "Use a standalone SQLite snapshot. Close the writer or export a backup first."
                        )
                except FileNotFoundError:
                    pass
        current = self.path.stat()
        if (
            resolve_source_path(self.requested) != self.path
            or not os.path.samestat(self.opened, current)
            or self.opened.st_size != current.st_size
            or self.opened.st_mtime_ns != current.st_mtime_ns
            or self.opened.st_ctime_ns != current.st_ctime_ns
        ):
            raise ValueError(
                "Shared database file changed during use. Retry with the current file."
            )

    @cached_property
    def _content_hash(self) -> str:
        with self.path.open("rb") as source:
            return hashlib.file_digest(source, "sha256").hexdigest()

    def digest(self) -> str:
        self.check_unchanged()
        digest = self._content_hash
        self.check_unchanged()
        if self.expected_digest and digest != self.expected_digest:
            raise ValueError(
                "The uploaded snapshot no longer matches its published version."
            )
        return digest

    def revision_digest(self) -> str | None:
        digest = self.digest()
        # Canonical uploads already encode the digest in their saved relative path.
        return None if self.expected_digest and self.requested == self.path else digest
