# SPDX-FileCopyrightText: Copyright (c) 2026, andersonlin
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve UI-managed file databases within the deployment's shared source directory."""

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlsplit


def is_file_database(kind: object) -> bool:
    return isinstance(kind, str) and kind.strip().lower() in ("duckdb", "sqlite")


def file_connections_dir() -> Path:
    return Path(os.environ.get("FILE_CONNECTIONS_DIR") or "/data/connections").resolve()


def managed_file_path(url: str) -> Path:
    relative = Path(unquote(urlsplit(url).path.removeprefix("/")))
    root = file_connections_dir()
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Use a relative path within the shared database directory.")
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Use a relative path within the shared database directory.")
    if not path.is_file():
        raise ValueError("Database file not found in the shared database directory.")
    return path


@dataclass(frozen=True)
class SharedFile:
    """An operator-managed source, which can be replaced at the same path."""

    path: Path
    opened: os.stat_result

    @classmethod
    def from_path(cls, path: Path) -> "SharedFile | None":
        if path.is_relative_to(file_connections_dir() / ".uploads"):
            return None  # Uploaded snapshots already have content-addressed paths.
        return cls(path, path.stat())

    def check_unchanged(self) -> None:
        current = self.path.stat()
        if (
            not os.path.samestat(self.opened, current)
            or self.opened.st_size != current.st_size
            or self.opened.st_mtime_ns != current.st_mtime_ns
            or self.opened.st_ctime_ns != current.st_ctime_ns
        ):
            raise ValueError(
                "Shared database file changed during use. Retry with the current file."
            )

    def digest(self) -> str:
        self.check_unchanged()
        with self.path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        self.check_unchanged()
        return digest
