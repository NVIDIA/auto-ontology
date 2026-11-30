# SPDX-FileCopyrightText: Copyright (c) 2026, andersonlin
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve UI-managed file databases within the deployment's shared source directory."""

import os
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
