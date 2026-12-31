# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Every cap on an upload, and where uploads wait."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_PDF_PAGES = 500
#: Passages a document is cut into.
MAX_CHUNKS = 2000

#: Pictures read per Office file; the rest are skipped and counted.
MAX_PICTURES = 100
#: Shortest side, in pixels, below which a picture is taken for an icon.
MIN_PICTURE_PIXELS = 100

#: What the process that reads one file may take. A pdf and one other file can
#: be read at the same time, and the memory of both counts towards the pod's.
PARSE_TIMEOUT_SECONDS = 30 * 60
PARSE_MEMORY_BYTES = 4 * 1024 * 1024 * 1024

#: What a pdf page may take on average, several being read at once. A page full
#: of figures was measured at 3 to 4 seconds with four at once; the rest is for a
#: reader that is slow or over its quota. One that is down ends the reading itself.
_SECONDS_PER_PAGE = 15


def parse_timeout_seconds(pages: int = 0) -> int:
    """How long reading one file may take: longer for a pdf of many *pages*."""
    return max(PARSE_TIMEOUT_SECONDS, pages * _SECONDS_PER_PAGE)


def megabytes(size: int) -> str:
    """*size* in bytes as a message gives it: ``50 MB``."""
    return f"{size / (1024 * 1024):g} MB"


def processing_dir() -> Path:
    """Where uploads wait while they are processed."""
    configured = os.environ.get("DOCUMENTS_PROCESSING_DIR", "").strip()
    if configured:
        return Path(configured)
    return Path(tempfile.gettempdir()) / "auto-ontology-documents"
