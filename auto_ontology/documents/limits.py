# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Every cap on an upload, each read from the environment when asked for."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path


#: What a pdf page may take on average, several being read at once. A page full
#: of figures was measured at 3 to 4 seconds with four at once; the rest is for a
#: reader that is slow or over its quota. One that is down ends the reading itself.
_SECONDS_PER_PAGE = 15


def _positive(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    value = int(raw)
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {raw!r}")
    return value


def max_upload_bytes() -> int:
    return _positive("DOCUMENTS_MAX_UPLOAD_BYTES", 50 * 1024 * 1024)


def max_pdf_pages() -> int:
    return _positive("DOCUMENTS_MAX_PDF_PAGES", 500)


def max_chunks() -> int:
    return _positive("DOCUMENTS_MAX_CHUNKS", 2000)


def max_pictures() -> int:
    """Pictures read per Office file; the rest are skipped and counted."""
    return _positive("DOCUMENTS_MAX_PICTURES", 100)


def min_picture_pixels() -> int:
    """Shortest side, in pixels, below which a picture is taken for an icon."""
    return _positive("DOCUMENTS_MIN_PICTURE_PIXELS", 100)


def parse_timeout_seconds(pages: int = 0) -> int:
    """How long reading one file may take: longer for a pdf of many *pages*."""
    return max(
        _positive("DOCUMENTS_PARSE_TIMEOUT_SECONDS", 1800), pages * _SECONDS_PER_PAGE
    )


def parse_memory_bytes() -> int:
    return _positive("DOCUMENTS_PARSE_MEMORY_BYTES", 4 * 1024 * 1024 * 1024)


def tmp_dir() -> Path:
    """Where uploads wait while they are processed."""
    configured = os.environ.get("DOCUMENTS_TMP_DIR", "").strip()
    if configured:
        return Path(configured)
    return Path(tempfile.gettempdir()) / "auto-ontology-documents"
