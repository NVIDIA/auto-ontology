# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small Office files, built when a test needs one."""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image


def png(width: int, height: int) -> io.BytesIO:
    stream = io.BytesIO()
    Image.new("1", (width, height)).save(stream, "PNG")
    stream.seek(0)
    return stream


def save(document: object, path: Path) -> Path:
    document.save(str(path))
    return path
