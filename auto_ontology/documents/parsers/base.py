# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The interface every parser implements."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from auto_ontology.documents.model import ParsedDocument


class DocumentParser(Protocol):
    """Reads one file into a :class:`ParsedDocument`.

    Raises a :class:`~auto_ontology.documents.errors.DocumentError` for
    anything wrong with the file. Never opens a URL found in it.
    """

    def parse(self, path: Path) -> ParsedDocument: ...
