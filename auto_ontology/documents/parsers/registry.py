# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Which parser reads which file type.

Modules are imported on use: the Office and pdf libraries are slow to load and
the API server never parses.
"""

from __future__ import annotations

from importlib import import_module

from auto_ontology.documents.model import FileType
from auto_ontology.documents.parsers.base import DocumentParser

_PARSERS: dict[FileType, tuple[str, str]] = {
    FileType.DOCX: ("office", "DoclingParser"),
    FileType.PPTX: ("office", "DoclingParser"),
    FileType.HTML: ("office", "DoclingParser"),
    FileType.PDF: ("pdf", "PdfParser"),
    FileType.TXT: ("text", "TextParser"),
    FileType.MD: ("text", "TextParser"),
    FileType.JSON: ("json_file", "JsonParser"),
}


def create_parser(file_type: FileType) -> DocumentParser:
    """The parser for *file_type*, constructed as ``Parser(file_type)``."""
    module, name = _PARSERS[file_type]
    return getattr(import_module(f"{__package__}.{module}"), name)(file_type)
