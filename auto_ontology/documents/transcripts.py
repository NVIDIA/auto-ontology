# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Whether an uploaded text file is a chat transcript instead of a document."""

from __future__ import annotations

import json

from auto_ontology.conversations.transcript import is_transcript
from auto_ontology.documents.model import FileType
from auto_ontology.documents.parsers.json_file import load_json

__all__ = ["holds_transcript"]


def holds_transcript(raw: bytes, file_type: FileType) -> bool:
    """Whether *raw* is a transcript, which chat exports also save as txt or md.

    Raises :class:`InvalidFileError` for a json file that is not valid JSON. In
    the other two that is no fault: most of them are not JSON at all.
    """
    if file_type is FileType.JSON:
        return is_transcript(load_json(raw))
    try:
        text = raw.decode("utf-8-sig").lstrip()
        # Every transcript is an object or a list; prose is not worth parsing.
        return text.startswith(("{", "[")) and is_transcript(json.loads(text))
    except (ValueError, RecursionError):
        return False
