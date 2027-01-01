# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Whether an uploaded text file is a chat transcript instead of a document."""

from __future__ import annotations

import json
from typing import Any

from auto_ontology.conversations.transcript import (
    is_transcript,
    resembles_transcript,
)
from auto_ontology.documents.errors import InvalidFileError
from auto_ontology.documents.model import FileType
from auto_ontology.documents.parsers.json_file import load_json

__all__ = ["holds_transcript"]

_UNREAD_CHAT = (
    "This looks like a chat, but not in a format that can be read. It was not "
    "uploaded, because everyone can search a document and a chat is private. "
    "Save it as a 'messages' list, where every message has 'role' and "
    "'content', and upload it again."
)


def holds_transcript(raw: bytes, file_type: FileType) -> bool:
    """Whether *raw* is a transcript, which chat exports also save as txt or md.

    Raises :class:`InvalidFileError` for a json file that is not valid JSON. In
    the other two that is no fault: most of them are not JSON at all. Raises it
    too for a chat in a shape that is not read, which must not become a document.
    """
    if file_type is FileType.JSON:
        return _is_transcript(load_json(raw))
    try:
        text = raw.decode("utf-8-sig").lstrip()
        # Every transcript is an object or a list; prose is not worth parsing.
        if not text.startswith(("{", "[")):
            return False
        payload = json.loads(text)
    except (ValueError, RecursionError):
        return False
    return _is_transcript(payload)


def _is_transcript(payload: Any) -> bool:
    if is_transcript(payload):
        return True
    if resembles_transcript(payload):
        raise InvalidFileError(_UNREAD_CHAT)
    return False
