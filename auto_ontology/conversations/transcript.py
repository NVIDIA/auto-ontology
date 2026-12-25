# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Whether a JSON payload is a conversation transcript.

Two shapes are: ``{"chat": [[message, ...], ...]}``, sessions of messages, and
a flat list of messages, bare or under ``"messages"``. A message is an object
with ``role`` and ``content``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from auto_ontology.conversations.model import ASSISTANT_ROLES, USER_ROLES

__all__ = ["has_transcript_shape", "is_transcript"]


def has_transcript_shape(payload: Any) -> bool:
    """Whether *payload* is laid out as a transcript, whoever speaks in it."""
    return _sessions(payload) is not None


def is_transcript(payload: Any) -> bool:
    """Whether *payload* is a transcript in which a user or assistant speaks."""
    return any(
        _speaks(message) for session in _sessions(payload) or () for message in session
    )


def _sessions(payload: Any) -> list[Sequence[Mapping[str, Any]]] | None:
    if isinstance(payload, Mapping) and "chat" in payload:
        sessions = payload["chat"]
        if not isinstance(sessions, list):
            return None
    else:
        sessions = [
            payload.get("messages") if isinstance(payload, Mapping) else payload
        ]
    return sessions if all(map(_is_message_list, sessions)) else None


def _is_message_list(value: Any) -> bool:
    # ``content`` must be present, and may be empty: a message that said
    # nothing is still a message, a message without the field is a broken one.
    return (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes))
        and all(
            isinstance(message, Mapping) and "role" in message and "content" in message
            for message in value
        )
    )


def _speaks(message: Mapping[str, Any]) -> bool:
    role = message["role"]
    return (
        isinstance(role, str) and role.strip().lower() in USER_ROLES | ASSISTANT_ROLES
    )
