# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Whether a JSON payload is a conversation transcript.

Two shapes are: ``{"chat": [[message, ...], ...]}``, sessions of messages, and
a flat list of messages, bare or under ``"messages"``. A message is an object
with ``role`` and ``content``.

A file can also be a chat in a shape that is not read, such as an export of
another app. :func:`resembles_transcript` finds those, as they are as private.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from auto_ontology.conversations.model import ASSISTANT_ROLES, USER_ROLES

__all__ = ["has_transcript_shape", "is_transcript", "resembles_transcript"]

#: Where the chat exports of other apps keep a conversation's messages.
_MESSAGE_FIELDS = ("chat", "messages", "chat_messages", "mapping", "contents")

#: What the messages of those exports call their words.
_WORDS_FIELDS = ("content", "text", "parts")


def has_transcript_shape(payload: Any) -> bool:
    """Whether *payload* is laid out as a transcript, whoever speaks in it."""
    return _sessions(payload) is not None


def is_transcript(payload: Any) -> bool:
    """Whether *payload* is a transcript in which a user or assistant speaks."""
    return any(
        _speaks(message) for session in _sessions(payload) or () for message in session
    )


def resembles_transcript(payload: Any) -> bool:
    """Whether *payload* holds what a user or assistant said, in a known shape.

    True for a transcript with a broken message in it, for a list of
    conversations, and for the shapes ChatGPT, Claude, the Gemini API and
    ShareGPT use. Only the places where a chat has its messages are looked at,
    so a document that quotes one deeper down, as an API description does, is
    not taken for a chat.
    """
    conversations = [payload]
    if isinstance(payload, Mapping):
        conversations += _items(payload.get("conversations"))
    else:
        conversations += _items(payload)
    return any(
        _says_something(message)
        for conversation in conversations
        for message in _messages(conversation)
    )


def _messages(conversation: Any) -> Iterator[Any]:
    """Whatever is where *conversation*'s messages would be, sessions opened."""
    fields = (
        [conversation.get(name) for name in _MESSAGE_FIELDS]
        if isinstance(conversation, Mapping)
        else [conversation]
    )
    for field in fields:
        for item in _items(field):
            yield from item if isinstance(item, list) else [item]
    if isinstance(conversation, Mapping):
        # ShareGPT's. Only here, as a payment also has a "from" and a "value".
        for item in _items(conversation.get("conversations")):
            if isinstance(item, Mapping) and "value" in item:
                yield {"role": item.get("from"), "content": item["value"]}


def _items(value: Any) -> list[Any]:
    """The members of a list, or of an object that maps ids to them."""
    if isinstance(value, Mapping):
        return list(value.values())
    return value if isinstance(value, list) else []


def _says_something(message: Any) -> bool:
    """Whether *message* has a speaker who is a user or assistant, and words."""
    if not isinstance(message, Mapping):
        return False
    if isinstance(message.get("message"), Mapping):
        message = message["message"]
    author = message.get("author")
    speakers = (
        message.get("role"),
        message.get("sender"),
        author.get("role") if isinstance(author, Mapping) else author,
    )
    return any(name in message for name in _WORDS_FIELDS) and any(
        map(_is_speaker, speakers)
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
    return _is_speaker(message["role"])


def _is_speaker(role: Any) -> bool:
    return (
        isinstance(role, str) and role.strip().lower() in USER_ROLES | ASSISTANT_ROLES
    )
