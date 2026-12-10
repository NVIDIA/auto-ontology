# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for :mod:`auto_ontology.conversations.sources`.

The weight of this file is on one property: reading a chat log through the
source interface must produce exactly what calling
:func:`~auto_ontology.conversations.model.turns_from_sessions` produced
before it existed. Every BEAM score was measured through the old call, and
the comparison is only honest while the text reaching the embedder is the
same byte for byte -- a stripped space would change every vector in the
corpus and quietly invalidate the number, without failing anything.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from auto_ontology.conversations.model import turns_from_sessions
from auto_ontology.conversations.sources import SOURCE_REGISTRY, create_source


def _write(root: Path, conversation_id: str, sessions: list) -> None:
    directory = root / "conversations"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{conversation_id}.json").write_text(
        json.dumps({"conversation_id": conversation_id, "chat": sessions}),
        encoding="utf-8",
    )


#: A transcript with the cases that are not a tidy alternation: a run of
#: consecutive user messages, a date stated once and relied on later, and a
#: second sitting. A format change severe enough to matter shows up in at
#: least one of them.
_SESSIONS = [
    [
        {"role": "user", "content": "deadline?", "time_anchor": "March-15-2024"},
        {"role": "assistant", "content": "March 15."},
        {"role": "user", "content": "and"},
        {"role": "user", "content": "the budget?"},
        {"role": "system", "content": "ignore me"},
        {"role": "assistant", "content": "$40k."},
    ],
    [
        {"role": "user", "content": "still on track?"},
        {"role": "assistant", "content": "yes."},
    ],
]


def test_chat_matches_turns_from_sessions_exactly(tmp_path: Path) -> None:
    _write(tmp_path, "1", _SESSIONS)

    through_source = create_source("chat", tmp_path).get_turns("1")

    assert through_source == turns_from_sessions(_SESSIONS)


def test_read_returns_a_conversation_with_every_turn(tmp_path: Path) -> None:
    _write(tmp_path, "1", _SESSIONS)

    conversation = create_source("chat", tmp_path).read("1")

    assert conversation.conversation_id == "1"
    assert len(conversation) == len(turns_from_sessions(_SESSIONS))
    # Numbering runs across sittings, not within them: it is what "the turn
    # after this one" resolves against, and every citation is an index.
    assert [turn.index for turn in conversation.turns] == list(
        range(len(conversation.turns))
    )


def test_lists_conversations_without_reading_them(tmp_path: Path) -> None:
    _write(tmp_path, "2", _SESSIONS)
    _write(tmp_path, "1", _SESSIONS)

    assert create_source("chat", tmp_path).get_conversations() == ["1", "2"]


def test_missing_root_lists_nothing(tmp_path: Path) -> None:
    # An absent export is an empty one. Enumerating is the cheap call callers
    # make to decide whether there is work, and raising would make them guard
    # it before they can ask.
    assert create_source("chat", tmp_path / "absent").get_conversations() == []


@pytest.mark.parametrize("conversation_id", ["../secret", "a/b", "", ".", ".."])
def test_an_id_that_is_not_a_file_name_reads_nothing(
    tmp_path: Path, conversation_id: str
) -> None:
    """Ids arrive as a caller's argument and are interpolated into a path.

    ``../secret`` would read a file beside the export rather than in it, and
    the caller would get its contents back as a transcript.
    """
    _write(tmp_path, "1", _SESSIONS)
    (tmp_path / "secret.json").write_text('{"chat": []}', encoding="utf-8")

    with pytest.raises(ValueError, match="not a file name"):
        create_source("chat", tmp_path).get_turns(conversation_id)


def test_a_file_that_is_not_a_transcript_says_which_file(tmp_path: Path) -> None:
    # A bare KeyError names the key and not the file it was missing from.
    directory = tmp_path / "conversations"
    directory.mkdir(parents=True)
    (directory / "1.json").write_text('{"messages": []}', encoding="utf-8")

    with pytest.raises(ValueError, match="no 'chat' key"):
        create_source("chat", tmp_path).get_turns("1")


def test_unknown_source_names_the_known_ones(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown conversation source"):
        create_source("teams", tmp_path)


#: One constructor argument per registered source. Construction reads nothing,
#: so these need not point at anything real.
_CONSTRUCTED_WITH = {"app": "sales", "chat": "."}


def test_every_registered_source_reports_its_own_key() -> None:
    # The key and the instance must agree, or a caller logging
    # ``source.source`` reports a format it is not reading.
    assert set(_CONSTRUCTED_WITH) == set(SOURCE_REGISTRY)
    for key, argument in _CONSTRUCTED_WITH.items():
        assert create_source(key, argument).source == key
