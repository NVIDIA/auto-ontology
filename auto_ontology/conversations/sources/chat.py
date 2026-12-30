# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Two-party chat logs: a user asks, an assistant answers.

The format BEAM ships and the one every assistant transcript arrives in. Its
defining property is that the speaker is a *role* rather than a person, and
that there are exactly two of them, alternating -- which is what lets a turn
be a question and an answer rather than a list of messages.

The pairing itself lives in :mod:`auto_ontology.conversations.model` and is
not repeated here. This module is the thin part: find the file, read the
sessions out of it, and hand them over. Keeping the pairing where it is
matters more than tidiness -- it is the code every BEAM measurement was taken
through, and re-implementing it behind a new interface would put a silent
rewrite underneath a number we compare against.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from auto_ontology.conversations.model import Turn, turns_from_sessions
from auto_ontology.conversations.sources.base import ConversationSource

__all__ = ["ChatSource"]

#: Transcripts live one JSON file per conversation, named for it. The same
#: layout BEAM's download writes and the one the eval reads back.
_SUBDIR = "conversations"


class ChatSource(ConversationSource):
    """``<root>/conversations/<id>.json``, each holding role-tagged sessions."""

    def __init__(self, root: str | Path) -> None:
        #: Where the exported transcripts live: the one piece of
        #: deployment-specific information a file export needs.
        self.root = Path(root)

    @property
    def source(self) -> str:
        return "chat"

    def get_conversations(self) -> list[str]:
        directory = self.root / _SUBDIR
        if not directory.is_dir():
            return []
        return sorted(path.stem for path in directory.glob("*.json"))

    def get_turns(self, conversation_id: str) -> list[Turn]:
        payload = self._payload(conversation_id)
        sessions = payload.get("chat")
        if sessions is None:
            # A file that parsed but holds something else: an export of the
            # wrong shape, or the wrong file under the right name. Said here
            # rather than left as a KeyError, which names the key and not the
            # file it was missing from.
            raise ValueError(
                f"conversation {conversation_id!r} has no 'chat' key: "
                f"{self._path(conversation_id)} is not a chat transcript"
            )
        return turns_from_sessions(_sessions(sessions))

    def _path(self, conversation_id: str) -> Path:
        """Where *conversation_id* lives, if it names a file in the export.

        Ids reach here from a caller's argument -- a CLI, a request, a job
        row -- and are interpolated into a path, so one containing ``..`` or
        a separator would read a file outside the export. Only a bare name is
        accepted: these ids come from :meth:`get_conversations`, which returns
        file stems, so nothing legitimate has either in it.
        """
        if conversation_id != Path(conversation_id).name or conversation_id in (
            "",
            ".",
            "..",
        ):
            raise ValueError(
                f"conversation id {conversation_id!r} is not a file name: "
                "ids name one transcript in the export and cannot point out of it"
            )
        return self.root / _SUBDIR / f"{conversation_id}.json"

    def _payload(self, conversation_id: str) -> dict[str, Any]:
        return json.loads(self._path(conversation_id).read_text(encoding="utf-8"))


def _sessions(chat: list[Any]) -> list[list[Any]]:
    """*chat* as a list of sessions, each a list of messages.

    A chat is usually that already. BEAM's 10M chats are nested deeper: a
    list of groups keyed ``plan-<n>``, each plan a list of batches, each
    batch holding ``turns``, a list of message lists. A batch is one sitting
    there, as a session is elsewhere, so it becomes one session. Every group
    carries every plan key with only its own filled, the rest empty.
    """
    if not chat or not all(isinstance(group, dict) for group in chat):
        return chat
    sessions: list[list[Any]] = []
    for group in chat:
        for name in sorted(group, key=_plan_number):
            for batch in group[name] or []:
                sessions.append(
                    [message for turn in batch.get("turns") or [] for message in turn]
                )
    return sessions


def _plan_number(name: str) -> int:
    digits = name.rpartition("-")[2]
    return int(digits) if digits.isdigit() else 0
