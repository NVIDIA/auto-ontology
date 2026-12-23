# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Select a conversation source by name.

The counterpart of
:func:`auto_ontology.connectors.registry.create_connector`, with one
difference worth stating because it is the whole reason this package exists:
a connector's identity is discovered, read off the connection string's scheme,
while a transcript's has to be declared. There is nothing in a JSON file of
messages that says whether its speakers are roles or people.
"""

from __future__ import annotations

from typing import Any

from auto_ontology.conversations.sources.app import AppChatSource
from auto_ontology.conversations.sources.base import ConversationSource
from auto_ontology.conversations.sources.chat import ChatSource
from auto_ontology.conversations.sources.slack import SlackSource
from auto_ontology.conversations.sources.slack_api import SlackApiSource

__all__ = ["SOURCE_REGISTRY", "create_source"]

#: Every transcript format that can be read, by the name callers pass.
SOURCE_REGISTRY: dict[str, type[ConversationSource]] = {
    "app": AppChatSource,
    "chat": ChatSource,
    "slack": SlackSource,
    "slack_live": SlackApiSource,
}


def create_source(source: str, *args: Any, **kwargs: Any) -> ConversationSource:
    """Build the source named *source* from the arguments its class takes.

    ``create_source("chat", root)`` reads a file export under *root*;
    ``create_source("app", database_name)`` reads the app's chat history for
    one database; ``create_source("slack_live", channel_sync_id)`` reads a
    channel a sync has fetched from Slack.
    """
    source_class = SOURCE_REGISTRY.get(source.strip().lower())
    if source_class is None:
        known = ", ".join(sorted(SOURCE_REGISTRY))
        raise ValueError(f"Unknown conversation source {source!r}. Known: {known}.")
    return source_class(*args, **kwargs)
