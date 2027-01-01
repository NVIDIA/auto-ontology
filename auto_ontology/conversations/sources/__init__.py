# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Transcript formats, read into turns.

One module per format, selected by name through :func:`create_source`, in the
same arrangement as :mod:`auto_ontology.connectors`.
"""

from auto_ontology.conversations.sources.app import AppChatSource
from auto_ontology.conversations.sources.base import ConversationSource
from auto_ontology.conversations.sources.chat import ChatSource
from auto_ontology.conversations.sources.registry import SOURCE_REGISTRY, create_source
from auto_ontology.conversations.sources.slack import SlackSource
from auto_ontology.conversations.sources.slack_api import SlackApiSource

__all__ = [
    "SOURCE_REGISTRY",
    "AppChatSource",
    "ChatSource",
    "ConversationSource",
    "SlackApiSource",
    "SlackSource",
    "create_source",
]
