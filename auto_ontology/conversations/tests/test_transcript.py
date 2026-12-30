# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from auto_ontology.conversations.transcript import (
    has_transcript_shape,
    is_transcript,
    resembles_transcript,
)

ASKED = {"role": "user", "content": "How long are invoices kept?"}


@pytest.mark.parametrize(
    "payload",
    [
        {"chat": [[ASKED], []]},
        {"messages": [ASKED]},
        [{"role": "system", "content": "Be brief."}, ASKED],
        [{"role": " Human ", "content": ""}],
    ],
)
def test_a_transcript_is_recognised(payload: object) -> None:
    assert is_transcript(payload)


@pytest.mark.parametrize(
    "payload",
    [
        None,
        "user",
        42,
        {},
        [],
        {"chat": "enabled"},
        {"chat": [ASKED]},
        {"chat": {}, "messages": [ASKED]},
        {"messages": {"role": "user", "content": "x"}},
        [ASKED, {"role": "user"}],
        [{"name": "Ada", "role": "user"}],
    ],
)
def test_other_json_is_not(payload: object) -> None:
    assert not is_transcript(payload)


@pytest.mark.parametrize("role", ["system", "admin", None, ["user"]])
def test_the_shape_alone_is_not_enough(role: object) -> None:
    payload = [{"role": role, "content": "x"}]
    assert has_transcript_shape(payload)
    assert not is_transcript(payload)


@pytest.mark.parametrize(
    "payload",
    [
        {"messages": [ASKED, {"role": "assistant", "tool_calls": []}]},
        [ASKED, {"role": "assistant", "tool_calls": []}],
        [[ASKED]],
        {"chat": [ASKED]},
        {"chat": {}, "messages": [ASKED]},
        [{"title": "Plans", "messages": [ASKED]}],
        {"conversations": [{"messages": [ASKED]}]},
        # ChatGPT's export, and Claude's.
        [
            {
                "mapping": {
                    "root": {"message": None},
                    "a": {
                        "message": {
                            "author": {"role": "user"},
                            "content": {"parts": ["hi"]},
                        }
                    },
                }
            }
        ],
        [{"chat_messages": [{"sender": "human", "text": "hi"}]}],
        # The Gemini API's requests, and ShareGPT's export.
        {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]},
        [{"role": "model", "parts": [{"text": "hi"}]}],
        {"conversations": [{"from": "human", "value": "hi"}]},
        [{"id": "1", "conversations": [{"from": "human", "value": "hi"}]}],
    ],
)
def test_a_chat_in_another_shape_is_noticed(payload: object) -> None:
    assert not is_transcript(payload)
    assert resembles_transcript(payload)


@pytest.mark.parametrize(
    "payload",
    [
        None,
        "user",
        42,
        {},
        [],
        {"chat": "enabled", "messages": 3},
        {"orders": [1, 2]},
        [{"name": "Ada", "role": "user"}],
        {"messages": [{"role": "user"}]},
        {"messages": {"greeting": "Hello", "farewell": "Bye"}},
        [{"author": "Ada", "text": "A review"}],
        [{"role": "admin", "content": "x"}],
        {"contents": [{"title": "Scope", "parts": 3}]},
        [{"from": "customer", "to": "bank", "value": 100}],
        {"messages": [{"from": "customer", "to": "bank", "value": 100}]},
        # An API description that shows a chat request.
        {"paths": {"/chat": {"example": {"messages": [ASKED]}}}},
    ],
)
def test_a_document_is_not_taken_for_a_chat(payload: object) -> None:
    assert not resembles_transcript(payload)
