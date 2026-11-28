# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""STRUCTURED_OUTPUT_MODE=prompt: schema in the prompt, reply parsed and checked."""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from auto_ontology.utils import llm_invoke
from auto_ontology.utils.llm_invoke import StructuredOutputError, parse_json_reply


class _Description(BaseModel):
    column_name: str
    description: str


class _Answer(BaseModel):
    descriptions: list[_Description]


_VALID = '{"descriptions": [{"column_name": "id", "description": "Row key."}]}'


class _ScriptedLLM:
    """Chat client that returns canned replies and refuses structured output."""

    model_name = "local-model"

    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.calls: list[list[BaseMessage]] = []
        self.kwargs: list[dict[str, Any]] = []

    def with_structured_output(self, *_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("prompt mode must not request structured output")

    def invoke(self, messages: list[BaseMessage], **kwargs: Any) -> AIMessage:
        self.calls.append(list(messages))
        self.kwargs.append(kwargs)
        return AIMessage(content=self.replies.pop(0))


@pytest.fixture
def prompt_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STRUCTURED_OUTPUT_MODE", "prompt")
    # A failed reply must not make the test sleep.
    monkeypatch.setattr(llm_invoke.time, "sleep", lambda _s: None)


def _ask(llm: _ScriptedLLM) -> _Answer:
    return llm_invoke.safe_invoke_with_structured_output(
        llm, [SystemMessage(content="Describe."), HumanMessage(content="id")], _Answer
    )


# --- parse_json_reply -------------------------------------------------------


@pytest.mark.parametrize(
    "reply",
    [
        '{"a": 1}',
        '```json\n{"a": 1}\n```',
        '```\n{"a": 1}\n```',
        'Sure, here it is: {"a": 1} Hope that helps.',
        '<think>The user wants {"b": 2} maybe.</think>\n{"a": 1}',
        '\n</think>\n{"a": 1}',
        '  \n{"a": 1}\n  ',
    ],
)
def test_a_wrapped_object_is_found(reply: str) -> None:
    assert parse_json_reply(reply) == {"a": 1}


def test_braces_inside_strings_do_not_end_the_object_early() -> None:
    reply = 'Result: {"a": "text with } and { inside", "b": {"c": 1}}'

    assert parse_json_reply(reply) == {"a": "text with } and { inside", "b": {"c": 1}}


def test_a_brace_in_the_prose_before_the_object_is_skipped() -> None:
    assert parse_json_reply('Use {name} as the key: {"a": 1}') == {"a": 1}


@pytest.mark.parametrize("reply", ["", "no json here", "[1, 2, 3]", '{"a": 1', "{{{{"])
def test_a_reply_without_an_object_is_an_error(reply: str) -> None:
    with pytest.raises(StructuredOutputError):
        parse_json_reply(reply)


# --- the invoke path --------------------------------------------------------


def test_the_schema_goes_in_the_prompt_and_no_structured_parameters_are_sent(
    prompt_mode: None,
) -> None:
    llm = _ScriptedLLM(_VALID)

    result = _ask(llm)

    assert result.descriptions[0].column_name == "id"
    assert len(llm.calls) == 1
    last = llm.calls[0][-1]
    assert isinstance(last, HumanMessage)
    assert "JSON Schema" in last.content
    assert '"column_name"' in last.content
    assert llm.kwargs == [{}]


def test_a_fenced_reply_is_accepted(prompt_mode: None) -> None:
    assert _ask(_ScriptedLLM(f"```json\n{_VALID}\n```")).descriptions


def test_invalid_json_is_retried_once_with_the_problem_quoted(
    prompt_mode: None,
) -> None:
    llm = _ScriptedLLM("I cannot do that.", _VALID)

    result = _ask(llm)

    assert result.descriptions
    assert len(llm.calls) == 2
    retry = llm.calls[1]
    assert isinstance(retry[-2], AIMessage) and retry[-2].content == "I cannot do that."
    assert "not valid" in retry[-1].content
    assert "no JSON object" in retry[-1].content


def test_a_reply_that_breaks_the_schema_is_retried_and_names_the_field(
    prompt_mode: None,
) -> None:
    llm = _ScriptedLLM('{"descriptions": [{"column_name": "id"}]}', _VALID)

    assert _ask(llm).descriptions
    assert "descriptions.0.description" in llm.calls[1][-1].content


def test_the_retry_message_does_not_echo_the_bad_values(prompt_mode: None) -> None:
    llm = _ScriptedLLM(
        '{"descriptions": [{"column_name": 7, "description": "secret-value"}]}',
        _VALID,
    )

    _ask(llm)

    assert "secret-value" not in llm.calls[1][-1].content


def test_two_invalid_replies_raise_instead_of_returning_nothing(
    prompt_mode: None,
) -> None:
    llm = _ScriptedLLM("nope", '{"descriptions": "not a list"}')

    with pytest.raises(StructuredOutputError, match="_Answer"):
        _ask(llm)

    assert len(llm.calls) == llm_invoke.PROMPT_MODE_ATTEMPTS == 2


def test_the_none_wrapper_raises_and_counts_a_reply_that_does_not_validate(
    prompt_mode: None,
) -> None:
    llm = _ScriptedLLM("nope", "still nope")
    before = llm_invoke.structured_output_failures()

    with pytest.raises(StructuredOutputError):
        llm_invoke.invoke_with_structured_output(
            llm, [HumanMessage(content="id")], _Answer
        )

    assert llm_invoke.structured_output_failures() == before + 1


def test_an_empty_reply_is_not_a_valid_answer(prompt_mode: None) -> None:
    with pytest.raises(StructuredOutputError):
        _ask(_ScriptedLLM("", ""))


def test_native_mode_still_asks_the_client_for_structured_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("STRUCTURED_OUTPUT_MODE", raising=False)
    seen: list[str] = []

    class _Native(_ScriptedLLM):
        def with_structured_output(self, *_args: Any, **_kwargs: Any) -> Any:
            seen.append("with_structured_output")
            return self

        def invoke(self, messages: list[BaseMessage], **kwargs: Any) -> Any:
            return _Answer(descriptions=[])

    result = _ask(_Native())

    assert seen == ["with_structured_output"]
    assert result.descriptions == []
