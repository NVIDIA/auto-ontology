# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""STRUCTURED_OUTPUT_MODE=prompt: schema in the prompt, reply parsed and checked."""

from __future__ import annotations

import logging
import threading
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from auto_ontology.utils import llm_invoke
from auto_ontology.utils.llm_invoke import (
    ContextThreadPoolExecutor,
    StrictLLMOutputModel,
    StructuredOutputError,
    extract_json_objects,
    parse_json_reply,
    structured_output_run,
)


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


# --- parser edge cases ------------------------------------------------------


def test_triple_backticks_inside_a_string_value_do_not_cut_the_object() -> None:
    reply = (
        "```json\n"
        '{"descriptions": [{"column_name": "id", "description": "PK"},'
        ' {"column_name": "doc", "description": "Use ```sql\\nSELECT 1\\n```"}]}\n'
        "```"
    )

    parsed = parse_json_reply(reply)

    assert len(parsed["descriptions"]) == 2
    assert _Answer.model_validate(parsed)


def test_a_non_json_fence_before_the_answer_does_not_win(prompt_mode: None) -> None:
    reply = f"```sql\nSELECT '{{\"a\": 1}}'::jsonb\n```\n```json\n{_VALID}\n```"

    assert _ask(_ScriptedLLM(reply)).descriptions[0].column_name == "id"


def test_an_example_object_in_prose_before_the_answer_does_not_win(
    prompt_mode: None,
) -> None:
    reply = f"Not an empty object {{}}; the answer is: {_VALID}"

    assert _ask(_ScriptedLLM(reply)).descriptions


def test_the_last_object_is_the_answer() -> None:
    assert parse_json_reply('{"a": 1} then {"b": 2}') == {"b": 2}


def test_an_empty_object_does_not_beat_the_answer_for_an_all_default_schema() -> None:
    reply = 'Use {} when unsure. Answer: {"descriptions": [{"column_name": "x", "description": "y"}]}'

    assert parse_json_reply(reply)["descriptions"]


def test_nested_objects_are_not_candidates_of_their_own() -> None:
    assert len(extract_json_objects(_VALID)) == 1


@pytest.mark.parametrize(
    "reply",
    [
        '<think>Maybe return {"descriptions": []} or wait...',
        '<think>draft {"descriptions": []}',
    ],
)
def test_a_draft_inside_an_unclosed_think_block_is_not_the_answer(reply: str) -> None:
    with pytest.raises(StructuredOutputError):
        parse_json_reply(reply)


def test_an_answer_before_an_unclosed_think_block_is_kept() -> None:
    assert parse_json_reply('{"a": 1} <think>unfinished') == {"a": 1}


def test_a_long_reply_with_many_stray_braces_is_rejected_quickly() -> None:
    with pytest.raises(StructuredOutputError):
        parse_json_reply("{ " * 5000)


# --- the messages sent ------------------------------------------------------


def _roles(messages: list[BaseMessage]) -> list[str]:
    return [m.type for m in messages]


def test_the_instruction_joins_the_user_message_instead_of_following_it(
    prompt_mode: None,
) -> None:
    llm = _ScriptedLLM(_VALID)

    _ask(llm)

    assert _roles(llm.calls[0]) == ["system", "human"]
    assert "id" in llm.calls[0][-1].content
    assert "JSON Schema" in llm.calls[0][-1].content


def test_a_prompt_of_system_messages_only_becomes_one_user_message(
    prompt_mode: None,
) -> None:
    llm = _ScriptedLLM(_VALID)

    llm_invoke.safe_invoke_with_structured_output(
        llm, [SystemMessage(content="Describe id.")], _Answer
    )

    assert _roles(llm.calls[0]) == ["human"]
    assert "Describe id." in llm.calls[0][0].content


def test_roles_alternate_on_the_retry(prompt_mode: None) -> None:
    llm = _ScriptedLLM("nope", _VALID)

    _ask(llm)

    assert _roles(llm.calls[1]) == ["system", "human", "ai", "human"]


def test_an_empty_first_reply_is_not_sent_back_as_an_empty_message(
    prompt_mode: None,
) -> None:
    llm = _ScriptedLLM("", _VALID)

    _ask(llm)

    assert llm.calls[1][-2].content.strip()


def test_a_runaway_reply_is_cut_before_it_is_sent_back(prompt_mode: None) -> None:
    llm = _ScriptedLLM("x" * 100_000, _VALID)

    _ask(llm)

    assert len(llm.calls[1][-2].content) <= llm_invoke._MAX_ECHOED_REPLY_CHARS


def test_a_list_of_content_blocks_in_the_user_message_is_kept(
    prompt_mode: None,
) -> None:
    llm = _ScriptedLLM(_VALID)
    blocks = [{"type": "text", "text": "Describe id."}]

    llm_invoke.safe_invoke_with_structured_output(
        llm, [HumanMessage(content=blocks)], _Answer
    )

    sent = llm.calls[0][-1].content
    assert sent[0] == blocks[0] and "JSON Schema" in sent[-1]["text"]


# --- what is logged ---------------------------------------------------------


class _Strict(StrictLLMOutputModel):
    name: str


def test_a_key_the_model_invented_is_not_echoed_or_logged(
    prompt_mode: None, caplog: pytest.LogCaptureFixture
) -> None:
    leak = '{"name": "n", "alice@example.com": "x"}'
    llm = _ScriptedLLM(leak, leak)
    caplog.set_level(logging.DEBUG)

    with pytest.raises(StructuredOutputError) as raised:
        llm_invoke.safe_invoke_with_structured_output(
            llm, [HumanMessage(content="q")], _Strict
        )

    assert "alice@example.com" not in str(raised.value)
    assert "alice@example.com" not in caplog.text
    assert "alice@example.com" not in llm.calls[1][-1].content


# --- a run: scope, and what it raises ---------------------------------------


def _lose_a_reply() -> None:
    llm_invoke.invoke_with_structured_output(
        _ScriptedLLM("nope", "nope"), [HumanMessage(content="q")], _Answer
    )


def test_outside_a_run_a_lost_reply_is_none_as_before(prompt_mode: None) -> None:
    result = llm_invoke.invoke_with_structured_output(
        _ScriptedLLM("nope", "nope"), [HumanMessage(content="q")], _Answer
    )

    assert result is None


def test_inside_a_run_a_lost_reply_raises_and_is_counted(prompt_mode: None) -> None:
    with structured_output_run() as run:
        with pytest.raises(StructuredOutputError):
            _lose_a_reply()

    assert run.failures == 1


def test_two_runs_do_not_share_a_count(prompt_mode: None) -> None:
    with structured_output_run() as first:
        with structured_output_run() as second:
            with pytest.raises(StructuredOutputError):
                _lose_a_reply()
        assert second.failures == 1
        assert first.failures == 0


def test_a_failure_in_another_thread_is_not_counted_in_this_run(
    prompt_mode: None,
) -> None:
    outcome: list[Any] = []

    def elsewhere() -> None:
        outcome.append(
            llm_invoke.invoke_with_structured_output(
                _ScriptedLLM("nope", "nope"), [HumanMessage(content="q")], _Answer
            )
        )

    with structured_output_run() as run:
        thread = threading.Thread(target=elsewhere)
        thread.start()
        thread.join()

    assert run.failures == 0
    assert outcome == [None]


def test_a_failure_in_a_context_pool_worker_is_counted_in_the_run(
    prompt_mode: None,
) -> None:
    with structured_output_run() as run:
        with ContextThreadPoolExecutor(max_workers=2) as pool:
            future = pool.submit(_lose_a_reply)
            with pytest.raises(StructuredOutputError):
                future.result()

    assert run.failures == 1


def test_a_run_is_over_when_its_block_ends(prompt_mode: None) -> None:
    with structured_output_run():
        pass

    assert llm_invoke.current_structured_output_run() is None
    _lose_a_reply()


def test_a_lost_reply_is_not_hidden_by_a_transport_error_on_the_fallback(
    prompt_mode: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    primary = _ScriptedLLM("nope", "nope")
    llm_invoke._remember_non_reasoning(primary)

    class _Down(_ScriptedLLM):
        def invoke(self, messages: list[BaseMessage], **kwargs: Any) -> Any:
            raise ConnectionError("down")

    monkeypatch.setattr(llm_invoke, "_get_reasoning_fallback_client", lambda: _Down())

    with structured_output_run() as run:
        with pytest.raises(StructuredOutputError):
            llm_invoke.invoke_with_structured_output(
                primary, [HumanMessage(content="q")], _Answer
            )

    assert run.failures == 1


# --- choosing among several objects -----------------------------------------


class _Synonyms(BaseModel):
    """Every field has a default and unknown keys are ignored, as in the repo."""

    model_config = {"extra": "ignore"}
    synonyms: list[str] = []


@pytest.mark.parametrize(
    "reply",
    [
        'You asked for this schema: {"type": "object", "properties": {"synonyms": '
        '{"type": "array"}}, "title": "S"}\nAnswer: {"synonyms": ["SKU", "Stock"]}',
        'Example from the prompt: {"column_name": "sku", "sample_values": ["a"], '
        '"note": "x"} -> {"synonyms": ["SKU", "Stock"]}',
        'Input was {"name": "sku", "kind": "text", "extra": [1, 2, 3, 4, 5, 6]} '
        '{"synonyms": ["SKU", "Stock"]}',
    ],
)
def test_a_copied_input_object_does_not_replace_the_answer(
    prompt_mode: None, reply: str
) -> None:
    result = llm_invoke.safe_invoke_with_structured_output(
        _ScriptedLLM(reply), [HumanMessage(content="q")], _Synonyms
    )

    assert result.synonyms == ["SKU", "Stock"]


def test_an_answer_that_is_an_empty_object_is_still_accepted(
    prompt_mode: None,
) -> None:
    result = llm_invoke.safe_invoke_with_structured_output(
        _ScriptedLLM("{}"), [HumanMessage(content="q")], _Synonyms
    )

    assert result.synonyms == []


def test_the_last_object_with_a_declared_field_wins(prompt_mode: None) -> None:
    reply = '{"synonyms": ["draft"]} then {"synonyms": ["final"]}'

    result = llm_invoke.safe_invoke_with_structured_output(
        _ScriptedLLM(reply), [HumanMessage(content="q")], _Synonyms
    )

    assert result.synonyms == ["final"]


# --- a literal think tag in the data ----------------------------------------


def test_a_think_tag_inside_a_json_string_does_not_erase_the_answer(
    prompt_mode: None,
) -> None:
    reply = (
        '{"descriptions": [{"column_name": "tag", '
        '"description": "HTML like <think> markers and </think> too"}]}'
    )

    result = _ask(_ScriptedLLM(reply))

    assert "<think>" in result.descriptions[0].description


def test_reasoning_before_the_answer_is_still_dropped() -> None:
    reply = f'<think>draft {{"descriptions": []}}</think>{_VALID}'

    assert parse_json_reply(reply) == extract_json_objects(_VALID)[0]


def test_a_block_that_a_template_opened_for_the_model_is_dropped() -> None:
    reply = f'I should answer with {{"x": 1}}.\n</think>\n{_VALID}'

    assert extract_json_objects(reply) == extract_json_objects(_VALID)


def test_an_unfinished_block_after_the_answer_is_dropped() -> None:
    assert extract_json_objects('{"a": 1} <think>and {"b": 2} maybe') == [{"a": 1}]


# --- native mode: the same loss, counted ------------------------------------


class _NativeEmpty(_ScriptedLLM):
    """A server that ignores response_format and never returns a parsed object."""

    def with_structured_output(self, *_args: Any, **_kwargs: Any) -> Any:
        return self

    def invoke(self, messages: list[BaseMessage], **kwargs: Any) -> Any:
        return None


@pytest.fixture
def native_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("STRUCTURED_OUTPUT_MODE", raising=False)
    monkeypatch.setattr(llm_invoke.time, "sleep", lambda _s: None)


def test_native_mode_outside_a_run_still_returns_none(native_mode: None) -> None:
    result = llm_invoke.invoke_with_structured_output(
        _NativeEmpty(), [HumanMessage(content="q")], _Answer
    )

    assert result is None


def test_native_mode_counts_and_raises_inside_a_run(native_mode: None) -> None:
    with structured_output_run() as run:
        with pytest.raises(StructuredOutputError, match="no structured reply"):
            llm_invoke.invoke_with_structured_output(
                _NativeEmpty(), [HumanMessage(content="q")], _Answer
            )

    assert run.failures == 1


def test_native_validation_failures_are_counted_too(
    native_mode: None,
) -> None:
    class _Invalid(_NativeEmpty):
        def invoke(self, messages: list[BaseMessage], **kwargs: Any) -> Any:
            return {"descriptions": "not a list"}

    with structured_output_run() as run:
        with pytest.raises(StructuredOutputError):
            llm_invoke.invoke_with_structured_output(
                _Invalid(), [HumanMessage(content="q")], _Answer
            )

    assert run.failures == 1


def test_native_mode_success_inside_a_run_is_not_counted(native_mode: None) -> None:
    class _Fine(_NativeEmpty):
        def invoke(self, messages: list[BaseMessage], **kwargs: Any) -> Any:
            return _Answer(descriptions=[])

    with structured_output_run() as run:
        result = llm_invoke.invoke_with_structured_output(
            _Fine(), [HumanMessage(content="q")], _Answer
        )

    assert result is not None and run.failures == 0
