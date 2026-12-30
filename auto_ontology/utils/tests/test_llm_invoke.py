# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for LLM invocation helpers."""

import contextlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time
import warnings
from typing import Any
from unittest.mock import MagicMock

import pytest
import requests as _requests
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from pydantic import BaseModel, ValidationError

from auto_ontology.utils import llm_invoke
from auto_ontology.utils.llm_invoke import (
    _structured_output_kwargs,
    _system_messages_first,
)


@pytest.fixture(autouse=True)
def _isolate_fallback_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent client identities and cached fallback clients leaking across tests."""
    monkeypatch.setattr(llm_invoke, "_NON_REASONING_IDS", set())
    monkeypatch.setattr(llm_invoke, "_NON_REASONING_STRONG_REFS", {})
    monkeypatch.setattr(llm_invoke, "_OLLAMA_CONFIGS", {})
    monkeypatch.setattr(llm_invoke, "_OLLAMA_STRONG_REFS", {})
    monkeypatch.setattr(llm_invoke, "_REASONING_FALLBACK_CLIENT", None)


@pytest.fixture(autouse=True)
def _no_env_inflight_bound(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ignore LLM_MAX_INFLIGHT from the developer's .env.

    The bound is read at import time, after conftest has loaded ``.env``. Tests
    assert on the unbounded default, so pin it rather than inherit the setting.
    """
    monkeypatch.setattr(llm_invoke, "_ENV_INFLIGHT", None)
    monkeypatch.setattr(llm_invoke, "_INFLIGHT", None)


class _Model:
    """Stand-in exposing the model name the way langchain clients do."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name


def test_claude_uses_function_calling_without_a_tool_choice() -> None:
    """Bedrock behind LiteLLM rejects any explicit tool choice.

    The gateway maps tool_choice into ``toolConfig.toolChoice`` *and* forwards the
    original ``tool_choice.type``, and Bedrock refuses the pair:

        The additional field tool_choice/type conflicts with the existing field
        toolConfig.toolChoice.tool.

    Measured against the live endpoint: "auto", "any", "required" and langchain's
    default (naming the tool) all hit it; only omitting the choice succeeds.
    """
    kwargs = _structured_output_kwargs(_Model("aws/anthropic/bedrock-claude-opus-4-8"))

    assert kwargs == {"method": "function_calling", "tool_choice": None}


def test_claude_is_matched_on_either_vendor_or_family_name() -> None:
    for name in (
        "aws/anthropic/bedrock-claude-opus-4-8",
        "claude-3-5-sonnet",
        "ANTHROPIC/Claude",
    ):
        assert _structured_output_kwargs(_Model(name))["method"] == "function_calling"


def test_other_models_keep_the_langchain_default() -> None:
    """json_schema is preferred where supported, so nothing is forced for them."""
    for name in ("nvidia/nemotron-3.5-lightning-30b-a3b", "gpt-4o", ""):
        assert _structured_output_kwargs(_Model(name)) == {}


def test_a_client_exposing_model_instead_of_model_name_still_matches() -> None:
    """Some langchain clients expose `model` rather than `model_name`."""

    class _AltModel:
        model: Any = "aws/anthropic/bedrock-claude-opus-4-8"

    assert _structured_output_kwargs(_AltModel())["tool_choice"] is None


def test_chatnvidia_client_gets_the_configured_timeout(monkeypatch: Any) -> None:
    # ChatNVIDIA sends its own timeout (default 60 s) with every request, so
    # LLM_INVOKE_TIMEOUT_S only takes effect if it is passed to the client.
    monkeypatch.setattr(llm_invoke, "LLM_INVOKE_TIMEOUT_S", 321)

    client = llm_invoke._build_client(
        model="nvidia/some-model",
        api_key="nvapi-test",
        base_url="http://localhost:9/v1",
        temperature=0.0,
        max_tokens=16,
    )

    assert client._client.timeout == 321


def _interleaved() -> list[BaseMessage]:
    """An interleaved shape: system, user, system, system, user."""
    return [
        SystemMessage(content="role"),
        HumanMessage(content="question"),
        SystemMessage(content="evidence"),
        SystemMessage(content="anchors"),
        HumanMessage(content="prompt"),
    ]


def test_claude_gets_its_system_messages_ahead_of_the_conversation() -> None:
    """azure/anthropic/* on the gateway 400s on a system message after a user one."""
    ordered = _system_messages_first(
        _Model("azure/anthropic/claude-opus-5-5"), _interleaved()
    )

    assert [m.content for m in ordered] == [
        "role",
        "evidence",
        "anchors",
        "question",
        "prompt",
    ]


def test_other_models_keep_their_message_order() -> None:
    messages = _interleaved()

    assert (
        _system_messages_first(
            _Model("nvidia/nemotron-3.5-lightning-30b-a3b"), messages
        )
        == messages
    )


class _SystemCheckModel(BaseModel):
    answer: str


def test_validation_retry_note_reaches_claude_ahead_of_the_conversation() -> None:
    """The retry appends a system message after the user turn; it must not stay there."""
    sent: list[list[BaseMessage]] = []

    class _Structured:
        def invoke(self, messages: list[BaseMessage]) -> _SystemCheckModel:
            sent.append(messages)
            if len(sent) == 1:
                _SystemCheckModel.model_validate({})
            return _SystemCheckModel(answer="ok")

    class _Claude(_Model):
        def with_structured_output(self, *_args: Any, **_kwargs: Any) -> _Structured:
            return _Structured()

    llm_invoke.safe_invoke_with_structured_output(
        _Claude("azure/anthropic/claude-opus-5-5"),  # type: ignore[arg-type]
        [SystemMessage(content="role"), HumanMessage(content="question")],
        _SystemCheckModel,
    )

    roles = [m.type for m in sent[1]]
    assert roles == ["system", "system", "human"]


def _bound() -> int | None:
    """Capacity of the bound currently in force, or None when unbounded."""
    guard = llm_invoke._INFLIGHT
    return None if guard is None else guard._initial_value  # type: ignore[attr-defined]


def test_limit_inflight_applies_and_releases_a_bound() -> None:
    assert _bound() is None
    with llm_invoke.limit_inflight(6):
        assert _bound() == 6
    assert _bound() is None


def test_overlapping_blocks_do_not_leak_a_bound() -> None:
    """Two blocks that overlap without nesting exit in non-stack order.

    A save/restore of one global has each block put back the value it captured,
    which drops the bound of a block still running and then leaves a stale bound
    installed with nothing active. Both are silent, and the second permanently
    re-imposes the ceiling this module exists to avoid.
    """
    a_inside = threading.Event()
    b_inside = threading.Event()
    seen_by_b: list[int | None] = []

    def first() -> None:
        with llm_invoke.limit_inflight(6):
            a_inside.set()
            b_inside.wait(5)  # leave only once B is also inside

    def second() -> None:
        a_inside.wait(5)
        with llm_invoke.limit_inflight(6):
            b_inside.set()
            time.sleep(0.2)  # outlive A
            seen_by_b.append(_bound())

    threads = [threading.Thread(target=first), threading.Thread(target=second)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)

    assert seen_by_b == [6], "B lost its bound when A exited"
    assert _bound() is None, "a bound survived with no block active"


def test_the_most_restrictive_overlapping_bound_wins() -> None:
    with llm_invoke.limit_inflight(8):
        assert _bound() == 8
        with llm_invoke.limit_inflight(2):
            assert _bound() == 2
        # Leaving the tighter block must not leave the process unbounded.
        assert _bound() == 8
    assert _bound() is None


def test_a_non_positive_limit_leaves_another_blocks_bound_alone() -> None:
    """ "I need no bound" must not mean "remove someone else's"."""
    with llm_invoke.limit_inflight(4):
        with llm_invoke.limit_inflight(0):
            assert _bound() == 4
        assert _bound() == 4
    assert _bound() is None


def test_an_exception_inside_the_block_still_releases_the_bound() -> None:
    with contextlib.suppress(RuntimeError):
        with llm_invoke.limit_inflight(3):
            assert _bound() == 3
            raise RuntimeError("boom")
    assert _bound() is None


def _set_env_bound(monkeypatch: pytest.MonkeyPatch, value: int) -> None:
    monkeypatch.setattr(llm_invoke, "LLM_MAX_INFLIGHT", value)
    monkeypatch.setattr(
        llm_invoke,
        "_ENV_INFLIGHT",
        threading.BoundedSemaphore(value) if value > 0 else None,
    )
    monkeypatch.setattr(llm_invoke, "_INFLIGHT", llm_invoke._ENV_INFLIGHT)


def test_a_block_does_not_loosen_a_lower_env_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LLM_MAX_INFLIGHT=1 must hold through compilation's limit of 6."""
    _set_env_bound(monkeypatch, 1)
    with llm_invoke.limit_inflight(6):
        assert _bound() == 1
    assert _bound() == 1


def test_a_block_tightens_a_higher_env_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_env_bound(monkeypatch, 8)
    with llm_invoke.limit_inflight(3):
        assert _bound() == 3
    assert _bound() == 8


class _Schema:
    """Stand-in schema; the structured-invoke mock never validates it."""


class _Binding:
    """Stand-in for ``llm.bind()``, which wraps the client as ``bound``."""

    def __init__(self, bound: object) -> None:
        self.bound = bound


def test_non_reasoning_client_is_marked(monkeypatch: Any) -> None:
    sentinel = object()
    monkeypatch.setattr(llm_invoke, "_NON_REASONING_API_KEY", "sk-test")
    monkeypatch.setattr(llm_invoke, "_build_client", lambda **_kwargs: sentinel)

    client = llm_invoke.get_non_reasoning_llm_client()

    assert client is sentinel
    assert llm_invoke._is_non_reasoning_client(client)
    assert llm_invoke._is_non_reasoning_client(_Binding(client))
    assert not llm_invoke._is_non_reasoning_client(object())
    assert not llm_invoke._is_non_reasoning_client(_Binding(object()))


def test_endless_bound_chain_is_not_followed_forever() -> None:
    """A ``MagicMock`` has a fresh ``bound`` on every access; the walk must stop."""
    assert not llm_invoke._is_non_reasoning_client(MagicMock())


def test_non_weakref_client_id_cannot_match_an_unrelated_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    candidate = object()
    registered = object()
    monkeypatch.setattr(llm_invoke, "_NON_REASONING_IDS", {id(candidate)})
    monkeypatch.setattr(
        llm_invoke,
        "_NON_REASONING_STRONG_REFS",
        {id(candidate): registered},
    )

    assert not llm_invoke._is_non_reasoning_client(candidate)


def test_structured_non_reasoning_call_falls_back_to_reasoning(
    monkeypatch: Any,
) -> None:
    primary = object()
    reasoning = object()
    llm_invoke._remember_non_reasoning(primary)
    calls: list[object] = []

    def invoke(llm: object, _messages: object, _schema: object) -> str:
        calls.append(llm)
        if llm is primary:
            raise RuntimeError("429 Too Many Requests")
        return "from-reasoning"

    monkeypatch.setattr(llm_invoke, "safe_invoke_with_structured_output", invoke)
    monkeypatch.setattr(llm_invoke, "get_llm_client", lambda **_kwargs: reasoning)

    result = llm_invoke.invoke_with_structured_output(primary, [], _Schema)

    assert result == "from-reasoning"
    assert calls == [primary, reasoning]


def test_bound_non_reasoning_client_falls_back(monkeypatch: Any) -> None:
    primary = object()
    reasoning = object()
    binding = _Binding(primary)
    llm_invoke._remember_non_reasoning(primary)
    calls: list[object] = []

    def invoke(llm: object, _messages: object, _schema: object) -> str:
        calls.append(llm)
        if llm is not reasoning:
            raise RuntimeError("down")
        return "ok"

    monkeypatch.setattr(llm_invoke, "safe_invoke_with_structured_output", invoke)
    monkeypatch.setattr(llm_invoke, "get_llm_client", lambda **_kwargs: reasoning)

    result = llm_invoke.invoke_with_structured_output(binding, [], _Schema)

    assert result == "ok"
    assert calls == [binding, reasoning]


def test_reasoning_fallback_client_is_reused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = object()
    second = object()
    reasoning = object()
    builds: list[object] = []
    llm_invoke._remember_non_reasoning(first)
    llm_invoke._remember_non_reasoning(second)
    monkeypatch.setattr(
        llm_invoke,
        "get_llm_client",
        lambda **_kwargs: builds.append(reasoning) or reasoning,
    )

    assert llm_invoke._reasoning_fallback_client(first) is reasoning
    assert llm_invoke._reasoning_fallback_client(second) is reasoning
    assert builds == [reasoning]


def test_structured_fallback_returns_none_when_reasoning_also_fails(
    monkeypatch: Any,
) -> None:
    primary = object()
    reasoning = object()
    llm_invoke._remember_non_reasoning(primary)
    calls: list[object] = []

    def invoke(llm: object, _messages: object, _schema: object) -> None:
        calls.append(llm)
        raise RuntimeError("429")

    monkeypatch.setattr(llm_invoke, "safe_invoke_with_structured_output", invoke)
    monkeypatch.setattr(llm_invoke, "get_llm_client", lambda **_kwargs: reasoning)
    monkeypatch.setattr(llm_invoke, "_NON_REASONING_API_KEY", "sk-test")
    monkeypatch.setattr(llm_invoke, "_build_client", lambda **_kwargs: primary)

    result = llm_invoke.safe_invoke_structured_nr([], _Schema)

    assert result is None
    assert calls == [primary, reasoning]


def test_structured_nr_uses_reasoning_when_non_reasoning_client_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reasoning = object()
    calls: list[object] = []

    monkeypatch.setattr(
        llm_invoke,
        "get_non_reasoning_llm_client",
        lambda **_kwargs: (_ for _ in ()).throw(EnvironmentError("missing key")),
    )
    monkeypatch.setattr(llm_invoke, "get_llm_client", lambda **_kwargs: reasoning)
    monkeypatch.setattr(
        llm_invoke,
        "safe_invoke_with_structured_output",
        lambda llm, _messages, _schema: calls.append(llm) or "ok",
    )

    assert llm_invoke.safe_invoke_structured_nr([], _Schema) == "ok"
    assert calls == [reasoning]


def test_structured_nr_returns_none_when_neither_client_is_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unavailable(**_kwargs: object) -> object:
        raise EnvironmentError("missing key")

    monkeypatch.setattr(llm_invoke, "get_non_reasoning_llm_client", unavailable)
    monkeypatch.setattr(llm_invoke, "get_llm_client", unavailable)

    assert llm_invoke.safe_invoke_structured_nr([], _Schema) is None


def test_reasoning_structured_call_does_not_switch_models(monkeypatch: Any) -> None:
    reasoning = object()

    def invoke(_llm: object, _messages: object, _schema: object) -> None:
        raise RuntimeError("429")

    def fail_client(**_kwargs: object) -> object:
        raise AssertionError("reasoning call must not build a fallback client")

    monkeypatch.setattr(llm_invoke, "safe_invoke_with_structured_output", invoke)
    monkeypatch.setattr(llm_invoke, "get_llm_client", fail_client)

    assert llm_invoke.invoke_with_structured_output(reasoning, [], _Schema) is None


def test_invoke_text_falls_back_for_a_non_reasoning_client(monkeypatch: Any) -> None:
    primary = object()
    reasoning = object()
    llm_invoke._remember_non_reasoning(primary)
    calls: list[object] = []

    def once(llm: object, _prompt: str) -> str:
        calls.append(llm)
        if llm is primary:
            raise RuntimeError("down")
        return "pql"

    monkeypatch.setattr(llm_invoke, "_invoke_text_once", once)
    monkeypatch.setattr(llm_invoke, "get_llm_client", lambda **_kwargs: reasoning)

    assert llm_invoke.invoke_text(primary, "predict") == "pql"
    assert calls == [primary, reasoning]


def test_missing_reasoning_client_keeps_the_original_failure(monkeypatch: Any) -> None:
    primary = object()
    llm_invoke._remember_non_reasoning(primary)

    def invoke(_llm: object, _messages: object, _schema: object) -> None:
        raise RuntimeError("429")

    def unavailable(**_kwargs: object) -> object:
        raise EnvironmentError("REASONING_API_KEY is not set")

    monkeypatch.setattr(llm_invoke, "safe_invoke_with_structured_output", invoke)
    monkeypatch.setattr(llm_invoke, "get_llm_client", unavailable)

    assert llm_invoke.invoke_with_structured_output(primary, [], _Schema) is None


class _GuidedAnswer(llm_invoke.StrictLLMOutputModel):
    name: str


class _FakeResponse:
    def __init__(self, content: str) -> None:
        self._content = content

    def json(self) -> dict:
        return {
            "choices": [
                {
                    "message": {"role": "assistant", "content": self._content},
                    "finish_reason": "stop",
                }
            ]
        }


def _hosted_chat_nvidia(
    monkeypatch: pytest.MonkeyPatch,
    contents: list[str | Exception],
    base_url: str = "https://integrate.api.nvidia.com/v1",
) -> tuple[Any, list[dict]]:
    """A real ``ChatNVIDIA`` whose HTTP call returns *contents* in turn.

    An ``Exception`` in *contents* is raised instead, as the SDK raises an
    HTTP error status.
    """
    from langchain_nvidia_ai_endpoints import ChatNVIDIA
    from langchain_nvidia_ai_endpoints._common import _NVIDIABaseClient

    # The pinned SDK does not know this model, so constructing the client would
    # list models over the network (GET {base_url}/models). Serve an empty list.
    monkeypatch.setattr(_NVIDIABaseClient, "available_models", property(lambda _s: []))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        client = ChatNVIDIA(
            model="nvidia/nemotron-3.5-lightning-30b-a3b",
            api_key="nvapi-test",
            base_url=base_url,
        )
    payloads: list[dict] = []
    replies = iter(contents)

    def get_req(
        _self: object, payload: dict, extra_headers: dict | None = None
    ) -> _FakeResponse:
        payloads.append(payload)
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return _FakeResponse(reply)

    monkeypatch.setattr(type(client._client), "get_req", get_req)
    monkeypatch.setattr(llm_invoke.time, "sleep", lambda _s: None)
    return client, payloads


def test_chat_nvidia_sends_guided_json_at_the_payload_top_level(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The hosted endpoint rejects ``nvext.guided_json`` (400) and answers
    ``response_format`` with empty content; only top-level ``guided_json`` works.
    """
    client, payloads = _hosted_chat_nvidia(monkeypatch, ['{"name": "x"}'])

    result = llm_invoke.safe_invoke_with_structured_output(
        client, [HumanMessage(content="q")], _GuidedAnswer
    )

    assert result == _GuidedAnswer(name="x")
    assert len(payloads) == 1
    assert payloads[0]["guided_json"] == _GuidedAnswer.model_json_schema()
    assert payloads[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "nvext" not in payloads[0]
    assert "response_format" not in payloads[0]


def test_self_hosted_chat_nvidia_can_fall_back_to_response_format(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, payloads = _hosted_chat_nvidia(
        monkeypatch, ["", "", '{"name": "x"}'], base_url="http://localhost:8000/v1"
    )

    result = llm_invoke.safe_invoke_with_structured_output(
        client, [HumanMessage(content="q")], _GuidedAnswer
    )

    assert result == _GuidedAnswer(name="x")
    assert payloads[-1]["response_format"]["type"] == "json_schema"
    assert "chat_template_kwargs" not in payloads[0]


def test_bound_chat_nvidia_keeps_its_bound_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, payloads = _hosted_chat_nvidia(monkeypatch, ['{"name": "x"}'])

    result = llm_invoke.safe_invoke_with_structured_output(
        client.bind(max_tokens=7), [HumanMessage(content="q")], _GuidedAnswer
    )

    assert result == _GuidedAnswer(name="x")
    assert payloads[0]["max_tokens"] == 7
    assert "guided_json" in payloads[0]


def test_chat_nvidia_malformed_answer_reaches_the_validation_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, payloads = _hosted_chat_nvidia(
        monkeypatch, ['{"name": "x", "extra": 1}', '```json\n{"name": "y"}\n```']
    )

    result = llm_invoke.safe_invoke_with_structured_output(
        client, [HumanMessage(content="q")], _GuidedAnswer
    )

    assert result == _GuidedAnswer(name="y")
    assert len(payloads) == 2
    assert "did not validate" in payloads[1]["messages"][-1]["content"]


def test_chat_nvidia_empty_answer_is_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    client, payloads = _hosted_chat_nvidia(monkeypatch, ["", '{"name": "x"}'])

    result = llm_invoke.safe_invoke_with_structured_output(
        client, [HumanMessage(content="q")], _GuidedAnswer
    )

    assert result == _GuidedAnswer(name="x")
    assert len(payloads) == 2


def test_other_clients_keep_with_structured_output() -> None:
    llm = MagicMock()
    llm.model_name = "openai/gpt-5"
    llm.with_structured_output.return_value.invoke.return_value = _GuidedAnswer(
        name="x"
    )

    result = llm_invoke.safe_invoke_with_structured_output(
        llm, [HumanMessage(content="q")], _GuidedAnswer
    )

    assert result == _GuidedAnswer(name="x")
    llm.with_structured_output.assert_called_once()
    assert not llm.bind.called


def test_bad_gateway_is_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    """A proxy answers 502 while a self-hosted model reloads; the call must retry."""
    client, payloads = _hosted_chat_nvidia(
        monkeypatch, [Exception("[502] Bad Gateway"), '{"name": "x"}']
    )

    result = llm_invoke.safe_invoke_with_structured_output(
        client, [HumanMessage(content="q")], _GuidedAnswer
    )

    assert result == _GuidedAnswer(name="x")
    assert len(payloads) == 2


def test_a_client_error_mentioning_502_is_not_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the status in brackets counts, not a number in the message."""
    client, payloads = _hosted_chat_nvidia(
        monkeypatch,
        [Exception("[400] Bad Request: max_tokens 1502 is too large"), '{"name": "x"}'],
    )

    with pytest.raises(Exception, match="400"):
        llm_invoke.safe_invoke_with_structured_output(
            client, [HumanMessage(content="q")], _GuidedAnswer
        )
    assert len(payloads) == 1


@pytest.mark.parametrize(
    "message",
    [
        "[504] Gateway Timeout",
        "<html><h1>504 Gateway Time-out</h1></html>",
    ],
)
def test_gateway_timeout_is_retried(
    monkeypatch: pytest.MonkeyPatch, message: str
) -> None:
    """A 504 from a proxy is transient, with or without the SDK's status prefix."""
    client, payloads = _hosted_chat_nvidia(
        monkeypatch, [Exception(message), '{"name": "x"}']
    )

    result = llm_invoke.safe_invoke_with_structured_output(
        client, [HumanMessage(content="q")], _GuidedAnswer
    )

    assert result == _GuidedAnswer(name="x")
    assert len(payloads) == 2


def test_invoke_with_retry_retries_a_gateway_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Chat goes through ``invoke_with_retry``, which shares the same check."""
    client, payloads = _hosted_chat_nvidia(
        monkeypatch, [Exception("[504] Gateway Timeout"), "hello"]
    )

    result = llm_invoke.invoke_with_retry(client, [HumanMessage(content="q")])

    assert result.content == "hello"
    assert len(payloads) == 2


def test_a_client_error_mentioning_504_is_not_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, payloads = _hosted_chat_nvidia(
        monkeypatch,
        [Exception("[400] Bad Request: max_tokens 1504 is too large"), '{"name": "x"}'],
    )

    with pytest.raises(Exception, match="400"):
        llm_invoke.safe_invoke_with_structured_output(
            client, [HumanMessage(content="q")], _GuidedAnswer
        )
    assert len(payloads) == 1


@pytest.mark.parametrize(
    ("message", "attempts"),
    [("[504] Gateway Timeout", 3), ("[400] Bad Request", 1)],
)
def test_failure_log_reports_the_attempts_made(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    message: str,
    attempts: int,
) -> None:
    client, payloads = _hosted_chat_nvidia(monkeypatch, [Exception(message)] * 3)

    result = llm_invoke.invoke_with_structured_output(
        client, [HumanMessage(content="q")], _GuidedAnswer
    )

    assert result is None
    assert len(payloads) == attempts
    assert f"on attempt {attempts}/3" in caplog.text
    assert "after 3 attempts" not in caplog.text


# ---------------------------------------------------------------------------
# Ollama detection, client construction, and native /api/chat structured calls
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model", "base_url", "expected"),
    [
        ("ollama/llama3.1:8b", "https://proxy.corp/ollama/v1", True),
        ("ollama/deepseek-r1:cloud", "https://custom.internal/llm", True),
        ("qwen3:8b", "http://localhost:11434/v1", True),
        ("qwen3:8b", "http://localhost:11434", True),
        ("llama3.1:8b", "http://127.0.0.1:11434/v1", True),
        ("llama3.1:8b", "http://host.docker.internal:11434/v1", True),
        ("llama3.1:8b", "http://ollama:11434/v1", True),
        ("llama3.1:8b", "http://ollama/v1", True),
        ("deepseek-r1:cloud", "https://ollama.com/v1", True),
        ("deepseek-r1:cloud", "https://ollama.com/api", True),
        ("deepseek-r1:cloud", "https://api.ollama.com/v1", True),
        # Non-Ollama endpoints with plain model names stay on ChatNVIDIA
        ("llama3.1:8b", "http://localhost:8000/v1", False),
        (
            "nvidia/nemotron-3.5-lightning-30b-a3b",
            "https://integrate.api.nvidia.com/v1",
            False,
        ),
        ("qwen3:8b", "https://myollama.com/v1", False),
        # Explicit OpenAI-gateway prefixes always win over URL heuristics
        ("openai/gpt-5", "http://localhost:11434/v1", False),
        ("azure/gpt-5", "https://ollama.com/v1", False),
        ("aws/anthropic/bedrock-claude-opus-4-8", "http://ollama:11434/v1", False),
        # Malformed port does not crash detection
        ("qwen3:8b", "http://localhost:notaport/v1", False),
    ],
)
def test_is_ollama_target(model: str, base_url: str, expected: bool) -> None:
    assert llm_invoke._is_ollama_target(model, base_url) is expected


@pytest.mark.parametrize(
    ("raw_url", "expected"),
    [
        ("http://localhost:11434/v1", "http://localhost:11434"),
        ("http://localhost:11434/v1/", "http://localhost:11434"),
        ("http://localhost:11434", "http://localhost:11434"),
        ("http://localhost:11434/", "http://localhost:11434"),
        ("https://ollama.com/v1", "https://ollama.com"),
        ("https://ollama.com/api", "https://ollama.com"),
        ("https://ollama.com/api/", "https://ollama.com"),
        ("https://ollama.com/api/chat", "https://ollama.com"),
        ("https://ollama.com/api/chat/", "https://ollama.com"),
        ("https://proxy.corp/ollama/v1", "https://proxy.corp/ollama"),
        ("https://proxy.corp/ollama/api/chat", "https://proxy.corp/ollama"),
        ("https://proxy.corp/my-api", "https://proxy.corp/my-api"),
    ],
)
def test_ollama_native_base_url(raw_url: str, expected: str) -> None:
    assert llm_invoke._ollama_native_base_url(raw_url) == expected


def test_build_client_for_ollama_uses_chat_openai_and_registers_config() -> None:
    from langchain_openai import ChatOpenAI

    client = llm_invoke._build_client(
        model="ollama/llama3.1:8b",
        api_key="",
        base_url="https://proxy.corp/ollama/v1",
        temperature=0.2,
        max_tokens=2048,
    )

    assert isinstance(client, ChatOpenAI)
    assert client.model_name == "llama3.1:8b"
    assert client.openai_api_base == "https://proxy.corp/ollama/v1"
    binding = llm_invoke._ollama_config_for(client)
    assert binding is not None
    config, bound_kwargs = binding
    assert config == llm_invoke._OllamaConfig(
        native_base_url="https://proxy.corp/ollama",
        model="llama3.1:8b",
        api_key="",
        temperature=0.2,
        max_tokens=2048,
    )
    assert bound_kwargs == {}


def test_build_client_for_non_ollama_still_uses_chat_nvidia() -> None:
    from langchain_nvidia_ai_endpoints import ChatNVIDIA

    client = llm_invoke._build_client(
        model="llama3.1:8b",
        api_key="nvapi-test",
        base_url="http://localhost:8000/v1",
        temperature=0.0,
        max_tokens=512,
    )

    assert isinstance(client, ChatNVIDIA)
    assert llm_invoke._ollama_config_for(client) is None


def test_ollama_clients_allow_empty_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    from langchain_openai import ChatOpenAI

    monkeypatch.setattr(llm_invoke, "_API_KEY", "")
    monkeypatch.setattr(llm_invoke, "_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setattr(llm_invoke, "_MODEL_NAME", "qwen3:8b")
    monkeypatch.setattr(llm_invoke, "_NON_REASONING_API_KEY", "")
    monkeypatch.setattr(
        llm_invoke, "_NON_REASONING_BASE_URL", "https://proxy.corp/ollama/v1"
    )
    monkeypatch.setattr(llm_invoke, "_NON_REASONING_MODEL_NAME", "ollama/llama3.1:8b")

    reasoning = llm_invoke.get_llm_client()
    non_reasoning = llm_invoke.get_non_reasoning_llm_client()

    assert isinstance(reasoning, ChatOpenAI)
    assert isinstance(non_reasoning, ChatOpenAI)
    assert llm_invoke._ollama_config_for(reasoning) is not None
    assert llm_invoke._ollama_config_for(non_reasoning) is not None
    assert llm_invoke._is_non_reasoning_client(non_reasoning)


def test_non_ollama_clients_still_require_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(llm_invoke, "_API_KEY", "")
    monkeypatch.setattr(llm_invoke, "_BASE_URL", "https://integrate.api.nvidia.com/v1")
    monkeypatch.setattr(
        llm_invoke, "_MODEL_NAME", "nvidia/nemotron-3.5-lightning-30b-a3b"
    )
    monkeypatch.setattr(llm_invoke, "_NON_REASONING_API_KEY", "")
    monkeypatch.setattr(
        llm_invoke, "_NON_REASONING_BASE_URL", "http://localhost:8000/v1"
    )
    monkeypatch.setattr(llm_invoke, "_NON_REASONING_MODEL_NAME", "llama3.1:8b")

    with pytest.raises(EnvironmentError, match="REASONING_API_KEY"):
        llm_invoke.get_llm_client()
    with pytest.raises(EnvironmentError, match="NON_REASONING_API_KEY"):
        llm_invoke.get_non_reasoning_llm_client()


class _FakeOllamaHTTPResponse:
    def __init__(
        self,
        status_code: int = 200,
        json_body: Any = None,
        text: str = "",
    ) -> None:
        self.status_code = status_code
        self._json_body = json_body
        self.text = text

    def json(self) -> Any:
        if isinstance(self._json_body, Exception):
            raise self._json_body
        return self._json_body


def _ollama_client_with_fake_http(
    monkeypatch: pytest.MonkeyPatch,
    responses: list[_FakeOllamaHTTPResponse | Exception],
    *,
    model: str = "qwen3:8b",
    base_url: str = "http://localhost:11434/v1",
    api_key: str = "",
    temperature: float = 0.0,
    max_tokens: int = 1024,
) -> tuple[Any, list[dict[str, Any]]]:
    """Build a real Ollama-backed client with ``_TimeoutSession.post`` mocked."""
    client = llm_invoke._build_client(
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    recorded: list[dict[str, Any]] = []
    reply_iter = iter(responses)

    def fake_post(
        _self: object,
        url: str,
        *,
        json: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        **_kwargs: Any,
    ) -> _FakeOllamaHTTPResponse:
        recorded.append({"url": url, "json": json, "headers": headers or {}})
        reply = next(reply_iter)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(llm_invoke._TimeoutSession, "post", fake_post)
    monkeypatch.setattr(llm_invoke.time, "sleep", lambda _s: None)
    return client, recorded


def test_ollama_structured_sends_native_api_chat_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, calls = _ollama_client_with_fake_http(
        monkeypatch,
        [
            _FakeOllamaHTTPResponse(
                200, {"message": {"role": "assistant", "content": '{"name": "orders"}'}}
            )
        ],
        model="ollama/qwen3:8b",
        base_url="http://localhost:11434/v1",
        api_key="",
        temperature=0.1,
        max_tokens=2048,
    )

    result = llm_invoke.safe_invoke_with_structured_output(
        client,
        [
            SystemMessage(content="extract"),
            HumanMessage(content="table orders"),
            AIMessage(content="thinking"),
            ToolMessage(content="tool out", tool_call_id="call_1"),
        ],
        _GuidedAnswer,
    )

    assert result == _GuidedAnswer(name="orders")
    assert len(calls) == 1
    assert calls[0]["url"] == "http://localhost:11434/api/chat"
    assert "Authorization" not in calls[0]["headers"]
    payload = calls[0]["json"]
    assert payload == {
        "model": "qwen3:8b",
        "messages": [
            {"role": "system", "content": "extract"},
            {"role": "user", "content": "table orders"},
            {"role": "assistant", "content": "thinking"},
            {"role": "tool", "content": "tool out"},
        ],
        "format": _GuidedAnswer.model_json_schema(),
        "stream": False,
        "options": {"temperature": 0.1, "num_predict": 2048},
    }
    assert "think" not in payload


def test_ollama_cloud_sends_bearer_authorization_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, calls = _ollama_client_with_fake_http(
        monkeypatch,
        [
            _FakeOllamaHTTPResponse(
                200, {"message": {"content": '{"name": "cloud_ok"}'}}
            )
        ],
        model="deepseek-r1:cloud",
        base_url="https://ollama.com/v1",
        api_key="ollama-cloud-secret",
    )

    result = llm_invoke.safe_invoke_with_structured_output(
        client, [HumanMessage(content="hi")], _GuidedAnswer
    )

    assert result == _GuidedAnswer(name="cloud_ok")
    assert calls[0]["url"] == "https://ollama.com/api/chat"
    assert calls[0]["headers"]["Authorization"] == "Bearer ollama-cloud-secret"


def test_bound_ollama_client_overrides_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, calls = _ollama_client_with_fake_http(
        monkeypatch,
        [_FakeOllamaHTTPResponse(200, {"message": {"content": '{"name": "bound"}'}})],
        temperature=0.0,
        max_tokens=1024,
    )

    bound = client.bind(max_tokens=50, temperature=0.3).bind(max_tokens=7)
    result = llm_invoke.safe_invoke_with_structured_output(
        bound, [HumanMessage(content="q")], _GuidedAnswer
    )

    assert result == _GuidedAnswer(name="bound")
    assert calls[0]["json"]["options"] == {"temperature": 0.3, "num_predict": 7}


def test_ollama_strips_markdown_code_fences(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, calls = _ollama_client_with_fake_http(
        monkeypatch,
        [
            _FakeOllamaHTTPResponse(
                200, {"message": {"content": '```json\n{"name": "fenced"}\n```'}}
            )
        ],
    )

    result = llm_invoke.safe_invoke_with_structured_output(
        client, [HumanMessage(content="q")], _GuidedAnswer
    )

    assert result == _GuidedAnswer(name="fenced")
    assert len(calls) == 1


def test_ollama_malformed_json_triggers_self_correcting_validation_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, calls = _ollama_client_with_fake_http(
        monkeypatch,
        [
            _FakeOllamaHTTPResponse(
                200, {"message": {"content": '{"name": "x", "extra": 1}'}}
            ),
            _FakeOllamaHTTPResponse(200, {"message": {"content": '{"name": "fixed"}'}}),
        ],
    )

    result = llm_invoke.safe_invoke_with_structured_output(
        client, [HumanMessage(content="q")], _GuidedAnswer
    )

    assert result == _GuidedAnswer(name="fixed")
    assert len(calls) == 2
    assert calls[1]["json"]["messages"][-1]["role"] == "system"
    assert "did not validate" in calls[1]["json"]["messages"][-1]["content"]


def test_ollama_invalid_json_raises_validation_error_after_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, calls = _ollama_client_with_fake_http(
        monkeypatch,
        [_FakeOllamaHTTPResponse(200, {"message": {"content": "not json at all"}})] * 3,
    )

    with pytest.raises(ValidationError):
        llm_invoke.safe_invoke_with_structured_output(
            client, [HumanMessage(content="q")], _GuidedAnswer
        )
    assert len(calls) == 3


@pytest.mark.parametrize("empty_content", ["", "   ", None])
def test_ollama_empty_or_null_content_is_retried(
    monkeypatch: pytest.MonkeyPatch,
    empty_content: str | None,
) -> None:
    client, calls = _ollama_client_with_fake_http(
        monkeypatch,
        [
            _FakeOllamaHTTPResponse(200, {"message": {"content": empty_content}}),
            _FakeOllamaHTTPResponse(200, {"message": {"content": '{"name": "ok"}'}}),
        ],
    )

    result = llm_invoke.safe_invoke_with_structured_output(
        client, [HumanMessage(content="q")], _GuidedAnswer
    )

    assert result == _GuidedAnswer(name="ok")
    assert len(calls) == 2


def test_exhausted_none_raises_runtime_error_and_triggers_reasoning_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primary, primary_calls = _ollama_client_with_fake_http(
        monkeypatch,
        [_FakeOllamaHTTPResponse(200, {"message": {"content": ""}})] * 3,
    )
    llm_invoke._remember_non_reasoning(primary)

    with pytest.raises(
        RuntimeError, match="LLM returned None for _GuidedAnswer after 3"
    ):
        llm_invoke.safe_invoke_with_structured_output(
            primary, [HumanMessage(content="q")], _GuidedAnswer
        )
    assert len(primary_calls) == 3

    # Through invoke_with_structured_output, the RuntimeError triggers reasoning fallback.
    reasoning_client = MagicMock()
    reasoning_client.model_name = "openai/gpt-5"
    reasoning_client.with_structured_output.return_value.invoke.return_value = (
        _GuidedAnswer(name="from-reasoning")
    )
    primary2, calls2 = _ollama_client_with_fake_http(
        monkeypatch,
        [_FakeOllamaHTTPResponse(200, {"message": {"content": ""}})] * 3,
    )
    llm_invoke._remember_non_reasoning(primary2)
    monkeypatch.setattr(
        llm_invoke, "get_llm_client", lambda **_kwargs: reasoning_client
    )

    result = llm_invoke.invoke_with_structured_output(
        primary2, [HumanMessage(content="q")], _GuidedAnswer
    )

    assert result == _GuidedAnswer(name="from-reasoning")
    assert len(calls2) == 3
    reasoning_client.with_structured_output.assert_called_once()


@pytest.mark.parametrize("status_code", [429, 502, 503, 504])
def test_ollama_transient_http_errors_are_retried(
    monkeypatch: pytest.MonkeyPatch, status_code: int
) -> None:
    client, calls = _ollama_client_with_fake_http(
        monkeypatch,
        [
            _FakeOllamaHTTPResponse(status_code, {"error": "temporary overload"}),
            _FakeOllamaHTTPResponse(200, {"message": {"content": '{"name": "ok"}'}}),
        ],
    )

    result = llm_invoke.safe_invoke_with_structured_output(
        client, [HumanMessage(content="q")], _GuidedAnswer
    )

    assert result == _GuidedAnswer(name="ok")
    assert len(calls) == 2


@pytest.mark.parametrize(
    "exc",
    [
        _requests.exceptions.ReadTimeout("timed out"),
        _requests.exceptions.ConnectionError("connection refused"),
    ],
)
def test_ollama_timeout_and_connection_error_are_retried(
    monkeypatch: pytest.MonkeyPatch, exc: Exception
) -> None:
    client, calls = _ollama_client_with_fake_http(
        monkeypatch,
        [
            exc,
            _FakeOllamaHTTPResponse(200, {"message": {"content": '{"name": "ok"}'}}),
        ],
    )

    result = llm_invoke.safe_invoke_with_structured_output(
        client, [HumanMessage(content="q")], _GuidedAnswer
    )

    assert result == _GuidedAnswer(name="ok")
    assert len(calls) == 2


@pytest.mark.parametrize("status_code", [400, 401, 404])
def test_ollama_client_errors_fail_fast_without_retrying(
    monkeypatch: pytest.MonkeyPatch, status_code: int
) -> None:
    client, calls = _ollama_client_with_fake_http(
        monkeypatch,
        [
            _FakeOllamaHTTPResponse(status_code, {"error": "model not found"}),
            _FakeOllamaHTTPResponse(200, {"message": {"content": '{"name": "ok"}'}}),
        ],
    )

    with pytest.raises(RuntimeError, match=rf"\[{status_code}\]"):
        llm_invoke.safe_invoke_with_structured_output(
            client, [HumanMessage(content="q")], _GuidedAnswer
        )
    assert len(calls) == 1


def test_ollama_endless_bound_chain_does_not_loop() -> None:
    assert llm_invoke._ollama_config_for(MagicMock()) is None


def test_ollama_loopback_http_structured_and_v1_chat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end over real loopback HTTP: /api/chat for structured, /v1 for text."""
    seen: list[tuple[str, dict[str, Any], str | None]] = []

    class _FakeOllamaHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            seen.append((self.path, body, self.headers.get("Authorization")))

            if self.path == "/api/chat":
                payload = {
                    "model": body["model"],
                    "message": {
                        "role": "assistant",
                        "content": '{"name": "customer_orders"}',
                    },
                    "done": True,
                }
            elif self.path == "/v1/chat/completions":
                if body.get("tools"):
                    message_payload: dict[str, Any] = {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "run_sql",
                                    "arguments": '{"query": "SELECT 1"}',
                                },
                            }
                        ],
                    }
                    finish_reason = "tool_calls"
                else:
                    message_payload = {
                        "role": "assistant",
                        "content": "SELECT 1;",
                    }
                    finish_reason = "stop"
                payload = {
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "created": 1700000000,
                    "model": body["model"],
                    "choices": [
                        {
                            "index": 0,
                            "message": message_payload,
                            "finish_reason": finish_reason,
                        }
                    ],
                }
            else:
                self.send_response(404)
                self.end_headers()
                return

            encoded = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeOllamaHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.setattr(llm_invoke, "_API_KEY", "")
        monkeypatch.setattr(llm_invoke, "_BASE_URL", f"http://127.0.0.1:{port}/v1")
        monkeypatch.setattr(llm_invoke, "_MODEL_NAME", "ollama/qwen3:8b")

        client = llm_invoke.get_llm_client(temperature=0.0, max_tokens=256)

        structured = llm_invoke.invoke_with_structured_output(
            client, [SystemMessage(content="Describe table")], _GuidedAnswer
        )
        free_text = llm_invoke.invoke_text(client, "Write a trivial SQL query")
        tool_reply = client.bind_tools(
            [
                {
                    "type": "function",
                    "function": {
                        "name": "run_sql",
                        "description": "Execute SQL",
                        "parameters": {
                            "type": "object",
                            "properties": {"query": {"type": "string"}},
                            "required": ["query"],
                        },
                    },
                }
            ]
        ).invoke([HumanMessage(content="run a query")])
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert structured == _GuidedAnswer(name="customer_orders")
    assert free_text == "SELECT 1;"
    assert tool_reply.tool_calls == [
        {
            "name": "run_sql",
            "args": {"query": "SELECT 1"},
            "id": "call_1",
            "type": "tool_call",
        }
    ]
    assert [path for path, _, _ in seen] == [
        "/api/chat",
        "/v1/chat/completions",
        "/v1/chat/completions",
    ]
    # /api/chat received bare model, schema format, promoted user role, no auth header
    assert seen[0][1]["model"] == "qwen3:8b"
    assert seen[0][1]["format"] == _GuidedAnswer.model_json_schema()
    assert seen[0][1]["messages"] == [{"role": "user", "content": "Describe table"}]
    assert seen[0][2] is None
    # /v1/chat/completions received bare model via ChatOpenAI for text and tool calls
    assert seen[1][1]["model"] == "qwen3:8b"
    assert seen[2][1]["model"] == "qwen3:8b"
    assert seen[2][1]["tools"][0]["function"]["name"] == "run_sql"


def test_ollama_non_json_and_body_error_responses_fail_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bad_json_client, bad_json_calls = _ollama_client_with_fake_http(
        monkeypatch,
        [
            _FakeOllamaHTTPResponse(
                200, ValueError("not json"), text="<html>oops</html>"
            )
        ],
    )
    with pytest.raises(RuntimeError, match="non-JSON response"):
        llm_invoke.safe_invoke_with_structured_output(
            bad_json_client, [HumanMessage(content="q")], _GuidedAnswer
        )
    assert len(bad_json_calls) == 1

    body_err_client, body_err_calls = _ollama_client_with_fake_http(
        monkeypatch,
        [_FakeOllamaHTTPResponse(200, {"error": "context length exceeded"})],
    )
    with pytest.raises(RuntimeError, match="context length exceeded"):
        llm_invoke.safe_invoke_with_structured_output(
            body_err_client, [HumanMessage(content="q")], _GuidedAnswer
        )
    assert len(body_err_calls) == 1
