# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for LLM invocation helpers."""

import contextlib
import json
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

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
    monkeypatch.setattr(llm_invoke, "_REASONING_FALLBACK_CLIENT", None)
    monkeypatch.setattr(llm_invoke, "_THINKING_SUPPORT", {})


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


def test_an_endpoint_ending_in_chat_completions_is_used_as_its_base() -> None:
    client = llm_invoke._build_client(
        model="azure/anthropic/claude-opus-5-5",
        api_key="sk-test",
        base_url="https://inference-api.nvidia.com/v1/chat/completions/",
        temperature=0.0,
        max_tokens=16,
    )

    assert client.openai_api_base == "https://inference-api.nvidia.com/v1"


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
    model: str = "nvidia/nemotron-3.5-lightning-30b-a3b",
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
            model=model,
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
    assert len(payloads) == 3
    assert all(
        p["chat_template_kwargs"] == {"enable_thinking": False} for p in payloads
    )


@pytest.mark.parametrize("hosted", [False, True])
def test_nvidia_retries_a_rejected_switch_once_in_the_same_format(
    monkeypatch: pytest.MonkeyPatch, hosted: bool
) -> None:
    client, payloads = _hosted_chat_nvidia(
        monkeypatch,
        [
            Exception("[400] Unknown field: chat_template_kwargs"),
            '{"name":"x"}',
            '{"name":"y"}',
        ],
        base_url="https://integrate.api.nvidia.com/v1"
        if hosted
        else "http://localhost:8000/v1",
    )
    monkeypatch.setattr(llm_invoke, "RETRY_MAX_ATTEMPTS", 1)
    for name in ("x", "y"):
        result = llm_invoke.safe_invoke_with_structured_output(
            client, [HumanMessage(content="q")], _GuidedAnswer
        )
        assert result.name == name
    assert len(payloads) == 3
    assert payloads[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert all("guided_json" in payload for payload in payloads)
    assert (
        payloads[1]
        == payloads[2]
        == {k: v for k, v in payloads[0].items() if k != "chat_template_kwargs"}
    )


def test_openai_switch_is_cached_per_endpoint_and_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx
    from langchain_openai import ChatOpenAI

    requests = []

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        if (
            request.url.host == "strict.test"
            and body["model"] == "plain"
            and "chat_template_kwargs" in body
        ):
            return httpx.Response(
                422,
                json={
                    "detail": [
                        {
                            "loc": ["body", "chat_template_kwargs"],
                            "type": "extra_forbidden",
                        }
                    ]
                },
            )
        return httpx.Response(200, json=_FakeResponse('{"name":"x"}').json())

    monkeypatch.setattr(llm_invoke, "RETRY_MAX_ATTEMPTS", 1)
    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        for host, model in (
            ("strict", "plain"),
            ("strict", "plain"),
            ("other", "plain"),
            ("strict", "hybrid"),
        ):
            client = ChatOpenAI(
                model=model,
                api_key="test",
                base_url=f"https://{host}.test/v1",
                http_client=http,
                extra_body={"tenant": "test"},
            )
            result = llm_invoke.safe_invoke_with_structured_output(
                client, [HumanMessage(content="q")], _GuidedAnswer
            )
            assert result.name == "x"
            assert client.extra_body == {"tenant": "test"}

    assert [r.get("chat_template_kwargs") for r in requests] == [
        {"enable_thinking": False},
        None,
        None,
        {"enable_thinking": False},
        {"enable_thinking": False},
    ]
    assert all(r["tenant"] == "test" for r in requests)
    assert (
        requests[1]
        == requests[2]
        == {k: v for k, v in requests[0].items() if k != "chat_template_kwargs"}
    )


@pytest.mark.parametrize(
    "message",
    [
        "[400] unknown field: response_format",
        "[422] invalid schema",
        "[401] unauthorized: chat_template_kwargs",
        "chat_template_kwargs not supported",
    ],
)
def test_unrelated_failures_do_not_disable_thinking_control(
    monkeypatch: pytest.MonkeyPatch, message: str
) -> None:
    client, payloads = _hosted_chat_nvidia(
        monkeypatch, [Exception(message), '{"name":"ok"}']
    )
    with pytest.raises(Exception) as error:
        llm_invoke.safe_invoke_with_structured_output(
            client, [HumanMessage(content="q")], _GuidedAnswer
        )
    assert str(error.value) == message
    llm_invoke.safe_invoke_with_structured_output(
        client, [HumanMessage(content="q")], _GuidedAnswer
    )
    assert [p["chat_template_kwargs"] for p in payloads] == [
        {"enable_thinking": False}
    ] * 2


@pytest.mark.parametrize(
    "url", ["https://integrate.api.nvidia.com/v1", "http://local.test/v1"]
)
def test_bound_thinking_choice_wins_and_plain_calls_stay_unchanged(
    monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    client, payloads = _hosted_chat_nvidia(
        monkeypatch, ['{"name":"x"}', "plain"], base_url=url
    )
    template = {"enable_thinking": True, "language": "en"}
    llm_invoke.safe_invoke_with_structured_output(
        client.bind(chat_template_kwargs=template, max_tokens=17),
        [HumanMessage(content="q")],
        _GuidedAnswer,
    )
    assert payloads[0]["chat_template_kwargs"] == template
    assert payloads[0]["max_tokens"] == 17
    assert llm_invoke.invoke_text(client, "q") == "plain"
    assert "chat_template_kwargs" not in payloads[1]


def test_an_echoed_request_does_not_trigger_a_thinking_retry() -> None:
    import requests

    response = requests.Response()
    response.status_code = 422
    response._content = json.dumps(
        {
            "detail": [
                {
                    "type": "extra_forbidden",
                    "loc": ["body", "response_format"],
                    "input": {"chat_template_kwargs": {"enable_thinking": False}},
                }
            ]
        }
    ).encode()
    error = requests.HTTPError(response=response)
    assert not llm_invoke._rejects_thinking(error)


def test_concurrent_first_calls_share_the_rejection(
    caplog: pytest.LogCaptureFixture,
) -> None:
    start = threading.Barrier(4, timeout=5)
    attempted = []

    def send(body: dict) -> str:
        attempted.append(body)
        if "chat_template_kwargs" in body:
            raise Exception("[422] enable_thinking is not supported")
        return "ok"

    def invoke() -> str:
        start.wait()
        return llm_invoke._with_thinking_off(
            "https://user:secret@strict.test:8443/v1?key=hidden", "plain", {}, send
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = [pool.submit(invoke) for _ in range(4)]
        assert [result.result(timeout=5) for result in results] == ["ok"] * 4
    assert len(attempted) == 5
    assert sum("chat_template_kwargs" in body for body in attempted) == 1
    warnings = [
        record.message
        for record in caplog.records
        if "chat_template_kwargs" in record.message
    ]
    assert len(warnings) == 1
    assert "strict.test:8443" in warnings[0] and "plain" in warnings[0]
    assert "secret" not in warnings[0] and "hidden" not in warnings[0]


def test_structured_thinking_skips_claude(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx
    from langchain_openai import ChatOpenAI

    model = "aws/anthropic/claude"
    messages = [HumanMessage(content="q")]
    nvidia, payloads = _hosted_chat_nvidia(monkeypatch, ['{"name":"x"}'], model=model)
    assert (
        llm_invoke.safe_invoke_with_structured_output(
            nvidia, messages, _GuidedAnswer
        ).name
        == "x"
    )

    def respond(request: httpx.Request) -> httpx.Response:
        payloads.append(json.loads(request.content))
        reply = _FakeResponse("").json()
        reply["choices"][0]["message"]["tool_calls"] = [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "_GuidedAnswer", "arguments": '{"name":"x"}'},
            }
        ]
        return httpx.Response(200, json=reply)

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        openai = ChatOpenAI(
            model=model,
            api_key="test",
            base_url="https://claude.test/v1",
            http_client=http,
        )
        assert (
            llm_invoke.safe_invoke_with_structured_output(
                openai, messages, _GuidedAnswer
            ).name
            == "x"
        )
    assert len(payloads) == 2
    assert all("chat_template_kwargs" not in payload for payload in payloads)


@pytest.mark.parametrize("choice", [None, True, False])
@pytest.mark.parametrize("shape", ["guided_json", "nvext", "response_format"])
def test_explicit_thinking_survives_format_selection(
    monkeypatch: pytest.MonkeyPatch, choice: bool | None, shape: str
) -> None:
    client, payloads = _hosted_chat_nvidia(
        monkeypatch, ['{"name":"x"}'], base_url="http://local.test/v1"
    )
    if choice is not None:
        client.model_kwargs = {"chat_template_kwargs": {"enable_thinking": choice}}
    schema = _GuidedAnswer.model_json_schema()
    formats = {
        "guided_json": schema,
        "nvext": {"guided_json": schema},
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "Answer", "schema": schema, "strict": True},
        },
    }
    llm_invoke._structured_nvidia(client).bind(**{shape: formats[shape]}).invoke(
        [HumanMessage(content="q")]
    )
    assert len(payloads) == 1
    assert payloads[0][shape] == formats[shape]
    assert payloads[0]["chat_template_kwargs"] == {"enable_thinking": choice is True}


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
