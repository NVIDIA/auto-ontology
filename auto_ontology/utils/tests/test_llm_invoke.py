# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for LLM invocation helpers."""

import contextlib
import threading
import time
import warnings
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
    monkeypatch.setattr(llm_invoke, "_TOOL_CHOICE_REFUSED_ENDPOINTS", set())


class _Model:
    """Stand-in exposing the model name the way langchain clients do."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name


def test_claude_tool_call_is_forced_by_default() -> None:
    """No ``tool_choice`` key, so langchain names the tool as the choice.

    Unforced, Claude behind an OpenAI-compatible gateway sometimes answers
    a structured-output call in prose instead of calling the tool, and the
    call comes back ``None``. Forcing is the default; endpoints that refuse
    a forced choice are learned at runtime (see the gateway tests below).
    """
    kwargs = _structured_output_kwargs(_Model("aws/anthropic/bedrock-claude-opus-4-8"))

    assert kwargs == {"method": "function_calling"}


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

    assert _structured_output_kwargs(_AltModel()) == {"method": "function_calling"}


class _Answer(BaseModel):
    answer: str


class _FakeGatewayClaude:
    """Claude behind a fake OpenAI-compatible gateway.

    Records the kwargs of every ``with_structured_output`` call and the
    messages of every invoke. *script* holds one outcome per invoke: an
    exception instance is raised, anything else is returned (``None``
    stands for a prose answer with no tool call).
    """

    def __init__(
        self, base_url: str, script: list[Any], model_name: str = "claude-haiku-4-5"
    ) -> None:
        self.model_name = model_name
        self.base_url = base_url
        self._script = list(script)
        self.kwargs_seen: list[dict] = []
        self.messages_seen: list[list[BaseMessage]] = []

    def with_structured_output(self, _schema: Any, **kwargs: Any) -> Any:
        self.kwargs_seen.append(kwargs)
        gateway = self

        class _Structured:
            def invoke(self, messages: list[BaseMessage]) -> Any:
                gateway.messages_seen.append(messages)
                outcome = gateway._script.pop(0)
                if isinstance(outcome, Exception):
                    raise outcome
                return outcome

        return _Structured()


_TOOL_CHOICE_CONFLICT = RuntimeError(
    "The additional field tool_choice/type conflicts with the existing "
    "field toolConfig.toolChoice.tool. Remove tool_choice/type and try again."
)


def _invoke_gateway(
    monkeypatch: pytest.MonkeyPatch, gateway: _FakeGatewayClaude
) -> _Answer:
    monkeypatch.setattr(llm_invoke.time, "sleep", lambda _s: None)
    return llm_invoke.safe_invoke_with_structured_output(
        gateway,  # type: ignore[arg-type]
        [HumanMessage(content="question")],
        _Answer,
    )


def test_gateway_accepting_a_forced_tool_choice_gets_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _FakeGatewayClaude("https://gateway.example/v1", [_Answer(answer="ok")])

    assert _invoke_gateway(monkeypatch, gateway) == _Answer(answer="ok")
    # Forced: no tool_choice key, so langchain names the tool as the choice.
    assert gateway.kwargs_seen == [{"method": "function_calling"}]


def test_refusing_gateway_is_learned_and_retried_unforced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bedrock behind LiteLLM refuses any explicit tool choice.

    The gateway maps tool_choice into ``toolConfig.toolChoice`` *and*
    forwards the original ``tool_choice.type``, and Bedrock refuses the
    pair. That endpoint is remembered and called unforced from then on;
    other endpoints keep getting the forced choice.
    """
    gateway = _FakeGatewayClaude(
        "https://bedrock-gateway.example/v1",
        [_TOOL_CHOICE_CONFLICT, _Answer(answer="ok")],
    )

    assert _invoke_gateway(monkeypatch, gateway) == _Answer(answer="ok")
    assert gateway.kwargs_seen == [
        {"method": "function_calling"},
        {"method": "function_calling", "tool_choice": None},
    ]
    # Learned: the same endpoint is unforced without another refusal...
    assert _structured_output_kwargs(gateway) == {  # type: ignore[arg-type]
        "method": "function_calling",
        "tool_choice": None,
    }
    # ...while a different gateway for the same model stays forced.
    other = _FakeGatewayClaude("https://other-gateway.example/v1", [])
    assert _structured_output_kwargs(other) == {  # type: ignore[arg-type]
        "method": "function_calling"
    }


def test_prose_answer_on_an_unforced_gateway_retries_with_a_reminder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unforced, Claude may answer in prose (``None``); remind it once."""
    gateway = _FakeGatewayClaude(
        "https://bedrock-gateway.example/v1",
        [_TOOL_CHOICE_CONFLICT, None, None, _Answer(answer="ok")],
    )

    assert _invoke_gateway(monkeypatch, gateway) == _Answer(answer="ok")

    # The forced attempt, then unforced retries; the reminder is a system
    # message ahead of the conversation, naming the tool, added once.
    assert len(gateway.messages_seen) == 4
    for sent in gateway.messages_seen[2:]:
        reminders = [
            m
            for m in sent
            if isinstance(m, SystemMessage) and "_Answer" in str(m.content)
        ]
        assert len(reminders) == 1
        assert "Reply only by calling the _Answer tool" in str(reminders[0].content)
        assert sent[0] is reminders[0]


def test_reminder_survives_a_validation_reset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prose then a validation error: the reset must keep the reminder."""
    from pydantic import ValidationError

    try:
        _Answer.model_validate({})
    except ValidationError as exc:
        validation_error = exc
    gateway = _FakeGatewayClaude(
        "https://bedrock-gateway.example/v1",
        [_TOOL_CHOICE_CONFLICT, None, validation_error, _Answer(answer="ok")],
    )

    assert _invoke_gateway(monkeypatch, gateway) == _Answer(answer="ok")

    final = gateway.messages_seen[-1]
    reminders = [
        m for m in final if isinstance(m, SystemMessage) and "_Answer" in str(m.content)
    ]
    assert len(reminders) == 1


def test_unrelated_error_does_not_mark_the_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _FakeGatewayClaude("https://gateway.example/v1", [RuntimeError("boom")])

    with pytest.raises(RuntimeError, match="boom"):
        _invoke_gateway(monkeypatch, gateway)

    assert _structured_output_kwargs(gateway) == {  # type: ignore[arg-type]
        "method": "function_calling"
    }


def test_refusal_is_remembered_only_after_the_unforced_retry_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A matching error alone must not suppress forcing for later calls."""
    gateway = _FakeGatewayClaude(
        "https://bedrock-gateway.example/v1",
        [_TOOL_CHOICE_CONFLICT, RuntimeError("boom")],
    )

    with pytest.raises(RuntimeError, match="boom"):
        _invoke_gateway(monkeypatch, gateway)

    assert gateway.kwargs_seen == [
        {"method": "function_calling"},
        {"method": "function_calling", "tool_choice": None},
    ]
    assert _structured_output_kwargs(gateway) == {  # type: ignore[arg-type]
        "method": "function_calling"
    }


def test_model_only_refusal_is_not_shared_across_gateways(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no URL exposed, the lesson stays within the call that learned it."""
    gateway = _FakeGatewayClaude("", [_TOOL_CHOICE_CONFLICT, _Answer(answer="ok")])

    assert _invoke_gateway(monkeypatch, gateway) == _Answer(answer="ok")
    assert _structured_output_kwargs(gateway) == {  # type: ignore[arg-type]
        "method": "function_calling"
    }


def test_guided_json_error_does_not_mark_tool_choice_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Guided JSON never sends ``tool_choice``, so an error naming it on
    that transport is not evidence the endpoint refuses a forced choice:
    it must surface as-is, not retry the same transport and then record
    the endpoint as refusing."""
    gateway = _FakeGatewayClaude("https://integrate.api.nvidia.com/v1", [])
    calls: list[Any] = []

    def guided(_llm: Any, _messages: Any, _schema: Any) -> _Answer:
        calls.append(1)
        if len(calls) == 1:
            raise _TOOL_CHOICE_CONFLICT
        return _Answer(answer="ok")

    monkeypatch.setattr(llm_invoke, "_is_hosted_chat_nvidia", lambda _llm: True)
    monkeypatch.setattr(llm_invoke, "_invoke_guided_json", guided)

    with pytest.raises(RuntimeError, match="tool_choice"):
        _invoke_gateway(monkeypatch, gateway)

    assert len(calls) == 1
    assert _structured_output_kwargs(gateway) == {  # type: ignore[arg-type]
        "method": "function_calling"
    }


def test_overload_error_naming_tool_choice_backs_off_before_falling_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rate-limit error that merely mentions ``tool_choice`` is overload,
    not a refusal: it must take the backoff retry (forced again, consuming
    an attempt) instead of retrying unforced at once while the gateway is
    asking callers to slow down."""
    gateway = _FakeGatewayClaude(
        "https://bedrock-gateway.example/v1",
        [
            RuntimeError("429 Too Many Requests: tool_choice rejected for now"),
            _Answer(answer="ok"),
        ],
    )
    sleeps: list[float] = []
    monkeypatch.setattr(llm_invoke.time, "sleep", sleeps.append)

    result = llm_invoke.safe_invoke_with_structured_output(
        gateway,  # type: ignore[arg-type]
        [HumanMessage(content="question")],
        _Answer,
    )

    assert result == _Answer(answer="ok")
    assert gateway.kwargs_seen == [
        {"method": "function_calling"},
        {"method": "function_calling"},
    ]
    assert len(sleeps) == 1
    # Overload proves nothing about forcing, so nothing was learned.
    assert _structured_output_kwargs(gateway) == {  # type: ignore[arg-type]
        "method": "function_calling"
    }


def test_unrelated_error_mentioning_tool_choice_is_not_a_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An error that merely mentions ``tool_choice`` without explicitly
    rejecting it is not a refusal: it must not trigger an immediate
    unforced resend (an extra dispatch, even past the final attempt).
    A retryable one takes the backoff retry, still forced; nothing is
    learned about the endpoint."""

    class InternalServerError(Exception):
        pass

    gateway = _FakeGatewayClaude(
        "https://bedrock-gateway.example/v1",
        [
            InternalServerError("upstream failure while handling tool_choice"),
            _Answer(answer="ok"),
        ],
    )
    sleeps: list[float] = []
    monkeypatch.setattr(llm_invoke.time, "sleep", sleeps.append)

    result = llm_invoke.safe_invoke_with_structured_output(
        gateway,  # type: ignore[arg-type]
        [HumanMessage(content="question")],
        _Answer,
    )

    assert result == _Answer(answer="ok")
    assert gateway.kwargs_seen == [
        {"method": "function_calling"},
        {"method": "function_calling"},
    ]
    assert len(sleeps) == 1
    assert _structured_output_kwargs(gateway) == {  # type: ignore[arg-type]
        "method": "function_calling"
    }


@pytest.mark.parametrize(
    "request_id",
    [
        "req-429abc",
        # Hyphen-delimited segments: \b429\b matches these, so the status
        # pattern must also exclude hyphens around the digits.
        "req-429-abc",
        "123e4567-e89b-429-81ab-123456789abc",
        "req-503-abc",
    ],
)
def test_request_id_containing_429_does_not_block_the_fallback(
    monkeypatch: pytest.MonkeyPatch,
    request_id: str,
) -> None:
    """A request identifier is not a rate limit: an ID carrying a 429/503
    segment must not read as overload and block the unforced retry for a
    real refusal."""
    gateway = _FakeGatewayClaude(
        "https://bedrock-gateway.example/v1",
        [
            RuntimeError(f"tool_choice is not supported request_id={request_id}"),
            _Answer(answer="ok"),
        ],
    )
    sleeps: list[float] = []
    monkeypatch.setattr(llm_invoke.time, "sleep", sleeps.append)

    result = llm_invoke.safe_invoke_with_structured_output(
        gateway,  # type: ignore[arg-type]
        [HumanMessage(content="question")],
        _Answer,
    )

    assert result == _Answer(answer="ok")
    assert gateway.kwargs_seen == [
        {"method": "function_calling"},
        {"method": "function_calling", "tool_choice": None},
    ]
    assert sleeps == []


def test_explicit_400_tool_choice_rejection_falls_back_unforced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 400 BadRequestError naming tool_choice is a refusal even though
    the "litellm" provider token makes the error look retryable."""

    class BadRequestError(Exception):
        status_code = 400

    gateway = _FakeGatewayClaude(
        "https://bedrock-gateway.example/v1",
        [
            BadRequestError("litellm.BadRequestError: tool_choice is not supported"),
            _Answer(answer="ok"),
        ],
    )

    assert _invoke_gateway(monkeypatch, gateway) == _Answer(answer="ok")
    assert gateway.kwargs_seen == [
        {"method": "function_calling"},
        {"method": "function_calling", "tool_choice": None},
    ]


def test_reminder_names_the_registered_tool_title(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Langchain registers the tool under the JSON-schema title, so the
    prose-answer reminder must use it, not the schema class name."""
    from pydantic import ConfigDict

    class _Titled(BaseModel):
        model_config = ConfigDict(title="CustomAnswerTool")

        answer: str

    gateway = _FakeGatewayClaude(
        "https://bedrock-gateway.example/v1",
        [_TOOL_CHOICE_CONFLICT, None, _Titled(answer="ok")],
    )
    monkeypatch.setattr(llm_invoke.time, "sleep", lambda _s: None)

    result = llm_invoke.safe_invoke_with_structured_output(
        gateway,  # type: ignore[arg-type]
        [HumanMessage(content="question")],
        _Titled,
    )

    assert result == _Titled(answer="ok")
    reminders = [
        m
        for m in gateway.messages_seen[-1]
        if isinstance(m, SystemMessage) and "Reply only by calling" in str(m.content)
    ]
    assert len(reminders) == 1
    assert "CustomAnswerTool" in str(reminders[0].content)


def test_schema_tool_name_logs_title_lookup_failure_and_falls_back(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A schema whose model_json_schema() raises must not fail silently:
    the lookup error is logged and the class name is used as fallback."""

    class _BrokenSchema(BaseModel):
        answer: str

        @classmethod
        def model_json_schema(cls, *args: Any, **kwargs: Any) -> dict[str, Any]:
            raise RuntimeError("schema generation exploded")

    with caplog.at_level("WARNING", logger=llm_invoke.logger.name):
        assert llm_invoke._schema_tool_name(_BrokenSchema) == "_BrokenSchema"

    assert "falling back to the class name" in caplog.text
    assert "schema generation exploded" in caplog.text


def test_guided_json_empty_answer_gets_no_tool_reminder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Guided JSON supplies no tool, so its empty-answer retry must not
    carry the prose-answer tool reminder -- even when this endpoint was
    learned as refusing a forced choice by a function-calling client
    sharing the URL."""
    gateway = _FakeGatewayClaude("https://integrate.api.nvidia.com/v1", [])
    llm_invoke._remember_tool_choice_refusal(gateway)  # type: ignore[arg-type]
    seen: list[list[BaseMessage]] = []

    def guided(_llm: Any, messages: Any, _schema: Any) -> Any:
        seen.append(messages)
        return None if len(seen) == 1 else _Answer(answer="ok")

    monkeypatch.setattr(llm_invoke, "_is_hosted_chat_nvidia", lambda _llm: True)
    monkeypatch.setattr(llm_invoke, "_invoke_guided_json", guided)

    assert _invoke_gateway(monkeypatch, gateway) == _Answer(answer="ok")
    assert len(seen) == 2
    for sent in seen:
        assert not any("Reply only by calling" in str(m.content) for m in sent)


def test_refusal_warning_does_not_log_url_credentials(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    gateway = _FakeGatewayClaude(
        "https://user:secret@gateway.example/v1?token=secret",
        [_TOOL_CHOICE_CONFLICT, _Answer(answer="ok")],
    )

    with caplog.at_level("WARNING"):
        assert _invoke_gateway(monkeypatch, gateway) == _Answer(answer="ok")

    assert "gateway.example" in caplog.text
    assert "secret" not in caplog.text
    assert "user" not in caplog.text
    # The process-wide refused set has no eviction, so it must not retain
    # the credential-bearing URL either -- only a hash of it. The lesson
    # still applies to this endpoint, and a different path on the same
    # host is a different endpoint.
    stored = repr(llm_invoke._TOOL_CHOICE_REFUSED_ENDPOINTS)
    assert "secret" not in stored
    assert "user" not in stored
    assert "gateway.example" not in stored
    assert _structured_output_kwargs(gateway) == {  # type: ignore[arg-type]
        "method": "function_calling",
        "tool_choice": None,
    }
    other_path = _FakeGatewayClaude(
        "https://user:secret@gateway.example/other?token=secret", []
    )
    assert _structured_output_kwargs(other_path) == {  # type: ignore[arg-type]
        "method": "function_calling"
    }


@pytest.mark.parametrize("diagnostic", ["429", "503"])
def test_400_conflict_with_diagnostic_overload_number_still_falls_back(
    monkeypatch: pytest.MonkeyPatch,
    diagnostic: str,
) -> None:
    """A 400 explicit conflict is a refusal even when its diagnostic body
    contains a standalone 429/503 in unrelated metadata: the status the
    exception carries wins over numbers in the message text, so the
    unforced fallback runs at once instead of retrying forced."""

    class BadRequestError(Exception):
        status_code = 400

    gateway = _FakeGatewayClaude(
        "https://bedrock-gateway.example/v1",
        [
            BadRequestError(
                "The additional field tool_choice/type conflicts with the "
                "existing field toolConfig.toolChoice.tool. Remove "
                f"tool_choice/type and try again. upstream_quota_hint: {diagnostic}"
            ),
            _Answer(answer="ok"),
        ],
    )
    sleeps: list[float] = []
    monkeypatch.setattr(llm_invoke.time, "sleep", sleeps.append)

    result = llm_invoke.safe_invoke_with_structured_output(
        gateway,  # type: ignore[arg-type]
        [HumanMessage(content="question")],
        _Answer,
    )

    assert result == _Answer(answer="ok")
    assert gateway.kwargs_seen == [
        {"method": "function_calling"},
        {"method": "function_calling", "tool_choice": None},
    ]
    assert sleeps == []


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


def test_text_non_reasoning_call_falls_back_once(monkeypatch: Any) -> None:
    primary = object()
    reasoning = object()
    llm_invoke._remember_non_reasoning(primary)
    calls: list[object] = []

    def once(llm: object, _prompt: str) -> str:
        calls.append(llm)
        if llm is primary:
            raise RuntimeError("connection error")
        return "ok"

    monkeypatch.setattr(llm_invoke, "_safe_invoke_text", once)
    monkeypatch.setattr(llm_invoke, "get_llm_client", lambda **_kwargs: reasoning)

    assert llm_invoke.safe_invoke_text(primary, "question") == "ok"
    assert calls == [primary, reasoning]


def test_text_nr_uses_reasoning_when_non_reasoning_client_is_unavailable(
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
        "_safe_invoke_text",
        lambda llm, _prompt: calls.append(llm) or "ok",
    )

    assert llm_invoke.safe_invoke_text_nr("question") == "ok"
    assert calls == [reasoning]


def test_text_fallback_is_not_attempted_twice(monkeypatch: Any) -> None:
    primary = object()
    reasoning = object()
    calls: list[object] = []

    def once(llm: object, _prompt: str) -> str:
        calls.append(llm)
        raise RuntimeError("429")

    monkeypatch.setattr(llm_invoke, "_NON_REASONING_API_KEY", "sk-test")
    monkeypatch.setattr(llm_invoke, "_build_client", lambda **_kwargs: primary)
    monkeypatch.setattr(llm_invoke, "_safe_invoke_text", once)
    monkeypatch.setattr(llm_invoke, "get_llm_client", lambda **_kwargs: reasoning)

    try:
        llm_invoke.safe_invoke_text_nr("question")
    except RuntimeError as exc:
        assert "429" in str(exc)
    else:
        raise AssertionError("both models failing must raise")

    assert calls == [primary, reasoning]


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
    contents: list[str],
    base_url: str = "https://integrate.api.nvidia.com/v1",
) -> tuple[Any, list[dict]]:
    """A real ``ChatNVIDIA`` whose HTTP call returns *contents* in turn."""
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
        return _FakeResponse(next(replies))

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
