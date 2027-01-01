# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
from fastapi import HTTPException

from auto_ontology.server.chat import router


@pytest.mark.parametrize(
    "extra",
    [
        {"target_db": "warehouse"},
        {"prediction": True},
        {"conversation_id": "3f2504e0-4f89-41d3-9a0c-0305e82c3301"},
        {"evidence": "estimate"},
    ],
)
def test_transcript_question_rejects_database_and_history_options(extra: dict) -> None:
    from pydantic import ValidationError
    from auto_ontology.server.chat.helpers import TranscriptQuestion

    with pytest.raises(ValidationError, match="Extra inputs"):
        TranscriptQuestion(
            question="What changed?", conversation_ids=["project"], **extra
        )


def test_transcript_selection_requires_nonempty_ids() -> None:
    from pydantic import ValidationError
    from auto_ontology.server.chat.helpers import TranscriptQuestion

    assert TranscriptQuestion(
        question="What changed?",
        conversation_ids=[" session "],
    ).conversation_ids == ["session"]
    for ids in ([], ["  "], "session", ["s"] * 65):
        with pytest.raises(ValidationError):
            TranscriptQuestion(question="What changed?", conversation_ids=ids)


@pytest.mark.parametrize("available,expected_status", [(False, 503), (True, 404)])
def test_unavailable_transcript_lookup_is_not_an_empty_scope(
    monkeypatch: pytest.MonkeyPatch, available: bool, expected_status: int
) -> None:
    import asyncio
    from starlette.requests import Request
    from auto_ontology.server.chat.helpers import TranscriptQuestion

    monkeypatch.setattr(
        router,
        "resolve_internal_user",
        lambda req, *, required: "test-user" if required else None,
    )
    monkeypatch.setattr(router, "is_flag_enabled", lambda key: True)

    def lookup(owner: router.SelectedUploads, scope: None) -> set:
        assert (
            owner == router.SelectedUploads("test-user", ("meetings",))
            and scope is None
        )
        if not available:
            raise ConnectionError("store unavailable")
        return set()

    monkeypatch.setattr(router, "owned_transcripts", lookup)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(
            router.transcript_completions(
                TranscriptQuestion(
                    question="Which room?", conversation_ids=["meetings"]
                ),
                Request({"type": "http"}),
            )
        )
    assert exc.value.status_code == expected_status


@pytest.mark.parametrize(
    "pairs,ids,status",
    [
        ({("legacy-a", "meeting"), ("legacy-b", "meeting")}, ["meeting"], 409),
        ({("shared", "meeting")}, ["meeting", "missing"], 404),
    ],
)
def test_partial_or_ambiguous_selection_does_not_start_a_worker(
    monkeypatch: pytest.MonkeyPatch,
    pairs: set[tuple[str, str]],
    ids: list[str],
    status: int,
) -> None:
    import asyncio
    from starlette.requests import Request
    from auto_ontology.server.chat.helpers import TranscriptQuestion

    monkeypatch.setattr(router, "resolve_internal_user", lambda *_a, **_kw: "u1")
    monkeypatch.setattr(router, "is_flag_enabled", lambda _key: True)
    monkeypatch.setattr(router, "owned_transcripts", lambda *_args: pairs)
    monkeypatch.setattr(router, "get_pool", lambda: pytest.fail("acquired a worker"))
    with pytest.raises(HTTPException) as exc:
        asyncio.run(
            router.transcript_completions(
                TranscriptQuestion(question="Where?", conversation_ids=ids),
                Request({"type": "http"}),
            )
        )
    assert exc.value.status_code == status


@pytest.fixture
def catalog_databases(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        router.datasources_dal,
        "fetch_databases",
        lambda zone_ids=None: [
            {
                "id": "42d62c22-b1c4-4ed7-8173-6aec9e2bd432",
                "name": "wideworldimporters",
            }
        ],
    )


def test_resolves_catalog_database_uuid_to_name(catalog_databases: None) -> None:
    assert (
        router._resolve_chat_target_db("42d62c22-b1c4-4ed7-8173-6aec9e2bd432")
        == "wideworldimporters"
    )


def test_resolves_database_name_case_insensitively(
    catalog_databases: None,
) -> None:
    assert router._resolve_chat_target_db("WIDEWORLDIMPORTERS") == "wideworldimporters"


def test_rejects_unknown_target_database(catalog_databases: None) -> None:
    with pytest.raises(HTTPException) as exc_info:
        router._resolve_chat_target_db("unknown")

    assert exc_info.value.status_code == 422
    assert "does not match a catalog database UUID or name" in exc_info.value.detail
