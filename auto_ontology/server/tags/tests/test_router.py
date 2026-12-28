# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The system-managed ``PII`` tag can be neither deleted nor renamed.

PII detection finds the tag by name on every ingestion pass, so losing it or
its name would split PII labels across two tags. The route is the one gate
every caller -- the settings page and a direct API call alike -- goes through.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from auto_ontology.server import owners
from auto_ontology.server.identity import INTERNAL_USER_HEADER
from auto_ontology.server.models import TagTargetType
from auto_ontology.server.tags import router
from auto_ontology.server.tags.router import (
    TagUpdate,
    delete_tag,
    detach_tag,
    update_tag,
)


def _tag(name: str) -> dict[str, Any]:
    return {"id": "tag-1", "name": name}


@pytest.fixture
def writes(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []
    monkeypatch.setattr(
        router.dal, "delete_tag", lambda tag_id: calls.append("delete") or True
    )
    monkeypatch.setattr(
        router.dal,
        "update_tag",
        lambda **kwargs: calls.append("update") or _tag(kwargs["name"]),
    )
    monkeypatch.setattr(router, "require_admin", lambda _request: "admin-1")
    return calls


@pytest.fixture
def unchecked_target(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep cascade tests focused on tag cleanup, not entity authorization."""
    monkeypatch.setattr(router, "edit_subject", lambda _item_id: None)


@pytest.mark.parametrize("name", ["PII", "pii", " Pii "])
def test_the_pii_tag_cannot_be_deleted(
    monkeypatch: pytest.MonkeyPatch, writes: list[str], name: str
) -> None:
    monkeypatch.setattr(router.dal, "get_tag", lambda tag_id: _tag(name))

    with pytest.raises(HTTPException) as refused:
        delete_tag(None, "tag-1")  # type: ignore[arg-type]

    assert refused.value.status_code == 403
    assert writes == []


def test_the_pii_tag_cannot_be_renamed(
    monkeypatch: pytest.MonkeyPatch, writes: list[str]
) -> None:
    monkeypatch.setattr(router.dal, "get_tag", lambda tag_id: _tag("PII"))

    with pytest.raises(HTTPException) as refused:
        update_tag(None, "tag-1", TagUpdate(name="Personal"))  # type: ignore[arg-type]

    assert refused.value.status_code == 403
    assert writes == []


def test_an_ordinary_tag_is_still_deleted(
    monkeypatch: pytest.MonkeyPatch, writes: list[str]
) -> None:
    monkeypatch.setattr(router.dal, "get_tag", lambda tag_id: _tag("GDPR"))

    response = delete_tag(None, "tag-1")  # type: ignore[arg-type]

    assert response == {"data": {"id": "tag-1"}}
    assert writes == ["delete"]


def test_an_unknown_tag_is_still_a_404(
    monkeypatch: pytest.MonkeyPatch, writes: list[str]
) -> None:
    monkeypatch.setattr(router.dal, "get_tag", lambda tag_id: None)

    with pytest.raises(HTTPException) as refused:
        delete_tag(None, "tag-1")  # type: ignore[arg-type]

    assert refused.value.status_code == 404
    assert writes == []


def test_detaching_pii_from_a_column_untags_its_attributes(
    monkeypatch: pytest.MonkeyPatch,
    unchecked_target: None,
) -> None:
    seen: list[tuple[str, str]] = []
    monkeypatch.setattr(router.dal, "detach_tag", lambda **_k: [])
    monkeypatch.setattr(router.dal, "get_tag", lambda _tag_id: _tag("PII"))
    monkeypatch.setattr(router.dal, "is_protected_tag", lambda tag: True)
    monkeypatch.setattr(router, "write_transaction", nullcontext)
    monkeypatch.setattr(
        router,
        "untag_attributes_of_column",
        lambda column_id, tag_id: seen.append((column_id, tag_id)),
    )

    assert detach_tag(None, "tag-1", TagTargetType.COLUMN, "col-1") == {  # type: ignore[arg-type]
        "data": [],
        "count": 0,
    }
    assert seen == [("col-1", "tag-1")]


def test_detaching_pii_from_a_term_does_not_untag_attributes(
    monkeypatch: pytest.MonkeyPatch,
    unchecked_target: None,
) -> None:
    monkeypatch.setattr(router.dal, "detach_tag", lambda **_k: [])
    monkeypatch.setattr(router.dal, "get_tag", lambda _tag_id: _tag("PII"))

    def unexpected(_column_id: str, _tag_id: str) -> None:
        raise AssertionError("only a column detach cascades to attributes")

    monkeypatch.setattr(router, "untag_attributes_of_column", unexpected)

    detach_tag(None, "tag-1", TagTargetType.TERM, "term-1")  # type: ignore[arg-type]


def test_detaching_an_ordinary_tag_from_a_column_does_not_untag_attributes(
    monkeypatch: pytest.MonkeyPatch,
    unchecked_target: None,
) -> None:
    monkeypatch.setattr(router.dal, "detach_tag", lambda **_k: [])
    monkeypatch.setattr(router.dal, "get_tag", lambda _tag_id: _tag("GDPR"))
    monkeypatch.setattr(router.dal, "is_protected_tag", lambda tag: False)

    def unexpected(_column_id: str, _tag_id: str) -> None:
        raise AssertionError("only the PII tag cascades from a column")

    monkeypatch.setattr(router, "untag_attributes_of_column", unexpected)

    detach_tag(None, "tag-1", TagTargetType.COLUMN, "col-1")  # type: ignore[arg-type]


def _client() -> TestClient:
    app = FastAPI()
    app.include_router(router.router)
    return TestClient(app)


_ADMIN_WRITES = [
    ("post", "/tags", {"json": {"name": "GDPR"}}),
    ("patch", "/tags/tag-1", {"json": {"name": "GDPR"}}),
    ("delete", "/tags/tag-1", {}),
]


@pytest.mark.parametrize(("method", "path", "kwargs"), _ADMIN_WRITES)
def test_a_tag_write_naming_nobody_is_401(
    monkeypatch: pytest.MonkeyPatch, method: str, path: str, kwargs: dict
) -> None:
    monkeypatch.setattr(owners.postgres_dal, "get_user_role", lambda _id: "admin")

    assert getattr(_client(), method)(path, **kwargs).status_code == 401


@pytest.mark.parametrize(("method", "path", "kwargs"), _ADMIN_WRITES)
def test_a_viewer_tag_write_is_403_before_any_lookup(
    monkeypatch: pytest.MonkeyPatch, method: str, path: str, kwargs: dict
) -> None:
    monkeypatch.setattr(owners.postgres_dal, "get_user_role", lambda _id: "viewer")

    def reached(*_a: object, **_k: object) -> None:
        pytest.fail("A refused request must not reach the store")

    for name in ("get_tag", "create_tag", "update_tag", "delete_tag"):
        monkeypatch.setattr(router.dal, name, reached)

    response = getattr(_client(), method)(
        path, headers={INTERNAL_USER_HEADER: "viewer-1"}, **kwargs
    )

    assert response.status_code == 403


def test_an_admin_may_create_a_tag_and_is_credited(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(owners.postgres_dal, "get_user_role", lambda _id: "admin")
    seen: dict[str, Any] = {}

    def create(**kwargs: Any) -> dict[str, Any]:
        seen.update(kwargs)
        return {**_tag(kwargs["name"]), "created": 0, "modified": 0}

    monkeypatch.setattr(router.dal, "create_tag", create)
    response = _client().post(
        "/tags", json={"name": "GDPR"}, headers={INTERNAL_USER_HEADER: "admin-1"}
    )

    assert response.status_code == 201
    assert seen["created_by"] == "admin-1"
