# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Who may edit a row through an account role or its owner group."""

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from auto_ontology.dal.owners import CATALOG_EDIT, EditSubject
from auto_ontology.server import owners
from auto_ontology.server.identity import (
    AUTH_SECRET_ENV,
    INTERNAL_AUTH_SECRET_ENV,
    INTERNAL_USER_HEADER,
    INTERNAL_USER_SIGNATURE_HEADER,
    build_internal_identity_headers,
    sign_internal_user,
)
from auto_ontology.server.owners import (
    can_edit_entity,
    decide_edit,
    enforce_edit,
    normalize_owner_id,
)

#: A permission a viewer does not hold, so the tests can tell a granted
#: permission from a role that simply lacks it.
_WITHOUT = "zone:manage"


def test_admin_can_edit() -> None:
    assert decide_edit(role="admin", permission=CATALOG_EDIT)
    assert decide_edit(role="admin", permission=_WITHOUT)


def test_a_viewer_cannot_edit_the_catalog() -> None:
    assert not decide_edit(role="viewer", permission=CATALOG_EDIT)
    assert not decide_edit(role="viewer", permission=_WITHOUT)


def test_a_missing_role_cannot_edit() -> None:
    assert not decide_edit(role=None, permission=CATALOG_EDIT)


def test_viewer_can_edit_row_owned_by_their_admin_group(monkeypatch) -> None:
    monkeypatch.setattr(owners.postgres_dal, "get_user_role", lambda _user_id: "viewer")
    monkeypatch.setattr(
        owners.groups_dal,
        "get_group",
        lambda _group_id: {
            "role": "admin",
            "users": [{"id": "viewer-1"}],
        },
    )

    assert can_edit_entity(
        user_id="viewer-1",
        subject=EditSubject(permission=CATALOG_EDIT, owner_id="group-1"),
    )


def test_viewer_cannot_use_an_admin_group_that_does_not_own_the_row(
    monkeypatch,
) -> None:
    monkeypatch.setattr(owners.postgres_dal, "get_user_role", lambda _user_id: "viewer")
    monkeypatch.setattr(owners.groups_dal, "get_group", lambda _owner_id: None)

    assert not can_edit_entity(
        user_id="viewer-1",
        subject=EditSubject(permission=CATALOG_EDIT, owner_id="another-owner"),
    )


def test_owner_group_must_grant_the_required_permission(monkeypatch) -> None:
    monkeypatch.setattr(owners.postgres_dal, "get_user_role", lambda _user_id: "viewer")
    monkeypatch.setattr(
        owners.groups_dal,
        "get_group",
        lambda _group_id: {
            "role": "viewer",
            "users": [{"id": "viewer-1"}],
        },
    )

    assert not can_edit_entity(
        user_id="viewer-1",
        subject=EditSubject(permission=CATALOG_EDIT, owner_id="group-1"),
    )


def test_blank_owner_id_means_unassigned() -> None:
    assert normalize_owner_id("  ") is None
    assert normalize_owner_id(" user-1 ") == "user-1"
    assert normalize_owner_id(None) is None


def _request(headers: dict[str, str]) -> Request:
    return Request(
        {
            "type": "http",
            "headers": [
                (k.lower().encode("ascii"), v.encode("utf-8"))
                for k, v in headers.items()
            ],
        }
    )


def test_enforce_edit_rejects_missing_identity_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(INTERNAL_AUTH_SECRET_ENV, "owners-test-secret")
    with pytest.raises(HTTPException) as refused:
        enforce_edit(
            _request({}),
            EditSubject(permission=CATALOG_EDIT, owner_id=None),
        )
    assert refused.value.status_code == 401


def test_enforce_edit_rejects_forged_or_unverified_identity_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(INTERNAL_AUTH_SECRET_ENV, "owners-test-secret")
    monkeypatch.setattr(owners.postgres_dal, "get_user_role", lambda _uid: "admin")

    # Missing signature
    with pytest.raises(HTTPException) as missing_sig:
        enforce_edit(
            _request({INTERNAL_USER_HEADER: "admin-1"}),
            EditSubject(permission=CATALOG_EDIT, owner_id=None),
        )
    assert missing_sig.value.status_code == 401

    # Cross-user signature replay
    with pytest.raises(HTTPException) as replayed:
        enforce_edit(
            _request(
                {
                    INTERNAL_USER_HEADER: "admin-1",
                    INTERNAL_USER_SIGNATURE_HEADER: sign_internal_user("viewer-1"),
                }
            ),
            EditSubject(permission=CATALOG_EDIT, owner_id=None),
        )
    assert replayed.value.status_code == 401

    # Unconfigured secret fails closed
    valid_headers = build_internal_identity_headers("admin-1")
    monkeypatch.delenv(INTERNAL_AUTH_SECRET_ENV, raising=False)
    monkeypatch.delenv(AUTH_SECRET_ENV, raising=False)
    with pytest.raises(HTTPException) as no_secret:
        enforce_edit(
            _request(valid_headers),
            EditSubject(permission=CATALOG_EDIT, owner_id=None),
        )
    assert no_secret.value.status_code == 401


def test_enforce_edit_allows_signed_admin_and_blocks_signed_viewer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(INTERNAL_AUTH_SECRET_ENV, "owners-test-secret")
    monkeypatch.setattr(
        owners.postgres_dal,
        "get_user_role",
        lambda uid: "admin" if uid == "admin-1" else "viewer",
    )
    subject = EditSubject(permission=CATALOG_EDIT, owner_id=None)

    enforce_edit(_request(build_internal_identity_headers("admin-1")), subject)

    with pytest.raises(HTTPException) as forbidden:
        enforce_edit(_request(build_internal_identity_headers("viewer-1")), subject)
    assert forbidden.value.status_code == 403
