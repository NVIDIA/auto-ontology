# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Who may be chosen as an owner, and who may edit a row.

An owner is one account or one group. An account may edit when its own role
grants the required permission. Membership in the group that owns the row
also grants that group's permission for this row only. Thus a viewer in an
admin owner group may edit the group's row without gaining access to other
rows.

The gateway is what names the caller, and it proves itself with a token the
backend checks before any route runs. A write that arrives without a caller
is refused: there is no one to authorize.
"""

from __future__ import annotations

from fastapi import HTTPException, Request

from auto_ontology.dal import groups as groups_dal
from auto_ontology.dal.owners import EditSubject
from auto_ontology.dal.schema import GroupRole
from auto_ontology.server.identity import resolve_internal_user
from auto_ontology.server.users import postgres_dal
from auto_ontology.server.users.permissions import permissions_for_role


class UnassignableOwner(ValueError):
    """The id is not an account or a group allowed to own this kind of row."""

    def __init__(self, owner_id: str) -> None:
        self.owner_id = owner_id
        super().__init__(
            f"Owner {owner_id!r} is not a user or group that can edit this"
        )


def normalize_owner_id(value: str | None) -> str | None:
    """Blank means unassigned. A non-blank id is returned trimmed."""
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def decide_edit(*, role: str | None, permission: str) -> bool:
    """Whether a role that holds *permission* may edit.

    The stored owner is not an argument. An admin always may. Anyone else
    may when *permission* is one their role grants.
    """
    if role == GroupRole.ADMIN:
        return True
    return permission in permissions_for_role(role or "")


def can_edit_entity(*, user_id: str, subject: EditSubject) -> bool:
    """Whether the account's role or the row's owner group permits this edit."""
    if decide_edit(
        role=postgres_dal.get_user_role(user_id), permission=subject.permission
    ):
        return True
    if subject.owner_id is None:
        return False

    owner_group = groups_dal.get_group(subject.owner_id)
    if owner_group is None:
        return False
    is_member = any(member["id"] == user_id for member in owner_group["users"])
    return is_member and subject.permission in permissions_for_role(owner_group["role"])


def require_assignable(owner_id: str | None, permission: str) -> str | None:
    """*owner_id* when it may own a row gated by *permission*, or null to clear.

    Raises :class:`UnassignableOwner` when the id names nothing, or names an
    account or group whose role does not grant *permission*.
    """
    if owner_id is None:
        return None
    account = groups_dal.get_account(owner_id)
    if account is not None:
        role = account["role"] or GroupRole.VIEWER
        if permission in permissions_for_role(role):
            return owner_id
        raise UnassignableOwner(owner_id)
    group = groups_dal.get_group(owner_id)
    if group is not None and permission in permissions_for_role(group["role"]):
        return owner_id
    raise UnassignableOwner(owner_id)


def _caller(request: Request) -> str:
    """The gateway-named caller, or a 401 that says an authenticated user is needed.

    Resolved with ``required=False`` so the message is not the conversation one
    ``resolve_internal_user`` raises for chat.
    """
    user_id = resolve_internal_user(request, required=False)
    if not user_id:
        raise HTTPException(status_code=401, detail="Authenticated user required")
    return user_id


def enforce_edit(request: Request, subject: EditSubject) -> None:
    """403 when neither the caller's role nor the owner group permits the edit.

    401 when the gateway named no caller. The row's owner is consulted only
    when it names a group containing the caller.
    """
    user_id = _caller(request)
    if can_edit_entity(user_id=user_id, subject=subject):
        return
    raise HTTPException(
        status_code=403, detail="You do not have permission to edit this"
    )


def require_admin(request: Request) -> str:
    """The caller's id: 401 with no caller, 403 when the caller is not an admin.

    The caller is the identity the gateway forwarded, never a value from the
    request body or query, which the client chooses.
    """
    user_id = _caller(request)
    if not postgres_dal.is_admin(user_id):
        raise HTTPException(
            status_code=403, detail="Only admins can perform this action"
        )
    return user_id


def owner_from_body(value: str | None, permission: str) -> str | None:
    """The owner a write asked for, or 400 when it cannot be assigned."""
    try:
        return require_assignable(normalize_owner_id(value), permission)
    except UnassignableOwner as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
