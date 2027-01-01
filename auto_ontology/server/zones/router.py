# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""API route handlers for semantic zones."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel

from auto_ontology.dal import zones as dal
from auto_ontology.server.owners import require_admin
from auto_ontology.server.responses import IdResponse, ZoneListResponse, ZoneResponse

router = APIRouter()


class ZoneCreate(BaseModel):
    name: str
    description: str | None = None
    color: str
    items: list[str]
    members: list[str] = []  # account and group ids assigned to the zone
    # Who owns the zone: a user or group id, or null for nobody. Left out, it is
    # the requesting user.
    owner_id: str | None = None
    # Ignored: the caller is the identity the gateway forwarded. Kept so
    # existing clients that still send it are not rejected.
    created_by: str | None = None


class ZoneUpdate(BaseModel):
    name: str | None = None
    description: str | None = None
    color: str | None = None
    items: list[str] | None = None
    members: list[str] | None = None
    owner_id: str | None = None  # null clears the owner; left out keeps it


class ZoneStatusUpdate(BaseModel):
    enabled: bool


@router.get("/zones", response_model=ZoneListResponse)
def list_zones(uid: str = Query(..., description="Requesting user id")) -> dict:
    """Return every zone to the requesting user."""
    rows = dal.list_zones()
    return {"data": rows, "count": len(rows)}


@router.get("/zones/{zone_id}", response_model=ZoneResponse)
def get_zone(
    zone_id: str,
    uid: str = Query(..., description="Requesting user id"),
) -> dict:
    """Return one zone with its catalog data items."""
    row = dal.get_zone_by_id(zone_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"Zone {zone_id!r} not found")
    return {"data": row}


@router.post("/zones", status_code=201, response_model=ZoneResponse)
def create_zone(body: ZoneCreate, request: Request) -> dict:
    """Create a zone and attach catalog items.  Requires admin role."""
    caller_id = require_admin(request)
    normalized_name = body.name.strip()
    if normalized_name == "":
        raise HTTPException(status_code=400, detail="Zone name is required")
    try:
        row = dal.create_zone(
            name=normalized_name,
            description=body.description,
            color=body.color,
            item_ids=body.items,
            # An explicit empty owner clears it, as PATCH does; leaving it out
            # defaults to whoever created the zone.
            owner_id=(
                (body.owner_id or None)
                if "owner_id" in body.model_fields_set
                else caller_id
            ),
            member_ids=body.members,
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"data": row}


@router.patch("/zones/{zone_id}", response_model=ZoneResponse)
def update_zone(zone_id: str, body: ZoneUpdate, request: Request) -> dict:
    """Update zone fields and optionally replace catalog data items.  Requires admin role."""
    require_admin(request)
    field_updates: dict[str, str | None] = {}
    provided_fields = body.model_fields_set

    if "name" in provided_fields:
        raw_name = body.name or ""
        normalized_name = raw_name.strip()
        if normalized_name == "":
            raise HTTPException(status_code=400, detail="Zone name is required")
        field_updates["name"] = normalized_name

    if "description" in provided_fields:
        normalized_description = (body.description or "").strip()
        field_updates["description"] = normalized_description or None

    if "color" in provided_fields:
        field_updates["color"] = body.color

    if "owner_id" in provided_fields:
        field_updates["owner_id"] = body.owner_id or None

    try:
        row = dal.update_zone(
            zone_id=zone_id,
            updates=field_updates,
            item_ids=body.items if "items" in provided_fields else None,
            member_ids=body.members if "members" in provided_fields else None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if row is None:
        raise HTTPException(status_code=404, detail=f"Zone {zone_id!r} not found")
    return {"data": row}


@router.delete("/zones/{zone_id}", response_model=IdResponse)
def delete_zone(zone_id: str, request: Request) -> dict:
    """Delete one zone by id.  Requires admin role."""
    require_admin(request)
    if not dal.delete_zone(zone_id):
        raise HTTPException(status_code=404, detail=f"Zone {zone_id!r} not found")
    return {"data": {"id": zone_id}}


@router.patch("/zones/{zone_id}/status", response_model=ZoneResponse)
def set_zone_status(
    zone_id: str,
    body: ZoneStatusUpdate,
    request: Request,
    admin_uid: str | None = Query(
        default=None,
        deprecated=True,
        description="Ignored; the caller is authenticated",
    ),
) -> dict:
    """Enable or disable a zone.  Requires admin role.

    Disabling clears the zone's ``enabled`` flag
    (re-enabling reverses it), which immediately revokes the catalog access
    the zone granted without deleting it.
    """
    require_admin(request)
    row = dal.set_zone_enabled(zone_id, body.enabled)
    if row is None:
        raise HTTPException(status_code=404, detail=f"Zone {zone_id!r} not found")
    return {"data": row}
