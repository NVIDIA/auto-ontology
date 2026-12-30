# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""API routes for UI-managed database connections."""

from __future__ import annotations

import logging
from typing import Any, TypedDict

from fastapi import APIRouter, HTTPException, Path, Request
from pydantic import BaseModel

from auto_ontology.connectors.mssql import resolve_schema_allowlist
from auto_ontology.connectors.registry import schema_filter
from auto_ontology.dal.connections import list_connections as _list_connections
from auto_ontology.dal.scope_lock import ScopeBusy
from auto_ontology.server.owners import require_admin
from auto_ontology.server.connections import service
from auto_ontology.server.responses import (
    ConnectionListResponse,
    ConnectionResponse,
    ConnectionTestResponse,
    DeletedConnectionResponse,
    EnvConnectionListResponse,
    SsoFederationResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter()


class ConnectionBody(BaseModel):
    connection: dict[str, Any]


class ConnectionTestBody(ConnectionBody):
    replacing: str | None = None


class PublicConnection(TypedDict):
    database_name: str
    connection: dict[str, Any]


def _serialize_connection(connection: dict[str, Any]) -> PublicConnection:
    """Shape a connection object into a credential-free public payload."""
    public_connection = {
        key: value
        for key, value in connection.items()
        if key not in service.SECRET_FIELDS
    }
    return {
        "database_name": str(connection.get("database") or ""),
        "connection": public_connection,
    }


@router.get("/connections/source", response_model=bool)
def is_env_source() -> bool:
    """Report whether connections are managed via the ``CONNECTION_STRINGS`` env."""
    return service.is_env_source()


@router.get("/connections/env", response_model=EnvConnectionListResponse)
def list_env_connections() -> dict:
    """List the ``CONNECTION_STRINGS`` entries, reduced to their scheme and user.

    These connections are fixed by deployment config, so the UI can show them
    but not edit or remove them. Each entry is returned as
    ``scheme://user:***``: the password, host, path and query string never
    leave the server. Empty when the env var is unset.
    """
    rows = service.list_env_connections()
    return {"data": rows, "count": len(rows)}


@router.get("/connections", response_model=ConnectionListResponse)
def list_connections() -> dict:
    """List every configured database connection, credential-free.

    Credentials — passwords, private keys, session tokens and the Kyuubi
    truststore password among them — are stripped from each connection object,
    so the payload is safe to render in the UI. ``database_name`` doubles as
    the connection's identity in the other routes here.
    """
    rows = [_serialize_connection(conn) for conn in _list_connections()]
    return {"data": rows, "count": len(rows)}


@router.post(
    "/connections/test",
    response_model=ConnectionTestResponse,
    response_model_exclude_none=True,
)
def test_connection(body: ConnectionTestBody, request: Request) -> dict:
    """Validate a connection and return its schemas (for the schema picker).

    Set ``replacing`` to the ``database_name`` of the connection an edit is
    about to overwrite. Blank credentials reuse stored values only while
    the server settings and user stay unchanged. Without ``replacing``, the
    test rejects an existing connection name.
    """
    require_admin(request)
    try:
        schemas = service.test_connection(body.connection, replacing=body.replacing)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Connection test failed: {exc}",
        ) from exc
    result: dict[str, Any] = {"success": True, "schemas": schemas}
    if body.connection.get("type") == "mssql":
        # Use the connector's exact-first Unicode matching for the picker too.
        result["schema_matches"] = {
            name: sorted(matches)
            for name in schema_filter(body.connection) or []
            if name not in schemas
            and (matches := resolve_schema_allowlist([name], schemas))
        }
    return result


@router.post("/connections", status_code=201, response_model=ConnectionResponse)
def create_connection(body: ConnectionBody, request: Request) -> dict:
    """Register a database connection and return it credential-free.

    The connection is validated on the way in; anything the driver rejects comes
    back as 422 with the failure message rather than a 500. Call
    ``POST /connections/test`` first to check credentials and list the schemas
    available for the picker.
    """
    require_admin(request)
    try:
        row = service.create_connection(connection=body.connection)
    except ScopeBusy as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Failed to create connection: {exc}",
        ) from exc

    return {"data": _serialize_connection(row)}


@router.put("/connections/{database_name}", response_model=ConnectionResponse)
def update_connection(
    body: ConnectionBody,
    request: Request,
    database_name: str = Path(
        description=(
            "Catalog database name, which doubles as the connection's identity."
        )
    ),
) -> dict:
    """Rewrite a connection's settings and return it credential-free.

    ``database`` and ``type`` are the connection's identity and cannot change —
    sending different ones is a 422. A credential left blank keeps its stored
    value, since the UI is never given it to send back, but only while the
    server settings and user are unchanged; otherwise it has to be entered
    again. A new Athena key pair drops the stored session token. For SQL Server,
    omitting ``schemas`` preserves the saved list and sending ``[]`` clears it.

    Re-ingest is triggered only when what is ingested changed: the ``schemas``
    allowlist, a table filter, the Athena region, the ODBC catalog, or the
    Oracle user when there is no allowlist.

    404 when no connection carries that ``database_name``.
    """
    require_admin(request)
    try:
        row = service.update_connection(
            database_name=database_name, connection=body.connection
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ScopeBusy as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Failed to update connection: {exc}",
        ) from exc

    return {"data": _serialize_connection(row)}


class SsoFederationBody(BaseModel):
    enabled: bool


@router.patch(
    "/connections/{database_name}/sso-federation",
    response_model=SsoFederationResponse,
)
def set_sso_federation(
    body: SsoFederationBody,
    request: Request,
    database_name: str = Path(
        description=(
            "Catalog database name, which doubles as the connection's identity."
        )
    ),
) -> dict:
    """Toggle whether chat runs this connection's SQL as the signed-in user."""
    require_admin(request)
    try:
        row = service.set_sso_federation(
            database_name=database_name, enabled=body.enabled
        )
    except ScopeBusy as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Failed to update connection: {exc}",
        ) from exc

    return {"data": row}


@router.delete("/connections/{database_name}", response_model=DeletedConnectionResponse)
def delete_connection(
    request: Request,
    database_name: str = Path(
        description=(
            "Catalog database name, which doubles as the connection's identity."
        )
    ),
) -> dict:
    """Remove a connection, echoing the database name it tore down.

    404 when no connection carries that ``database_name``. The connection
    record is removed synchronously, but deleting the data already ingested
    from it is handed to the ingestion service and is best-effort — a 200 means
    the connection is gone. A cleanup_warning indicates that the ingestion
    service did not confirm the cleanup request.
    """
    require_admin(request)
    try:
        row = service.delete_connection(database_name)
    except ScopeBusy as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Failed to delete connection: {exc}",
        ) from exc

    if row is None:
        raise HTTPException(status_code=404, detail="Connection not found")

    return {"data": row}
