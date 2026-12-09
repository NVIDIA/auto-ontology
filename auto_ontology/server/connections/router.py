# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""API routes for UI-managed database connections."""

from __future__ import annotations

import logging
from typing import Any, NotRequired, TypedDict

from fastapi import APIRouter, HTTPException, Path, Request
from pydantic import BaseModel

from auto_ontology.connectors.file_database import is_file_database
from auto_ontology.dal.connections import (
    ConnectionVersionChanged,
    connection_removal_state,
)
from auto_ontology.dal.connections import list_connections as _list_connections
from auto_ontology.infra.connection_work import ConnectionWorkBusy
from auto_ontology.server.connections import service
from auto_ontology.server.connections.uploads import router as uploads_router
from auto_ontology.server.identity import require_file_grant
from auto_ontology.server.responses import (
    ConnectionListResponse,
    ConnectionRemovalResponse,
    ConnectionResponse,
    ConnectionTestResponse,
    EnvConnectionListResponse,
    SsoFederationResponse,
)


logger = logging.getLogger(__name__)

_FILE_SAVE_CONFLICT = {
    409: {"description": "The file is being ingested or cleaned up. Retry the save."}
}

router = APIRouter()
router.include_router(uploads_router)


class ConnectionBody(BaseModel):
    connection: dict[str, Any]

    def authorize_file_access(self, request: Request) -> None:
        # An update may inherit its type from the stored connection. A file path
        # is always required to open a managed database in that case.
        if (
            is_file_database(self.connection.get("type"))
            or "file_path" in self.connection
        ):
            require_file_grant(request)


class ConnectionTestBody(ConnectionBody):
    replacing: str | None = None


class PublicConnection(TypedDict):
    removal_version: NotRequired[str]
    database_name: str
    connection: dict[str, Any]


def _serialize_connection(connection: dict[str, Any]) -> PublicConnection:
    """Shape a connection object into a credential-free public payload."""
    public_connection = {
        key: value
        for key, value in connection.items()
        if key not in service.SECRET_FIELDS
        and key not in ("_file_revision", "_removal_version")
    }
    row: PublicConnection = {
        "database_name": str(connection.get("database") or ""),
        "connection": public_connection,
    }
    if "_removal_version" in connection:
        row["removal_version"] = connection["_removal_version"]
    return row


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
def list_connections(request: Request) -> dict:
    """List every configured database connection, credential-free.

    The frontend includes its method-bound read grant to list managed files.
    Unsigned direct backend reads include network connections only.

    Credentials — passwords, private keys and the Kyuubi truststore password —
    are stripped from each connection object, so the payload is safe to render
    in the UI. ``database_name`` doubles as the connection's identity in the
    other routes here.
    """
    # The public frontend applies connection:read and signs this list request.
    # Direct legacy consumers keep their credential-free network connections.
    granted = bool(request.headers.get("x-auto-ontology-upload-grant"))
    if granted:
        require_file_grant(request)
    rows = [
        _serialize_connection(conn)
        for conn in _list_connections(include_removal_version=granted)
        if granted or not is_file_database(conn.get("type"))
    ]
    return {"data": rows, "count": len(rows)}


@router.post("/connections/test", response_model=ConnectionTestResponse)
def test_connection(body: ConnectionTestBody, request: Request) -> dict:
    """Validate a connection and return its schemas (for the schema picker).

    Set ``replacing`` to the ``database_name`` of the connection an edit is
    about to overwrite. Without it the test rejects the connection for already
    existing, and blank credentials stay blank instead of being taken from the
    stored connection the way ``PUT /connections/{database_name}`` would.
    """
    body.authorize_file_access(request)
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
    return {"success": True, "schemas": schemas}


@router.post(
    "/connections",
    status_code=201,
    response_model=ConnectionResponse,
    responses=_FILE_SAVE_CONFLICT,
)
def create_connection(body: ConnectionBody, request: Request) -> dict:
    """Register a database connection and return it credential-free.

    The connection is validated on the way in; anything the driver rejects comes
    back as 422 with the failure message rather than a 500. Call
    ``POST /connections/test`` first to check credentials and list the schemas
    available for the picker.
    """
    body.authorize_file_access(request)
    try:
        row = service.create_connection(connection=body.connection)
    except ConnectionWorkBusy as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Failed to create connection: {exc}",
        ) from exc

    return {"data": _serialize_connection(row)}


@router.put(
    "/connections/{database_name}",
    response_model=ConnectionResponse,
    responses=_FILE_SAVE_CONFLICT,
)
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
    sending different ones is a 422. Credentials left blank keep their stored
    value, since the UI is never given them to send back. Re-ingest is
    triggered only when the ``schemas`` allowlist changed.

    404 when no connection carries that ``database_name``.
    """
    body.authorize_file_access(request)
    try:
        row = service.update_connection(
            database_name=database_name, connection=body.connection
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ConnectionWorkBusy as exc:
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
    database_name: str = Path(
        description=(
            "Catalog database name, which doubles as the connection's identity."
        )
    ),
) -> dict:
    """Toggle whether chat runs this connection's SQL as the signed-in user."""
    try:
        row = service.set_sso_federation(
            database_name=database_name, enabled=body.enabled
        )
    except service.FileFederationUnsupported as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Failed to update connection: {exc}",
        ) from exc

    return {"data": row}


@router.get(
    "/connections/{database_name}/removal-status",
    response_model=ConnectionRemovalResponse,
    responses={409: {"description": "The catalog name is still in use."}},
)
def get_removal_status(request: Request, database_name: str) -> dict:
    """Check a removal after a lost response without touching a same-name replacement."""
    require_file_grant(request)
    state = connection_removal_state(database_name)
    if state == "present":
        raise HTTPException(
            status_code=409,
            detail=(
                "The database name is still in use. Close this dialog and review the "
                "current connection before starting another removal."
            ),
        )
    return {
        "data": {
            "database_name": database_name,
            "credential_cleanup_pending": state == "credential_cleanup_pending",
        }
    }


@router.delete(
    "/connections/{database_name}/versions/{version}",
    response_model=ConnectionRemovalResponse,
    responses={
        412: {"description": "The confirmed connection was replaced or removed."}
    },
)
def delete_connection_version(
    request: Request, database_name: str, version: str
) -> dict:
    """Remove only the connection version a manager confirmed in Settings."""
    require_file_grant(request)
    return _remove_connection(request, database_name, version)


@router.delete("/connections/{database_name}", response_model=ConnectionRemovalResponse)
def delete_connection(
    request: Request,
    database_name: str = Path(
        description=(
            "Catalog database name, which doubles as the connection's identity."
        )
    ),
    require_status_access: bool = False,
) -> dict:
    """Remove a connection, echoing the database name it tore down.

    A retry can read the outcome of a pending removal. A name with neither an
    active connection nor a pending removal returns 404. The connection
    record is removed synchronously, but deleting the data already ingested
    from it is handed to the ingestion service and is best-effort — a 200 means
    the connection is gone. A removal that schedules Vault erasure reports
    ``credential_cleanup_pending`` until final background cleanup releases the name.
    Direct callers can set ``require_status_access`` to verify the shared signing
    grant before detaching. Settings uses the version-specific deletion route.
    """
    if require_status_access:
        require_file_grant(request)
    return _remove_connection(request, database_name)


def _remove_connection(
    request: Request, database_name: str, version: str | None = None
) -> dict:
    try:
        row = service.delete_connection(
            database_name,
            authorize_file=lambda: require_file_grant(request),
            expected_version=version,
        )
    except ConnectionVersionChanged as exc:
        raise HTTPException(status_code=412, detail=str(exc)) from exc
    except HTTPException:
        raise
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
