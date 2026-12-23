# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HTTP routes for native Auto Ontology and Apache Ossie model YAML export/import."""

from __future__ import annotations

from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.responses import Response
from ossie_nvidia_auto_ontology import AutoOntologyConversionError
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from auto_ontology.dal.model_interchange import (
    ModelImportConflictError,
    ModelImportValidationError,
    UnknownDatabaseIdsError,
)
from auto_ontology.dal.owners import CATALOG_EDIT, EditSubject
from auto_ontology.server.model_interchange import service
from auto_ontology.server.model_interchange.schemas import (
    ExportRequest,
    ModelImportConflictResponse,
)
from auto_ontology.server.owners import enforce_edit
from auto_ontology.server.responses import ModelImportResponse

router = APIRouter()


class YamlResponse(Response):
    """Declares the export's media type so the spec doesn't also claim JSON."""

    media_type = "application/x-yaml"


@router.post(
    "/model/export",
    response_class=YamlResponse,
    responses={
        200: {
            "content": {
                "application/x-yaml": {"schema": {"type": "string"}},
                "application/zip": {"schema": {"type": "string", "format": "binary"}},
            },
            "description": (
                "Auto Ontology model YAML, or with include_ontology a zip of the "
                "Apache Ossie semantic model, ontology and mapping, sent as a file "
                "attachment"
            ),
        }
    },
)
def export_model(body: ExportRequest) -> Response:
    """Export the scoped catalog + semantic model as a YAML attachment.

    With ``include_ontology``, the Apache Ossie export is a zip that also holds
    the terms as an Ossie ontology and the mapping onto the semantic model.
    """
    try:
        if body.include_ontology:
            content: str | bytes = service.export_ossie_documents(body)
            media_type, filename = "application/zip", "ossie-model.zip"
        else:
            content = service.export_model(body)
            media_type = "application/x-yaml"
            filename = f"{body.format.value}-model.yaml"
    except UnknownDatabaseIdsError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except AutoOntologyConversionError as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Cannot express this model as Apache Ossie YAML: {exc}",
        ) from exc
    return Response(
        content=content,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.post(
    "/model/import",
    response_model=ModelImportResponse,
    responses={
        409: {
            "model": ModelImportConflictResponse,
            "description": "Model identity or database integrity conflict; import rolled back",
        },
        503: {"description": "Another model import is still in progress"},
    },
)
async def import_model(
    request: Request,
    file: UploadFile | None = File(default=None),
    replace: bool = Query(default=True),
    embed: bool = Query(default=True),
) -> dict:
    """Import a native Auto Ontology or Apache Ossie model YAML file or raw YAML body."""
    if replace:
        # Replacement can update or delete semantics across several owners, so
        # it requires the caller's own catalog-wide permission rather than an
        # owner group's permission for any one row.
        enforce_edit(
            request,
            EditSubject(permission=CATALOG_EDIT, owner_id=None),
        )

    if file is not None:
        raw = await file.read()
    else:
        raw = await request.body()

    if not raw:
        raise HTTPException(
            status_code=422,
            detail="Provide YAML as a multipart 'file' upload or raw request body",
        )

    try:
        yaml_text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=422, detail="YAML must be UTF-8") from exc

    try:
        summary = await run_in_threadpool(
            service.import_model, yaml_text, replace=replace, embed=embed
        )
    except ModelImportConflictError as exc:
        raise HTTPException(status_code=409, detail=exc.detail()) from exc
    except service.ModelImportBusyError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
            headers={"Retry-After": "5"},
        ) from exc
    except ValidationError as exc:
        # Encoded as FastAPI encodes its own validation errors: each error
        # echoes its input, and YAML reads an unquoted 2024-01-01 as a date,
        # which the JSON response cannot hold as it is.
        raise HTTPException(
            status_code=422, detail=jsonable_encoder(exc.errors())
        ) from exc
    except AutoOntologyConversionError as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Cannot read this file as Apache Ossie YAML: {exc}",
        ) from exc
    except ModelImportValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except UnknownDatabaseIdsError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return {"success": True, "summary": summary}
