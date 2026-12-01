# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local compatibility gateway from the relational SDK to API Catalog."""

from __future__ import annotations

import os
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response

_DEFAULT_UPSTREAM = (
    "https://ai.api.nvidia.com/v1/structured-data/nvidia/kumo-relational/predictions"
)


def catalog_payload(body: dict[str, Any]) -> dict[str, Any]:
    """Remove SDK options reserved by the current stateless Catalog endpoint."""

    inference = body.get("inference")
    if isinstance(inference, dict):
        inference.pop("inference_config", None)
    return body


def create_app() -> FastAPI:
    app = FastAPI(title="Kumo API Catalog compatibility gateway")

    @app.get("/v1/health/ready")
    def ready() -> dict[str, str]:
        return {"status": "ready"}

    @app.get("/v1/models")
    def models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [{"id": "kumo-relational", "object": "model"}],
        }

    @app.post("/v1/sessions")
    def sessions() -> Response:
        return Response(
            content=(
                '{"status":404,"title":'
                '"Sessions are not available through the Catalog gateway"}'
            ),
            status_code=404,
            media_type="application/problem+json",
        )

    @app.post("/v1/predictions")
    async def predictions(request: Request) -> Response:
        api_key = os.environ.get("NVIDIA_API_KEY", "").strip()
        if not api_key:
            raise HTTPException(status_code=503, detail="NVIDIA_API_KEY is not set")
        try:
            body = catalog_payload(await request.json())
        except ValueError as error:
            raise HTTPException(status_code=400, detail="Invalid JSON body") from error

        upstream = os.environ.get("KUMO_CATALOG_UPSTREAM_URL", _DEFAULT_UPSTREAM)
        timeout = httpx.Timeout(
            float(os.environ.get("KUMO_CATALOG_TIMEOUT_SECONDS", "300"))
        )
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(
                upstream,
                json=body,
                headers={"Authorization": f"Bearer {api_key}"},
            )
        return Response(
            content=response.content,
            status_code=response.status_code,
            media_type=response.headers.get("content-type"),
        )

    return app


if __name__ == "__main__":
    uvicorn.run(
        create_app(),
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "8080")),
    )
