# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A cap on an upload's body, applied as it arrives.

FastAPI stores the whole multipart body in a temporary file before it calls the
handler, so a check there comes after the disk is full.
"""

from __future__ import annotations

from collections.abc import Callable, Coroutine
from typing import Any

from fastapi import HTTPException, Request, Response
from fastapi.routing import APIRoute
from starlette.types import Message, Receive

from auto_ontology.documents import limits

__all__ = ["BoundedUploadRoute"]

#: For the multipart headers and the other form fields. The file itself is
#: checked to the byte by the handler.
_OVERHEAD_BYTES = 1024 * 1024


class BoundedUploadRoute(APIRoute):
    """Answers 413 to a body that no file within the upload limit can explain."""

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()

        async def bounded(request: Request) -> Response:
            limit = limits.MAX_UPLOAD_BYTES
            receive = _bounded(request.receive, limit)
            return await handler(Request(request.scope, receive))

        return bounded


def _bounded(receive: Receive, limit: int) -> Receive:
    received = 0

    async def bounded() -> Message:
        nonlocal received
        message = await receive()
        received += len(message.get("body", b""))
        if received <= limit + _OVERHEAD_BYTES:
            return message
        # Read to the end, keeping nothing. Answering while the client still
        # sends breaks the connection, and it never sees why.
        while message["type"] == "http.request" and message.get("more_body"):
            message = await receive()
        raise HTTPException(
            status_code=413,
            detail=f"The file is larger than {limits.megabytes(limit)}.",
        )

    return bounded
