# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The assembled server publishes the curated surface and nothing else."""

from __future__ import annotations

import asyncio
import base64
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError
from fastmcp.server.http import set_http_request
from starlette.requests import Request

from auto_ontology_mcp import server
from auto_ontology_mcp.config import DEFAULT_SPEC_PATH, ConfigError, Settings
from auto_ontology_mcp.server import (
    ICON_PATH,
    INSTRUCTIONS,
    CallerAuth,
    build_client,
    build_server,
    load_icons,
    load_spec,
)
from auto_ontology_mcp.tools import CURATED
from auto_ontology_mcp import get_version
from auto_ontology_mcp.auto_ontology_auth import build_auto_ontology_auth


def _settings(spec_path: Path = DEFAULT_SPEC_PATH) -> Settings:
    return Settings(
        api_url="http://auto_ontology.test",
        spec_path=spec_path,
        host="127.0.0.1",
        port=3003,
        timeout_s=30.0,
        chat_timeout_s=900.0,
        public_url="http://127.0.0.1:3003",
    )


def _tools() -> list[Any]:
    mcp, client = build_server(_settings())

    async def run() -> list[Any]:
        try:
            async with Client(mcp) as session:
                return await session.list_tools()
        finally:
            await client.aclose()

    return asyncio.run(run())


def test_publishes_exactly_the_curated_tools_plus_the_handwritten_ones() -> None:
    names = {tool.name for tool in _tools()}

    assert names == {spec.name for spec in CURATED} | {
        "ask_question",
        "check_readiness",
    }


def test_every_tool_carries_a_description() -> None:
    # An undescribed tool is close to unusable: selection is driven almost
    # entirely by this text.
    undescribed = [
        tool.name for tool in _tools() if not (tool.description or "").strip()
    ]

    assert undescribed == []


def test_generated_descriptions_are_replaced_end_to_end() -> None:
    # test_tools.py checks the override function in isolation; this checks it
    # was actually handed to FastMCP and ran over the real spec.
    leaked = [tool.name for tool in _tools() if "Api." in (tool.description or "")]

    assert leaked == []


def test_ask_question_reports_a_structured_answer() -> None:
    ask = next(tool for tool in _tools() if tool.name == "ask_question")

    assert ask.outputSchema is not None
    assert set(ask.outputSchema["properties"]) >= {"answer", "sql", "rows", "citations"}
    citations_schema = ask.outputSchema["properties"]["citations"]
    variants = citations_schema.get("anyOf") or [citations_schema]
    object_branch = next(
        (v for v in variants if v.get("type") == "object" or "$ref" in v), None
    )
    assert object_branch is not None
    if "$ref" in object_branch:
        ref_name = object_branch["$ref"].rsplit("/", 1)[-1]
        object_branch = ask.outputSchema["$defs"][ref_name]
    assert set(object_branch["properties"]) == {
        "cited",
        "read",
        "noted",
        "unread",
        "unseen",
    }


@pytest.mark.parametrize(
    ("compact", "status_code"), [(None, 200), (False, 200), (True, 200), (True, 404)]
)
def test_term_columns_compact_response(
    compact: bool | None, status_code: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    audit = {
        "created": "2026-01-01T00:00:00Z",
        "modified": "2026-01-02T00:00:00Z",
        "created_by": "alice",
        "modified_by": "bob",
    }
    bindings = {
        "id": "a1",
        "name": "Customer ID",
        "description": "The customer key",
        "certified": True,
        "primary_column": {"column_name": "customer_id", "table_name": "customer"},
        "referenced_columns": [{"column_name": "customer_id", "table_name": "orders"}],
    }
    full = {"data": [{**bindings, **audit}], "count": 1, "total": 3}
    captured = []

    def handle(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        if status_code == 404:
            return httpx.Response(404, json={"detail": "Term not found"})
        return httpx.Response(200, json=full)

    monkeypatch.setattr(server, "auto_ontology_access_token", lambda: "caller-token")
    monkeypatch.setattr(
        server,
        "build_client",
        lambda settings: httpx.AsyncClient(
            base_url=settings.api_url,
            auth=CallerAuth(),
            transport=httpx.MockTransport(handle),
        ),
    )
    mcp, http = build_server(_settings())

    async def run() -> Any:
        async with http, Client(mcp) as session:
            tool = next(
                t for t in await session.list_tools() if t.name == "get_term_columns"
            )
            properties = tool.inputSchema["properties"]
            assert set(properties) == {"term_id", "skip", "limit", "compact"}
            assert properties["compact"]["default"] is False
            args = {"term_id": "term-1", "skip": 1, "limit": 1}
            if compact is not None:
                args["compact"] = compact
            return await session.call_tool(
                "get_term_columns", args, raise_on_error=False
            )

    result = asyncio.run(run())
    if status_code == 404:
        assert result.is_error
        assert "404" in result.content[0].text
        assert "Term not found" in result.content[0].text
    else:
        assert not result.is_error
        expected = {**full, "data": [bindings]} if compact else full
        assert result.structured_content == expected
        assert json.loads(result.content[0].text) == expected
    [request] = captured
    assert request.method == "GET"
    assert request.url.path == "/api/terms/term-1/column-attributes"
    assert dict(request.url.params) == {"skip": "1", "limit": "1"}
    assert request.headers["authorization"] == "Bearer caller-token"


def test_handshake_advertises_the_auto_ontology_version() -> None:
    # Not FastMCP's, which is what gets reported if the version is left unset
    # and reads as a Auto Ontology version in a client's server list.
    mcp, client = build_server(_settings())

    async def run() -> Any:
        try:
            async with Client(mcp) as session:
                return session.initialize_result.serverInfo
        finally:
            await client.aclose()

    info = asyncio.run(run())

    assert info.name == "auto-ontology"
    assert info.version == get_version()


def test_handshake_advertises_the_icon() -> None:
    mcp, client = build_server(_settings())

    async def run() -> Any:
        try:
            async with Client(mcp) as session:
                return session.initialize_result.serverInfo
        finally:
            await client.aclose()

    icons = asyncio.run(run()).icons or []

    assert len(icons) == 1
    assert icons[0].mimeType == "image/svg+xml"
    # Inline, so a client can draw it without reaching the network or Auto Ontology.
    assert icons[0].src.startswith("data:image/svg+xml;base64,")


def test_the_icon_decodes_back_to_the_svg() -> None:
    src = load_icons()[0].src
    payload = base64.b64decode(src.removeprefix("data:image/svg+xml;base64,"))

    assert payload == ICON_PATH.read_bytes()
    assert payload.startswith(b"<svg")


def test_a_missing_icon_does_not_stop_the_server(monkeypatch: Any) -> None:
    # Cosmetic, so it must never be the reason a working server fails to start.
    monkeypatch.setattr(server, "ICON_PATH", Path("/nonexistent/nvidia-mark.svg"))

    assert load_icons() == []


def test_instructions_point_at_the_primary_tool() -> None:
    # Sequencing guidance lives here rather than in any one tool description,
    # so a host that shows only this still knows where to start.
    assert "ask_question" in INSTRUCTIONS
    assert "check_readiness" in INSTRUCTIONS


def _sent_headers(
    auth: CallerAuth, incoming: dict[str, str] | None = None
) -> httpx.Headers:
    """Run one request through *auth* and return the headers it went out with.

    The incoming request is faked with FastMCP's own HTTP request context, so
    this exercises the same lookup a live HTTP transport would.
    """
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json={})

    async def run() -> None:
        client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            auth=auth,
            base_url="http://auto_ontology.test",
        )
        try:
            await client.get("/api/terms")
        finally:
            await client.aclose()

    if incoming is None:
        asyncio.run(run())
    else:
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp",
            "headers": [(k.lower().encode(), v.encode()) for k, v in incoming.items()],
        }
        with set_http_request(Request(scope)):
            asyncio.run(run())

    return captured[0].headers


def test_no_credential_is_attached_to_the_client_itself() -> None:
    """A shared client must not carry one caller's identity for all callers."""
    client = build_client(_settings())
    try:
        assert "x-api-key" not in client.headers
    finally:
        asyncio.run(client.aclose())


def test_the_signed_in_callers_token_is_forwarded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Auto Ontology issued it, so it goes upstream untouched — no exchange, no unwrapping."""
    monkeypatch.setattr(
        server, "auto_ontology_access_token", lambda: "auto-ontology-issued"
    )

    headers = _sent_headers(CallerAuth())

    assert headers["authorization"] == "Bearer auto-ontology-issued"


def test_a_smuggled_api_key_cannot_override_the_signed_in_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FastMCP copies the caller's headers onto the outbound request, and Auto Ontology
    resolves x-api-key ahead of a bearer token. Left in place, a caller could
    sign in as one user and then call Auto Ontology as the owner of some other token.
    """
    monkeypatch.setattr(
        server, "auto_ontology_access_token", lambda: "auto-ontology-issued"
    )

    headers = _sent_headers(CallerAuth(), {"x-api-key": "auto_ontology_someone_else"})

    assert headers["authorization"] == "Bearer auto-ontology-issued"
    assert "x-api-key" not in headers


def test_a_smuggled_bearer_token_cannot_override_it_either(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        server, "auto_ontology_access_token", lambda: "auto-ontology-issued"
    )

    headers = _sent_headers(CallerAuth(), {"authorization": "Bearer someone-else"})

    assert headers["authorization"] == "Bearer auto-ontology-issued"


def test_a_request_with_no_signed_in_session_is_an_actionable_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(server, "auto_ontology_access_token", lambda: None)

    with pytest.raises(ToolError, match="Sign in again"):
        _sent_headers(CallerAuth())


def test_rejects_a_spec_that_is_not_json(tmp_path: Path) -> None:
    bad = tmp_path / "spec.json"
    bad.write_text("{ not json", encoding="utf-8")

    with pytest.raises(ConfigError, match="not valid JSON"):
        load_spec(_settings(bad))


def test_rejects_a_spec_with_no_paths(tmp_path: Path) -> None:
    empty = tmp_path / "spec.json"
    empty.write_text(json.dumps({"openapi": "3.1.0"}), encoding="utf-8")

    with pytest.raises(ConfigError, match="no paths"):
        load_spec(_settings(empty))


def test_refuses_to_start_when_a_curated_endpoint_disappeared(tmp_path: Path) -> None:
    # Starting anyway would produce a healthy-looking server missing a tool.
    spec = json.loads(DEFAULT_SPEC_PATH.read_text(encoding="utf-8"))
    del spec["paths"]["/api/terms"]
    trimmed = tmp_path / "spec.json"
    trimmed.write_text(json.dumps(spec), encoding="utf-8")

    with pytest.raises(ConfigError, match="GET /api/terms"):
        load_spec(_settings(trimmed))


def test_tool_calls_go_to_the_internal_url_when_one_is_set() -> None:
    settings = replace(_settings(), internal_api_url="http://frontend:3000")

    client = build_client(settings)

    assert str(client.base_url) == "http://frontend:3000"
    asyncio.run(client.aclose())


def test_sign_in_still_points_at_the_public_url() -> None:
    settings = replace(_settings(), internal_api_url="http://frontend:3000")

    auth = build_auto_ontology_auth(settings)

    assert [str(u).rstrip("/") for u in auth.authorization_servers] == [
        "http://auto_ontology.test"
    ]
    assert auth.token_verifier.api_url == "http://frontend:3000"
