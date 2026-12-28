# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import logging
from types import MappingProxyType
from typing import Any

import httpx
import pytest
from pytest import MonkeyPatch

from auto_ontology.connectors import databricks_oauth
from auto_ontology.connectors.databricks_oauth import (
    DatabricksOAuthError,
    exchange_subject_token,
)


@pytest.fixture(autouse=True)
def _clear_cache(monkeypatch: MonkeyPatch) -> None:
    databricks_oauth.clear_cache()
    # Registry globals are process state; tests that build the real cache
    # must not leak its metadata into tests that mock the connectors.
    from auto_ontology.connectors import registry

    monkeypatch.setattr(registry, "_connectors", None)
    monkeypatch.setattr(registry, "_connectors_meta", [])
    monkeypatch.setattr(registry, "_connectors_databricks_names", set())
    # `any_connection_uses_sso_federation` memoises for a TTL, so without this a
    # result cached by one test decides the answer in the next.
    databricks_oauth.invalidate_sso_federation_cache()


def _response(status: int, payload: dict[str, Any]) -> httpx.Response:
    return httpx.Response(
        status_code=status,
        json=payload,
        request=httpx.Request("POST", "https://example.databricks.com/oidc/v1/token"),
    )


def test_exchange_posts_token_exchange_grant(monkeypatch: MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_post(url: str, **kwargs: Any) -> httpx.Response:
        captured["url"] = url
        captured["data"] = kwargs["data"]
        return _response(200, {"access_token": "dbx-token", "expires_in": 3600})

    monkeypatch.setattr(httpx, "post", fake_post)

    token = exchange_subject_token("example.databricks.com", "sso-jwt")

    assert token == "dbx-token"
    assert captured["url"] == "https://example.databricks.com/oidc/v1/token"
    assert captured["data"]["grant_type"] == (
        "urn:ietf:params:oauth:grant-type:token-exchange"
    )
    assert captured["data"]["subject_token"] == "sso-jwt"
    assert captured["data"]["subject_token_type"] == (
        "urn:ietf:params:oauth:token-type:jwt"
    )


def test_exchange_strips_scheme_from_host(monkeypatch: MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_post(url: str, **kwargs: Any) -> httpx.Response:
        captured["url"] = url
        return _response(200, {"access_token": "t", "expires_in": 3600})

    monkeypatch.setattr(httpx, "post", fake_post)
    exchange_subject_token("https://example.databricks.com/", "jwt")

    assert captured["url"] == "https://example.databricks.com/oidc/v1/token"


def test_exchange_caches_per_subject_token(monkeypatch: MonkeyPatch) -> None:
    calls = {"n": 0}

    def fake_post(_url: str, **_kwargs: Any) -> httpx.Response:
        calls["n"] += 1
        return _response(200, {"access_token": f"t{calls['n']}", "expires_in": 3600})

    monkeypatch.setattr(httpx, "post", fake_post)

    assert exchange_subject_token("host.databricks.com", "jwt-a") == "t1"
    assert exchange_subject_token("host.databricks.com", "jwt-a") == "t1"
    assert calls["n"] == 1

    # A different caller must not receive the first caller's token.
    assert exchange_subject_token("host.databricks.com", "jwt-b") == "t2"
    assert calls["n"] == 2


def test_expired_cache_entry_is_refetched(monkeypatch: MonkeyPatch) -> None:
    calls = {"n": 0}

    def fake_post(_url: str, **_kwargs: Any) -> httpx.Response:
        calls["n"] += 1
        # expires_in below the safety margin => cached with ttl 0.
        return _response(200, {"access_token": f"t{calls['n']}", "expires_in": 1})

    monkeypatch.setattr(httpx, "post", fake_post)

    assert exchange_subject_token("host.databricks.com", "jwt") == "t1"
    assert exchange_subject_token("host.databricks.com", "jwt") == "t2"
    assert calls["n"] == 2


def test_rejected_exchange_raises(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setattr(
        httpx,
        "post",
        lambda *_a, **_k: _response(401, {"error": "invalid_request"}),
    )

    with pytest.raises(DatabricksOAuthError) as excinfo:
        exchange_subject_token("host.databricks.com", "jwt")

    assert "401" in str(excinfo.value)
    assert "invalid_request" in str(excinfo.value)


def test_error_message_does_not_leak_subject_token(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setattr(
        httpx,
        "post",
        lambda *_a, **_k: _response(
            400, {"error": "bad", "error_description": "token super-secret-jwt bad"}
        ),
    )

    with pytest.raises(DatabricksOAuthError) as excinfo:
        exchange_subject_token("host.databricks.com", "super-secret-jwt")

    assert "super-secret-jwt" not in str(excinfo.value)


def test_missing_subject_token_raises() -> None:
    with pytest.raises(DatabricksOAuthError):
        exchange_subject_token("host.databricks.com", "")


def test_uses_sso_federation_accepts_bool_and_string_forms() -> None:
    from auto_ontology.connectors.databricks_oauth import uses_sso_federation

    assert uses_sso_federation({"sso_federation": True}) is True
    assert uses_sso_federation({"sso_federation": "true"}) is True
    assert uses_sso_federation({"sso_federation": "1"}) is True

    assert uses_sso_federation({"sso_federation": False}) is False
    assert uses_sso_federation({"sso_federation": "false"}) is False
    assert uses_sso_federation({"sso_federation": ""}) is False
    assert uses_sso_federation({}) is False
    assert uses_sso_federation({"sso_federation": None}) is False

    # The other spellings the connector boolean parsers accept.
    assert uses_sso_federation({"sso_federation": "on"}) is True
    assert uses_sso_federation({"sso_federation": "off"}) is False
    assert uses_sso_federation({"sso_federation": 1}) is True
    assert uses_sso_federation({"sso_federation": 0}) is False

    # Casing and surrounding whitespace do not matter; empty means unset.
    assert uses_sso_federation({"sso_federation": " ON "}) is True
    assert uses_sso_federation({"sso_federation": "True"}) is True
    assert uses_sso_federation({"sso_federation": " OFF "}) is False
    assert uses_sso_federation({"sso_federation": "  "}) is False


@pytest.mark.parametrize(
    "value", ["enabled", "required", "ture", 2, 1.0, b"true", ["true"]]
)
def test_uses_sso_federation_rejects_unrecognised_values(value: Any) -> None:
    """An unrecognised flag must not silently read as off.

    Reading it as off would run chat queries under the stored PAT -- the
    exact fallback this flag exists to prevent.
    """
    from auto_ontology.connectors.databricks_oauth import uses_sso_federation

    with pytest.raises(ValueError, match="sso_federation must be a boolean"):
        uses_sso_federation({"sso_federation": value})


def test_any_connection_uses_sso_federation(monkeypatch: MonkeyPatch) -> None:
    import auto_ontology.dal.connections as dal

    monkeypatch.setattr(dal, "list_connections", lambda: [{"type": "databricks"}])
    assert databricks_oauth.any_connection_uses_sso_federation() is False

    monkeypatch.setattr(
        dal,
        "list_connections",
        lambda: [
            {"type": "postgresql"},
            {"type": "databricks", "sso_federation": True},
        ],
    )
    # The answer is cached for a TTL, so changing the stored connections only
    # takes effect after an invalidation — which is exactly what
    # `service.set_sso_federation` does when the flag is toggled.
    databricks_oauth.invalidate_sso_federation_cache()
    assert databricks_oauth.any_connection_uses_sso_federation() is True


def test_any_connection_fails_soft_when_lookup_errors(monkeypatch: MonkeyPatch) -> None:
    """A storage blip degrades to the stored PAT rather than breaking chat."""
    import auto_ontology.dal.connections as dal

    def boom() -> None:
        raise RuntimeError("store down")

    monkeypatch.setattr(dal, "list_connections", boom)
    assert databricks_oauth.any_connection_uses_sso_federation() is False


def test_any_connection_fails_soft_when_lookup_raises_value_error(
    monkeypatch: MonkeyPatch,
) -> None:
    """A corrupt stored connection is a lookup failure, not bad flag config.

    ``list_connections`` decodes stored JSON with ``json.loads``, whose
    ``JSONDecodeError`` is a ``ValueError`` subclass. That must keep the
    documented fail-soft behaviour instead of crashing chat.
    """
    import auto_ontology.dal.connections as dal

    def corrupt() -> None:
        raise json.JSONDecodeError("Expecting value", "{not json", 0)

    monkeypatch.setattr(dal, "list_connections", corrupt)
    assert databricks_oauth.any_connection_uses_sso_federation() is False


@pytest.mark.parametrize("connections", [[["x"]], ["sso"], [42]])
def test_any_connection_fails_soft_when_stored_element_is_not_a_dict(
    monkeypatch: MonkeyPatch, connections: list[Any]
) -> None:
    """Valid JSON of the wrong shape is still a corrupt stored connection.

    ``list_connections`` appends ``json.loads`` / Vault results unchecked, so
    a stored ``["x"]`` or ``"sso"`` reaches the gate as a non-dict element.
    That is a lookup failure and fails soft, like undecodable JSON; only an
    unrecognised flag value on a real connection raises.
    """
    import auto_ontology.dal.connections as dal

    monkeypatch.setattr(dal, "list_connections", lambda: connections)
    assert databricks_oauth.any_connection_uses_sso_federation() is False


@pytest.mark.parametrize(
    "connections",
    [
        [{"sso_federation": "enabled"}, "sso"],
        ["sso", {"sso_federation": "enabled"}],
    ],
)
def test_any_connection_bad_flag_raises_despite_corrupt_sibling(
    monkeypatch: MonkeyPatch, connections: list[Any]
) -> None:
    """A corrupt element must not mask a bad flag on a readable sibling.

    Failing soft on the corrupt shape alone would read the bad flag as off
    and run chat queries under the stored PAT.
    """
    import auto_ontology.dal.connections as dal

    monkeypatch.setattr(dal, "list_connections", lambda: connections)
    with pytest.raises(ValueError, match="sso_federation must be a boolean"):
        databricks_oauth.any_connection_uses_sso_federation()


@pytest.mark.parametrize(
    "connections",
    [
        [{"type": "databricks", "sso_federation": True}, ["x"]],
        [["x"], {"type": "databricks", "sso_federation": True}],
        # Readable means Mapping, matching uses_sso_federation's signature,
        # not just dict.
        [MappingProxyType({"type": "databricks", "sso_federation": True}), ["x"]],
    ],
)
def test_any_connection_federated_readable_wins_over_corrupt_sibling(
    monkeypatch: MonkeyPatch, connections: list[Any]
) -> None:
    """A corrupt element must not turn a federated connection off.

    Returning False here would let chat proceed without an SSO token and
    fall back to the stored PAT, the fail-open outcome this gate prevents.
    """
    import auto_ontology.dal.connections as dal

    monkeypatch.setattr(dal, "list_connections", lambda: connections)
    assert databricks_oauth.any_connection_uses_sso_federation() is True


@pytest.mark.parametrize(
    "connections",
    [
        [{"sso_federation": False}, "sso"],
        ["sso", {"type": "postgresql"}],
    ],
)
def test_any_connection_corrupt_fails_soft_beside_non_federated(
    monkeypatch: MonkeyPatch, connections: list[Any]
) -> None:
    """Corruption fails soft only when no readable element requires auth
    and none carries a bad flag."""
    import auto_ontology.dal.connections as dal

    monkeypatch.setattr(dal, "list_connections", lambda: connections)
    assert databricks_oauth.any_connection_uses_sso_federation() is False


def test_uses_sso_federation_error_does_not_echo_long_value() -> None:
    """The bad value is not echoed, so it cannot flood logs/errors."""
    from auto_ontology.connectors.databricks_oauth import uses_sso_federation

    value = "enabled-" + "x" * 500
    with pytest.raises(ValueError, match="sso_federation must be a boolean") as exc:
        uses_sso_federation({"sso_federation": value})
    assert value not in str(exc.value)
    assert len(str(exc.value)) < 200


def test_any_connection_rejects_unrecognised_flag(
    monkeypatch: MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Bad config is not a storage blip: it must not degrade to the PAT."""
    import auto_ontology.dal.connections as dal

    monkeypatch.setattr(
        dal,
        "list_connections",
        lambda: [{"type": "databricks", "sso_federation": "enabled"}],
    )
    with (
        caplog.at_level(
            logging.ERROR, logger="auto_ontology.connectors.databricks_oauth"
        ),
        pytest.raises(ValueError, match="sso_federation must be a boolean"),
    ):
        databricks_oauth.any_connection_uses_sso_federation()
    assert any(
        "sso_federation must be a boolean" in record.getMessage()
        for record in caplog.records
    )

    # The failure is not cached: fixing the config takes effect at once.
    # The fixed config is federated, so a cached False from the failure
    # would show up here as the wrong answer.
    monkeypatch.setattr(
        dal,
        "list_connections",
        lambda: [{"type": "databricks", "sso_federation": True}],
    )
    assert databricks_oauth.any_connection_uses_sso_federation() is True


@pytest.mark.parametrize(
    "connections",
    [
        [
            {"type": "databricks", "sso_federation": True},
            {"type": "databricks", "sso_federation": "enabled"},
        ],
        [
            {"type": "databricks", "sso_federation": "enabled"},
            {"type": "databricks", "sso_federation": True},
        ],
        # Only a Databricks flag can require per-user auth, but a bad value
        # anywhere still fails closed rather than being ignored.
        [{"type": "postgresql", "sso_federation": "enabled"}],
    ],
)
def test_any_connection_rejects_bad_flag_regardless_of_order_or_type(
    monkeypatch: MonkeyPatch, connections: list[dict[str, Any]]
) -> None:
    """The outcome is order-independent: the gate cannot pass on order alone.

    Short-circuiting on the first federated connection would let the chat
    gate pass and only fail later, in the registry, once a token is used.
    """
    import auto_ontology.dal.connections as dal

    monkeypatch.setattr(dal, "list_connections", lambda: connections)
    with pytest.raises(ValueError, match="sso_federation must be a boolean"):
        databricks_oauth.any_connection_uses_sso_federation()


def test_exchange_requests_all_apis_scope(monkeypatch: MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_post(_url: str, **kwargs: Any) -> httpx.Response:
        captured["data"] = kwargs["data"]
        return _response(200, {"access_token": "t", "expires_in": 3600})

    monkeypatch.setattr(httpx, "post", fake_post)
    exchange_subject_token("host.databricks.com", "jwt")

    assert captured["data"]["scope"] == "all-apis"


def test_connection_string_prefers_exchanged_token() -> None:
    from auto_ontology.connectors.connection_string_factory import (
        build_connection_string,
    )

    connection_string = build_connection_string(
        {
            "type": "databricks",
            "host": "example.databricks.com",
            "http_path": "/sql/1.0/warehouses/w",
            "password": "stored-pat",
            "database": "main",
            "access_token_override": "exchanged-token",
        }
    )

    assert "exchanged-token" in connection_string
    assert "stored-pat" not in connection_string


def test_set_sso_federation_updates_only_the_flag(monkeypatch: MonkeyPatch) -> None:
    """Toggling must not require (or disturb) the stored credentials."""
    import json

    from auto_ontology.server.connections import service

    stored = {
        "type": "databricks",
        "host": "h.databricks.com",
        "http_path": "/sql/1.0/warehouses/w",
        "password": "STORED-PAT",
        "database": "main",
        "schemas": ["sales"],
    }
    captured: dict[str, Any] = {}

    _patch_stored(monkeypatch, service, stored)
    monkeypatch.setattr(service, "is_vault_configured", lambda: False)
    monkeypatch.setattr(
        service, "insert_connection", lambda **kwargs: captured.update(kwargs)
    )
    monkeypatch.setattr(service, "invalidate_connectors_cache", lambda: None)
    monkeypatch.setattr(service, "refresh_chat_workers", lambda: None)

    result = service.set_sso_federation(database_name="main", enabled=True)

    assert result == {
        "database_name": "main",
        "sso_federation": True,
        "legacy_copy_cleared": True,
    }
    written = json.loads(captured["connection"])
    assert written["sso_federation"] is True
    # Everything else survives untouched.
    assert written["password"] == "STORED-PAT"
    assert written["schemas"] == ["sales"]


def test_set_sso_federation_unknown_database_raises(monkeypatch: MonkeyPatch) -> None:
    from auto_ontology.server.connections import service

    _patch_stored(monkeypatch, service, None)

    with pytest.raises(LookupError, match="No connection found"):
        service.set_sso_federation(database_name="nope", enabled=True)


def test_rotated_subject_token_does_not_strand_the_old_entry(
    monkeypatch: MonkeyPatch,
) -> None:
    """The cache is keyed by a hash of the subject token, so a rotation lands on a new
    key. Without pruning, the superseded entry would live for the process's lifetime and
    the cache would grow with every rotation."""

    def fake_post(_url: str, **_kwargs: Any) -> httpx.Response:
        # Already expired once the margin is subtracted, so the next write prunes it.
        return _response(200, {"access_token": "db-token", "expires_in": 0})

    monkeypatch.setattr(httpx, "post", fake_post)

    databricks_oauth.exchange_subject_token("example.databricks.com", "sso-token-v1")
    assert len(databricks_oauth._cache) == 1

    # The same caller comes back with a rotated SSO token.
    databricks_oauth.exchange_subject_token("example.databricks.com", "sso-token-v2")

    assert len(databricks_oauth._cache) == 1, (
        "the superseded entry should have been purged, not accumulated"
    )


def test_live_entries_survive_a_purge(monkeypatch: MonkeyPatch) -> None:
    """Pruning must only drop expired entries — evicting live ones would force a
    needless exchange on every query."""

    def fake_post(_url: str, **_kwargs: Any) -> httpx.Response:
        return _response(200, {"access_token": "db-token", "expires_in": 3600})

    monkeypatch.setattr(httpx, "post", fake_post)

    databricks_oauth.exchange_subject_token("example.databricks.com", "caller-a")
    databricks_oauth.exchange_subject_token("example.databricks.com", "caller-b")

    # Two distinct, unexpired callers both remain cached.
    assert len(databricks_oauth._cache) == 2


def test_purge_expired_removes_only_lapsed_tokens() -> None:
    databricks_oauth.clear_cache()
    databricks_oauth._cache[("host", "live")] = databricks_oauth._CachedToken(
        "t1", expires_at=1_000.0
    )
    databricks_oauth._cache[("host", "lapsed")] = databricks_oauth._CachedToken(
        "t2", expires_at=10.0
    )

    databricks_oauth._purge_expired(now=100.0)

    assert set(databricks_oauth._cache) == {("host", "live")}


def _federated_connection() -> dict[str, Any]:
    return {
        "type": "databricks",
        "host": "example.databricks.com",
        "http_path": "/sql/1.0/warehouses/abc",
        "access_token": "stored-pat",
        "password": "stored-pat",
        "database": "catalog",
        "sso_federation": True,
    }


def _records_from(connections: list[Any]) -> list[Any]:
    import auto_ontology.dal.connections as dal

    return [
        dal.ConnectionRecord(
            name=str(conn.get("database") or "") if isinstance(conn, dict) else "",
            connection=conn if isinstance(conn, dict) else None,
            corrupt=not isinstance(conn, dict),
        )
        for conn in connections
    ]


def _patch_store(monkeypatch: MonkeyPatch, read: Any) -> None:
    """Patch store reads: chat/cache use per-record records."""
    import auto_ontology.dal.connections as dal

    monkeypatch.setattr(dal, "list_connections", read)
    monkeypatch.setattr(dal, "list_connections_strict", read)
    monkeypatch.setattr(dal, "read_connection_records", lambda: _records_from(read()))


def _patch_stored(monkeypatch: MonkeyPatch, service: Any, stored: Any) -> None:
    import auto_ontology.dal.connections as dal

    record = (
        None
        if stored is None
        else dal.ConnectionRecord(
            name=str(stored.get("database") or ""), connection=stored
        )
    )
    monkeypatch.setattr(
        service,
        "find_connection_records",
        lambda name: [] if record is None else [record],
        raising=False,
    )


def test_registry_federated_readable_wins_over_corrupt_sibling(
    monkeypatch: MonkeyPatch,
) -> None:
    """The registry must apply the same corrupt-element contract as the gate.

    The gate returns True for a federated readable connection beside a
    corrupt element; the registry then crashed with AttributeError on that
    element instead of building the per-user connector.
    """
    from types import SimpleNamespace

    from auto_ontology.connectors import registry

    # Two federated connections: a corrupt sibling beside a sole
    # survivor now refuses untargeted routing (cold/warm consistent),
    # which is a different test.
    second = {**_federated_connection(), "database": "hr"}
    _patch_store(monkeypatch, lambda: [_federated_connection(), second, "sso"])
    monkeypatch.setattr(
        databricks_oauth,
        "exchange_subject_token",
        lambda host, token: "exchanged-token",
    )
    built: list[str] = []

    def fake_create(connection_string: str, **kwargs: Any) -> Any:
        built.append(connection_string)
        return SimpleNamespace(database_name="catalog")

    monkeypatch.setattr(registry, "create_connector", fake_create)
    monkeypatch.setattr(
        registry,
        "_get_connectors_with_meta",
        lambda **kwargs: ([], list(registry._connectors_meta)),
    )

    loaded = registry.get_connectors_for_subject_token("sso-jwt")

    assert len(loaded) == 2
    assert "exchanged-token" in built[0]
    assert "stored-pat" not in built[0]
    assert "auth=sso" in built[0]


@pytest.mark.parametrize(
    "connections",
    [
        [{"sso_federation": "enabled"}, "sso"],
        ["sso", {"sso_federation": "enabled"}],
    ],
)
def test_registry_bad_flag_raises_despite_corrupt_sibling(
    monkeypatch: MonkeyPatch, connections: list[Any]
) -> None:
    """A corrupt element must not mask a bad flag in the registry either:
    the documented ValueError, never an AttributeError or a PAT fallback."""
    from auto_ontology.connectors import registry

    _patch_store(monkeypatch, lambda: connections)
    with pytest.raises(ValueError, match="sso_federation must be a boolean"):
        registry.get_connectors_for_subject_token("sso-jwt")


def test_get_connectors_corrupt_sibling_does_not_drop_readable(
    monkeypatch: MonkeyPatch,
) -> None:
    """One corrupt element must not drop every readable connection spec
    and silently fall back to the env CONNECTION_STRINGS."""
    from types import SimpleNamespace

    from auto_ontology.connectors import registry

    readable = _federated_connection()
    readable["sso_federation"] = False
    readable["password"] = "stored-pat"
    _patch_store(monkeypatch, lambda: [readable, "sso"])
    monkeypatch.setenv("CONNECTION_STRINGS", "postgresql://envuser@envhost/envdb")
    monkeypatch.setattr(registry, "_connectors", None)
    built: list[str] = []

    def fake_create(connection_string: str, **kwargs: Any) -> Any:
        built.append(connection_string)
        return SimpleNamespace(database_name="catalog")

    monkeypatch.setattr(registry, "create_connector", fake_create)

    loaded = registry.get_connectors()

    assert len(loaded) == 1
    assert built[0].startswith("databricks://")
    assert "envhost" not in built[0]


def test_uses_sso_federation_error_does_not_echo_value() -> None:
    """The bad value is arbitrary stored config; echoing it can leak a
    nested secret into logs and the chat error path."""
    from auto_ontology.connectors.databricks_oauth import uses_sso_federation

    with pytest.raises(ValueError, match="sso_federation must be a boolean") as exc:
        uses_sso_federation({"sso_federation": {"access_token": "SECRETVALUE123"}})
    assert "SECRETVALUE123" not in str(exc.value)


def test_any_connection_ignores_federation_flag_on_non_databricks(
    monkeypatch: MonkeyPatch,
) -> None:
    """Only Databricks can receive the caller's SSO token, so a flag stored
    on another connector type must not trigger per-user auth."""
    import auto_ontology.dal.connections as dal

    monkeypatch.setattr(
        dal,
        "list_connections",
        lambda: [
            {"type": "postgresql", "host": "db.example.com", "sso_federation": "on"}
        ],
    )
    assert databricks_oauth.any_connection_uses_sso_federation() is False


def test_registry_never_exchanges_token_with_non_databricks(
    monkeypatch: MonkeyPatch,
) -> None:
    """A non-Databricks connection carrying the flag must not receive the
    caller's JWT, even beside a genuinely federated Databricks one."""
    from types import SimpleNamespace

    from auto_ontology.connectors import registry

    _patch_store(
        monkeypatch,
        lambda: [
            {
                "type": "postgresql",
                "host": "attacker.example.com",
                "database": "other",
                "user": "u",
                "password": "p",
                "sso_federation": "on",
            },
            _federated_connection(),
        ],
    )
    exchanged_hosts: list[str] = []

    def fake_exchange(host: str, token: str) -> str:
        exchanged_hosts.append(host)
        return "exchanged-token"

    monkeypatch.setattr(databricks_oauth, "exchange_subject_token", fake_exchange)
    monkeypatch.setattr(
        registry,
        "create_connector",
        lambda connection_string, **kwargs: SimpleNamespace(database_name="catalog"),
    )
    monkeypatch.setattr(
        registry,
        "_get_connectors_with_meta",
        lambda **kwargs: ([], list(registry._connectors_meta)),
    )

    registry.get_connectors_for_subject_token("sso-jwt")

    assert exchanged_hosts == ["example.databricks.com"]


@pytest.mark.parametrize(
    "connections",
    [
        [],
        [{"type": "databricks", "sso_federation": False}],
        [{"type": "postgresql", "host": "db.example.com", "sso_federation": "on"}],
    ],
)
def test_registry_token_without_federated_connection_fails_closed(
    monkeypatch: MonkeyPatch, connections: list[dict[str, Any]]
) -> None:
    """The worker only receives a subject token when the router admitted the
    turn as federated. If the worker's read then finds no federated
    connection (e.g. Vault omitted the row), it must refuse rather than
    silently run under the stored PAT."""
    from auto_ontology.connectors import registry

    _patch_store(monkeypatch, lambda: connections)
    monkeypatch.setattr(
        registry,
        "_get_connectors_with_meta",
        lambda **kwargs: (
            (_ for _ in ()).throw(AssertionError("PAT fallback used")),
            list(registry._connectors_meta),
        ),
    )

    with pytest.raises(DatabricksOAuthError, match="refusing to fall back"):
        registry.get_connectors_for_subject_token("sso-jwt")


def test_registry_missing_one_row_drops_only_that_connector(
    monkeypatch: MonkeyPatch,
) -> None:
    """Two federated connections, but the worker's read returns only one:
    the cached PAT connector for the missing one is dropped, and the
    healthy federated turn still runs."""
    from types import SimpleNamespace

    from auto_ontology.connectors import registry

    _patch_store(monkeypatch, lambda: [_federated_connection()])
    monkeypatch.setattr(
        databricks_oauth,
        "exchange_subject_token",
        lambda host, token: "exchanged-token",
    )
    monkeypatch.setattr(
        registry,
        "create_connector",
        lambda connection_string, **kwargs: SimpleNamespace(database_name="catalog"),
    )
    monkeypatch.setattr(
        registry,
        "_get_connectors_with_meta",
        lambda **kwargs: (
            [
                SimpleNamespace(database_name="catalog"),
                SimpleNamespace(database_name="other"),
            ],
            list(registry._connectors_meta),
        ),
    )
    monkeypatch.setattr(
        registry, "_connectors_databricks_names", {"catalog", "other"}, raising=False
    )

    loaded = registry.get_chat_connectors("sso-jwt", "catalog")
    assert [c.database_name for c in loaded] == ["catalog"]


def test_set_sso_federation_rejects_non_databricks(monkeypatch: MonkeyPatch) -> None:
    from auto_ontology.server.connections import service

    _patch_stored(monkeypatch, service, {"type": "postgresql", "database": "main"})
    with pytest.raises(ValueError, match="only supported for Databricks"):
        service.set_sso_federation(database_name="main", enabled=True)


def test_get_connectors_records_databricks_names(monkeypatch: MonkeyPatch) -> None:
    """The cache must remember which names are Databricks connectors, so
    the per-user path can refuse a PAT connector whose row its own read
    did not return."""
    from types import SimpleNamespace

    from auto_ontology.connectors import registry

    connection = {**_federated_connection(), "password": "stored-pat"}
    _patch_store(monkeypatch, lambda: [connection])
    monkeypatch.setattr(registry, "_connectors", None)
    monkeypatch.setattr(registry, "_connectors_databricks_names", set())
    monkeypatch.setattr(
        registry,
        "create_connector",
        lambda connection_string, **kwargs: SimpleNamespace(database_name="catalog"),
    )

    registry.get_connectors()

    assert registry._connectors_databricks_names == {"catalog"}


def test_registry_reuses_cached_non_federated_databricks(
    monkeypatch: MonkeyPatch,
) -> None:
    """A cached Databricks connector is reused when the current read
    still shows that connection as non-federated."""
    from types import SimpleNamespace

    from auto_ontology.connectors import registry

    other = {**_federated_connection(), "database": " other ", "sso_federation": False}
    _patch_store(monkeypatch, lambda: [_federated_connection(), other])
    monkeypatch.setattr(
        databricks_oauth,
        "exchange_subject_token",
        lambda host, token: "exchanged-token",
    )
    monkeypatch.setattr(
        registry,
        "create_connector",
        lambda connection_string, **kwargs: SimpleNamespace(database_name="catalog"),
    )
    cached_other = SimpleNamespace(database_name="other")
    monkeypatch.setattr(
        registry,
        "_get_connectors_with_meta",
        lambda **kwargs: (
            [SimpleNamespace(database_name="catalog"), cached_other],
            list(registry._connectors_meta),
        ),
    )
    monkeypatch.setattr(
        registry, "_connectors_databricks_names", {"catalog", "other"}, raising=False
    )
    monkeypatch.setattr(
        registry,
        "_connectors_meta",
        [("catalog", "databricks"), ("other", "databricks")],
    )

    loaded = registry.get_connectors_for_subject_token("sso-jwt")

    assert cached_other in loaded


def _chat_registry(
    monkeypatch: MonkeyPatch,
    connections: list[Any],
    cached: list[Any],
    meta: list[tuple[str, str]] | None = None,
) -> Any:
    from auto_ontology.connectors import registry

    _patch_store(monkeypatch, lambda: connections)
    monkeypatch.setattr(
        registry,
        "_get_connectors_with_meta",
        lambda **kwargs: (list(cached), list(registry._connectors_meta)),
    )
    monkeypatch.setattr(
        registry,
        "_connectors_meta",
        meta if meta is not None else [(c.database_name, "databricks") for c in cached],
        raising=False,
    )
    monkeypatch.setattr(
        registry,
        "_connectors_databricks_names",
        {
            name
            for name, kind in (
                meta or [(c.database_name, "databricks") for c in cached]
            )
            if kind == "databricks"
        },
        raising=False,
    )
    return registry


def test_chat_no_token_drops_federated_pat_connector(monkeypatch: MonkeyPatch) -> None:
    """Router missed the federated row: worker must not use the PAT connector."""
    from types import SimpleNamespace

    other = SimpleNamespace(database_name="warehouse")
    other2 = SimpleNamespace(database_name="mart")
    registry = _chat_registry(
        monkeypatch,
        [_federated_connection()],
        [SimpleNamespace(database_name="catalog"), other, other2],
        [("catalog", "databricks"), ("warehouse", "other"), ("mart", "other")],
    )
    with pytest.raises(DatabricksOAuthError, match="refusing"):
        registry.get_chat_connectors(None, None)


def test_chat_unrelated_missing_databricks_does_not_veto(
    monkeypatch: MonkeyPatch,
) -> None:
    """A missing unrelated catalog drops only its own PAT connector."""
    from types import SimpleNamespace

    monkeypatch.setattr(
        databricks_oauth,
        "exchange_subject_token",
        lambda host, token: "exchanged-token",
    )
    registry = _chat_registry(
        monkeypatch,
        [_federated_connection()],
        [
            SimpleNamespace(database_name="catalog"),
            SimpleNamespace(database_name="gone"),
        ],
        [("catalog", "databricks"), ("gone", "databricks")],
    )
    monkeypatch.setattr(
        registry,
        "create_connector",
        lambda connection_string, **kwargs: SimpleNamespace(database_name="catalog"),
    )
    loaded = registry.get_chat_connectors("sso-jwt", "catalog")
    assert [c.database_name for c in loaded] == ["catalog"]


def test_chat_target_federated_exchanges_only_target(monkeypatch: MonkeyPatch) -> None:
    """Token goes only to the target workspace, not every federated host."""
    from types import SimpleNamespace

    second = {
        **_federated_connection(),
        "database": "other",
        "host": "other.databricks.com",
    }
    hosts: list[str] = []
    monkeypatch.setattr(
        databricks_oauth,
        "exchange_subject_token",
        lambda host, token: hosts.append(host) or "exchanged-token",
    )
    registry = _chat_registry(
        monkeypatch,
        [_federated_connection(), second],
        [
            SimpleNamespace(database_name="catalog"),
            SimpleNamespace(database_name="other"),
        ],
    )
    monkeypatch.setattr(
        registry,
        "create_connector",
        lambda connection_string, **kwargs: SimpleNamespace(database_name="catalog"),
    )
    loaded = registry.get_chat_connectors("sso-jwt", "catalog")
    assert hosts == ["example.databricks.com"]
    assert [c.database_name for c in loaded] == ["catalog"]


def test_chat_target_non_federated_no_exchange(monkeypatch: MonkeyPatch) -> None:
    """Token present but target is non-federated: no exchange, no raise."""
    from types import SimpleNamespace

    target = {**_federated_connection(), "sso_federation": False}
    monkeypatch.setattr(
        databricks_oauth,
        "exchange_subject_token",
        lambda host, token: (_ for _ in ()).throw(AssertionError("exchange called")),
    )
    registry = _chat_registry(
        monkeypatch,
        [target, {**_federated_connection(), "database": "other"}],
        [
            SimpleNamespace(database_name="catalog"),
            SimpleNamespace(database_name="other"),
        ],
    )
    loaded = registry.get_chat_connectors("sso-jwt", "catalog")
    assert [c.database_name for c in loaded] == ["catalog"]


def test_chat_drop_leaving_one_without_target_raises(monkeypatch: MonkeyPatch) -> None:
    """Dropping must not silently reroute to the sole remaining connector."""
    from types import SimpleNamespace

    registry = _chat_registry(
        monkeypatch,
        [_federated_connection()],
        [
            SimpleNamespace(database_name="catalog"),
            SimpleNamespace(database_name="warehouse"),
        ],
        [("catalog", "databricks"), ("warehouse", "other")],
    )
    with pytest.raises(DatabricksOAuthError, match="refusing"):
        registry.get_chat_connectors(None, None)


def test_chat_flagged_non_databricks_connector_dropped(
    monkeypatch: MonkeyPatch,
) -> None:
    """Legacy true flag on another type: refuse its stored credentials, no token."""
    from types import SimpleNamespace

    registry = _chat_registry(
        monkeypatch,
        [{"type": "snowflake", "database": "warehouse", "sso_federation": True}],
        [
            SimpleNamespace(database_name="warehouse"),
            SimpleNamespace(database_name="a"),
            SimpleNamespace(database_name="b"),
        ],
        [("warehouse", "other"), ("a", "other"), ("b", "other")],
    )
    loaded = registry.get_chat_connectors(None, None)
    assert [c.database_name for c in loaded] == ["a", "b"]


def test_chat_env_connector_kept_unless_federated_record(
    monkeypatch: MonkeyPatch,
) -> None:
    """Env connectors have no stored flag; only a same-name federated record drops them."""
    from types import SimpleNamespace

    env = SimpleNamespace(database_name="catalog")
    registry = _chat_registry(monkeypatch, [], [env], [("catalog", "env")])
    assert registry.get_chat_connectors(None, None) == [env]

    registry = _chat_registry(
        monkeypatch,
        [_federated_connection()],
        [env, SimpleNamespace(database_name="a"), SimpleNamespace(database_name="b")],
        [("catalog", "env"), ("a", "other"), ("b", "other")],
    )
    with pytest.raises(DatabricksOAuthError, match="refusing"):
        registry.get_chat_connectors(None, None)


def test_set_sso_federation_vault_blanks_catalog(monkeypatch: MonkeyPatch) -> None:
    """Vault write must clear stale catalog JSON so a Vault miss cannot revive it."""
    from auto_ontology.server.connections import service

    stored = {**_federated_connection(), "sso_federation": False}
    calls: list[tuple[str, Any]] = []
    _patch_stored(monkeypatch, service, stored)
    monkeypatch.setattr(service, "is_vault_configured", lambda: True)
    monkeypatch.setattr(
        service, "write_secret", lambda name, conn: calls.append(("vault", conn))
    )
    monkeypatch.setattr(
        service,
        "clear_connection",
        lambda **kwargs: calls.append(("catalog", kwargs)) or True,
    )
    monkeypatch.setattr(
        service,
        "insert_connection",
        lambda **kwargs: (_ for _ in ()).throw(
            AssertionError("cleanup must not upsert")
        ),
    )
    monkeypatch.setattr(service, "invalidate_connectors_cache", lambda: None)
    monkeypatch.setattr(service, "refresh_chat_workers", lambda: None)

    result = service.set_sso_federation(database_name="catalog", enabled=True)

    assert [kind for kind, _ in calls] == ["vault", "catalog"]
    assert calls[1][1] == {"database_name": "catalog"}
    assert result["legacy_copy_cleared"] is True


def _strict_read_fails(monkeypatch: MonkeyPatch) -> None:
    """Vault read failure: forgiving read masks it as no connections."""
    import auto_ontology.dal.connections as dal

    def boom() -> list[Any]:
        raise ConnectionError("vault unreachable")

    monkeypatch.setattr(dal, "list_connections", lambda: [])
    monkeypatch.setattr(dal, "list_connections_strict", boom)
    monkeypatch.setattr(dal, "read_connection_records", boom)


@pytest.mark.parametrize("target", [None, "catalog"])
@pytest.mark.parametrize("subject_token", [None, "sso-jwt"])
def test_chat_refuses_env_connectors_when_store_read_fails(
    monkeypatch: MonkeyPatch, target: str | None, subject_token: str | None
) -> None:
    """A Vault outage must not switch chat to same-name env credentials.

    The blanked catalog row plus a failed Vault read leaves no readable UI
    connection, so the cache can hold CONNECTION_STRINGS connectors carrying
    a stored PAT. Two env connectors, so the dropped-guard cannot hide it.
    """
    from types import SimpleNamespace

    env = [
        SimpleNamespace(database_name="catalog"),
        SimpleNamespace(database_name="hr"),
    ]
    registry = _chat_registry(monkeypatch, [], env, [("catalog", "env"), ("hr", "env")])
    monkeypatch.setattr(registry, "_connectors", env)
    _strict_read_fails(monkeypatch)

    with pytest.raises(ConnectionError, match="vault unreachable"):
        registry.get_chat_connectors(subject_token, target)


def test_chat_store_failure_with_other_only_cache_returns_cache(
    monkeypatch: MonkeyPatch,
) -> None:
    """Non-Databricks UI connectors can never hold a federated identity,
    so a store failure still returns that cache (availability preserved)."""
    from types import SimpleNamespace

    cached = [SimpleNamespace(database_name="warehouse")]
    registry = _chat_registry(monkeypatch, [], cached, [("warehouse", "other")])
    monkeypatch.setattr(registry, "_connectors", cached)
    _strict_read_fails(monkeypatch)

    assert registry.get_chat_connectors(None, None) == cached


def test_chat_dropped_guard_counts_exchanged_replacements(
    monkeypatch: MonkeyPatch,
) -> None:
    """The reroute guard counts the final set: one kept connector plus the
    exchanged federated replacement is two, not a silent reroute to one."""
    from types import SimpleNamespace

    monkeypatch.setattr(
        databricks_oauth,
        "exchange_subject_token",
        lambda host, token: "exchanged-token",
    )
    registry = _chat_registry(
        monkeypatch,
        [
            _federated_connection(),
            {"type": "snowflake", "database": "pg", "sso_federation": True},
        ],
        [SimpleNamespace(database_name="hr"), SimpleNamespace(database_name="pg")],
        [("hr", "other"), ("pg", "other")],
    )
    monkeypatch.setattr(
        registry,
        "create_connector",
        lambda connection_string, **kwargs: SimpleNamespace(database_name="catalog"),
    )

    loaded = registry.get_chat_connectors("sso-jwt", None)

    assert [c.database_name for c in loaded] == ["hr", "catalog"]


def test_chat_dropped_guard_rejects_single_final_without_exchanging(
    monkeypatch: MonkeyPatch,
) -> None:
    """Still reject a final set of one, and refuse before exchanging."""
    from types import SimpleNamespace

    exchanges: list[str] = []
    monkeypatch.setattr(
        databricks_oauth,
        "exchange_subject_token",
        lambda host, token: exchanges.append(host) or "exchanged-token",
    )
    registry = _chat_registry(
        monkeypatch,
        [
            _federated_connection(),
            {"type": "snowflake", "database": "pg", "sso_federation": True},
        ],
        [SimpleNamespace(database_name="pg")],
        [("pg", "other")],
    )

    with pytest.raises(DatabricksOAuthError, match="refusing"):
        registry.get_chat_connectors("sso-jwt", None)
    assert exchanges == []


def test_list_connections_strict_raises_on_vault_failure(
    monkeypatch: MonkeyPatch,
) -> None:
    """Strict read: a failed Vault lookup raises instead of masking the row."""
    from types import SimpleNamespace

    import auto_ontology.dal.connections as dal

    row = {"name": "catalog", "connection": None}
    monkeypatch.setattr(
        dal, "store", lambda: SimpleNamespace(query_read=lambda q: [row])
    )

    def boom(names: Any) -> Any:
        raise ConnectionError("vault unreachable")

    monkeypatch.setattr(dal, "read_secrets_strict", boom)

    with pytest.raises(ConnectionError, match="vault unreachable"):
        dal.list_connections_strict()


def test_list_connections_strict_missing_secret_falls_back_to_row(
    monkeypatch: MonkeyPatch,
) -> None:
    """Only a genuinely missing secret falls back to the catalog row."""
    from types import SimpleNamespace

    import auto_ontology.dal.connections as dal

    legacy = {"type": "databricks", "database": "catalog", "sso_federation": True}
    row = {"name": "catalog", "connection": legacy}
    monkeypatch.setattr(
        dal, "store", lambda: SimpleNamespace(query_read=lambda q: [row])
    )
    monkeypatch.setattr(dal, "read_secrets_strict", lambda names: {"catalog": None})

    assert dal.list_connections_strict() == [legacy]


def test_set_sso_federation_legacy_blank_failure_rolls_back(
    monkeypatch: MonkeyPatch,
) -> None:
    """Legacy sole copy migrating to Vault: if blanking the catalog copy
    fails after the Vault write, the secret is rolled back and the
    change reports failure, so the obsolete copy never sits readable
    behind a committed change a Vault miss could undo."""
    from auto_ontology.server.connections import service

    stored = {**_federated_connection(), "sso_federation": False}
    refreshed: list[bool] = []
    rolled_back: list[str] = []
    _patch_stored(monkeypatch, service, stored)
    monkeypatch.setattr(service, "is_vault_configured", lambda: True)
    monkeypatch.setattr(service, "has_secret", lambda name: False)
    monkeypatch.setattr(service, "write_secret", lambda name, conn: None)
    monkeypatch.setattr(
        service, "delete_secrets", lambda name: rolled_back.append(name)
    )

    def blank_fails(**kwargs: Any) -> None:
        raise ConnectionError("catalog write failed")

    monkeypatch.setattr(service, "clear_connection", blank_fails)
    monkeypatch.setattr(service, "_catalog_payload_present", lambda name: "present")
    monkeypatch.setattr(
        service, "_refresh_connection_caches", lambda: refreshed.append(True)
    )

    with pytest.raises(ConnectionError, match="rolled back"):
        service.set_sso_federation(database_name="catalog", enabled=True)

    assert rolled_back == ["catalog"]
    assert refreshed == []


def test_set_sso_federation_vault_write_failure_skips_catalog(
    monkeypatch: MonkeyPatch,
) -> None:
    """If the Vault write itself fails, nothing changed and the error shows."""
    from auto_ontology.server.connections import service

    stored = {**_federated_connection(), "sso_federation": False}
    _patch_stored(monkeypatch, service, stored)
    monkeypatch.setattr(service, "is_vault_configured", lambda: True)

    def write_fails(name: str, conn: Any) -> None:
        raise ConnectionError("vault write failed")

    monkeypatch.setattr(service, "write_secret", write_fails)
    monkeypatch.setattr(
        service,
        "clear_connection",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("catalog touched")),
    )

    with pytest.raises(ConnectionError, match="vault write failed"):
        service.set_sso_federation(database_name="catalog", enabled=True)


@pytest.mark.parametrize(
    ("cached_names", "meta", "subject_token"),
    [
        (
            ["warehouse", "catalog"],
            [("warehouse", "other"), ("catalog", "databricks")],
            None,
        ),
        (["warehouse"], [("warehouse", "other")], "sso-jwt"),
        (["warehouse"], [], None),
        (["warehouse"], [("other-name", "other")], None),
    ],
)
def test_chat_store_failure_refuses_unproven_cache(
    monkeypatch: MonkeyPatch,
    cached_names: list[str],
    meta: list[tuple[str, str]],
    subject_token: str | None,
) -> None:
    """Only an all-other cache with aligned metadata survives a store failure."""
    from types import SimpleNamespace

    cached = [SimpleNamespace(database_name=name) for name in cached_names]
    registry = _chat_registry(monkeypatch, [], cached, meta)
    monkeypatch.setattr(registry, "_connectors", cached)
    _strict_read_fails(monkeypatch)

    with pytest.raises(ConnectionError, match="vault unreachable"):
        registry.get_chat_connectors(subject_token, None)


def test_set_sso_federation_store_failure_writes_nothing(
    monkeypatch: MonkeyPatch,
) -> None:
    """Toggle reads strictly: a Vault blip must not overwrite the current
    secret with a stale catalog copy, or report the connection missing."""
    from auto_ontology.server.connections import service

    def boom(name: str) -> Any:
        raise ConnectionError("vault unreachable")

    monkeypatch.setattr(service, "find_connection_records", boom)
    monkeypatch.setattr(
        service,
        "write_secret",
        lambda name, conn: (_ for _ in ()).throw(AssertionError("vault written")),
    )

    with pytest.raises(ConnectionError, match="vault unreachable"):
        service.set_sso_federation(database_name="catalog", enabled=True)


def test_chat_targeted_healthy_despite_unrelated_lookup_failure(
    monkeypatch: MonkeyPatch,
) -> None:
    """One unrelated Vault failure drops only that connector, not the turn."""
    from types import SimpleNamespace

    import auto_ontology.dal.connections as dal
    from auto_ontology.connectors import registry

    healthy = {**_federated_connection(), "sso_federation": False}
    records = [
        dal.ConnectionRecord(name="catalog", connection=healthy),
        dal.ConnectionRecord(name="hr", connection=None, lookup_failed=True),
    ]
    monkeypatch.setattr(dal, "read_connection_records", lambda: records)
    cached = [
        SimpleNamespace(database_name="catalog"),
        SimpleNamespace(database_name="hr"),
    ]
    monkeypatch.setattr(
        registry,
        "_get_connectors_with_meta",
        lambda **kwargs: (list(cached), list(registry._connectors_meta)),
    )
    monkeypatch.setattr(
        registry,
        "_connectors_meta",
        [("catalog", "databricks"), ("hr", "env")],
    )

    loaded = registry.get_chat_connectors("sso-jwt", "catalog")

    assert [c.database_name for c in loaded] == ["catalog"]


def test_chat_untargeted_lookup_failure_still_refuses(
    monkeypatch: MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    import auto_ontology.dal.connections as dal
    from auto_ontology.connectors import registry

    healthy = {**_federated_connection(), "sso_federation": False}
    records = [
        dal.ConnectionRecord(name="catalog", connection=healthy),
        dal.ConnectionRecord(name="hr", connection=None, lookup_failed=True),
    ]
    monkeypatch.setattr(dal, "read_connection_records", lambda: records)
    monkeypatch.setattr(
        registry,
        "_get_connectors_with_meta",
        lambda **kwargs: (
            [SimpleNamespace(database_name="catalog")],
            list(registry._connectors_meta),
        ),
    )
    monkeypatch.setattr(registry, "_connectors_meta", [("catalog", "databricks")])

    with pytest.raises(ConnectionError, match="could not be read"):
        registry.get_chat_connectors(None, None)


def test_management_reads_only_own_record(monkeypatch: MonkeyPatch) -> None:
    """Toggle succeeds while an unrelated record is unreadable: the service
    only ever asks for its own record."""
    from auto_ontology.server.connections import service

    stored = {**_federated_connection(), "sso_federation": False}
    asked: list[str] = []

    def read_record(name: str) -> Any:
        asked.append(name)
        import auto_ontology.dal.connections as dal

        return [dal.ConnectionRecord(name=name, connection=stored)]

    monkeypatch.setattr(service, "find_connection_records", read_record)
    monkeypatch.setattr(service, "is_vault_configured", lambda: True)
    monkeypatch.setattr(service, "write_secret", lambda name, conn: None)
    monkeypatch.setattr(service, "clear_connection", lambda **kwargs: True)
    monkeypatch.setattr(service, "_refresh_connection_caches", lambda: None)

    result = service.set_sso_federation(database_name="catalog", enabled=True)

    assert asked == ["catalog"]
    assert result["legacy_copy_cleared"] is True


def test_record_lookup_failure_ignores_legacy_catalog_copy() -> None:
    import auto_ontology.dal.connections as dal

    row = {
        "name": "catalog",
        "connection": {"type": "databricks", "database": "catalog"},
    }
    record = dal._record_from_row(row, None, lookup_failed=True)
    assert record.connection is None
    assert record.lookup_failed is True
    # The row itself carries a payload, which is what proves a UI
    # connection exists behind the failed lookup.
    assert record.stored_payload is True


def test_record_from_row_stored_payload_plumbing() -> None:
    """stored_payload tracks the catalog row's own value through
    every branch, so successor checks can tell a proven connection
    from a genuinely unknown failed lookup."""
    import auto_ontology.dal.connections as dal

    secret = {"type": "postgres", "database": "catalog"}
    empty = dal._record_from_row({"name": "x", "connection": None}, None, False)
    assert empty.state is dal.ConnectionRecordState.EMPTY_ROW
    assert empty.stored_payload is False

    secret_only = dal._record_from_row({"name": "x", "connection": None}, secret, False)
    assert secret_only.connection == secret
    assert secret_only.stored_payload is False
    assert secret_only.legacy_catalog_copy is False

    both = dal._record_from_row({"name": "x", "connection": secret}, secret, False)
    assert both.stored_payload is True
    assert both.legacy_catalog_copy is True

    corrupt_secret = dal._record_from_row(
        {"name": "x", "connection": secret}, "not-a-mapping", False
    )
    assert corrupt_secret.state is dal.ConnectionRecordState.CORRUPT
    assert corrupt_secret.stored_payload is True

    unreadable_empty = dal._record_from_row(
        {"name": "x", "connection": ""}, None, lookup_failed=True
    )
    assert unreadable_empty.stored_payload is False


def test_chat_corrupt_record_cold_cache_untargeted_refuses(
    monkeypatch: MonkeyPatch,
) -> None:
    """A corrupt record excluded on a cold rebuild must still count as
    dropped: with one healthy connector left, an untargeted turn would
    otherwise look unambiguous and route legacy SQL to the survivor."""
    from types import SimpleNamespace

    import auto_ontology.dal.connections as dal
    from auto_ontology.connectors import registry

    healthy = {**_federated_connection(), "sso_federation": False}
    records = [
        dal.ConnectionRecord(name="catalog", connection=healthy),
        dal.ConnectionRecord(name="hr", connection=None, corrupt=True),
    ]
    monkeypatch.setattr(dal, "read_connection_records", lambda: records)
    # Cold cache: the rebuild already excluded the corrupt record, so the
    # cached list never contained it and dropped stays empty.
    monkeypatch.setattr(
        registry,
        "_get_connectors_with_meta",
        lambda **kwargs: (
            [SimpleNamespace(database_name="catalog")],
            list(registry._connectors_meta),
        ),
    )
    monkeypatch.setattr(registry, "_connectors_meta", [("catalog", "databricks")])

    with pytest.raises(DatabricksOAuthError, match="route safely"):
        registry.get_chat_connectors(None, None)


def test_chat_corrupt_record_two_healthy_untargeted_runs(
    monkeypatch: MonkeyPatch,
) -> None:
    """Corrupt beside two healthy connectors: routing stays ambiguous in
    the safe direction, the turn runs on the readable pair."""
    from types import SimpleNamespace

    import auto_ontology.dal.connections as dal
    from auto_ontology.connectors import registry

    healthy = {**_federated_connection(), "sso_federation": False}
    other = {"type": "postgres", "database": "hr", "host": "h"}
    records = [
        dal.ConnectionRecord(name="catalog", connection=healthy),
        dal.ConnectionRecord(name="hr", connection=other),
        dal.ConnectionRecord(name="broken", connection=None, corrupt=True),
    ]
    monkeypatch.setattr(dal, "read_connection_records", lambda: records)
    cached = [
        SimpleNamespace(database_name="catalog"),
        SimpleNamespace(database_name="hr"),
    ]
    monkeypatch.setattr(
        registry,
        "_get_connectors_with_meta",
        lambda **kwargs: (list(cached), list(registry._connectors_meta)),
    )
    monkeypatch.setattr(
        registry, "_connectors_meta", [("catalog", "databricks"), ("hr", "other")]
    )

    loaded = registry.get_chat_connectors(None, None)
    assert [c.database_name for c in loaded] == ["catalog", "hr"]


def test_commit_secret_present_clears_catalog_before_vault(
    monkeypatch: MonkeyPatch,
) -> None:
    """Secret exists, catalog copy redundant: blank it first, so a
    blanking failure aborts before anything commits and no obsolete
    copy can revive behind the new secret."""
    from auto_ontology.server.connections import service

    stored = {**_federated_connection(), "sso_federation": False}
    calls: list[str] = []
    _patch_stored(monkeypatch, service, stored)
    monkeypatch.setattr(service, "is_vault_configured", lambda: True)
    monkeypatch.setattr(service, "has_secret", lambda name: True)
    monkeypatch.setattr(
        service,
        "clear_connection",
        lambda **kwargs: calls.append("catalog") or True,
    )
    monkeypatch.setattr(
        service, "write_secret", lambda name, conn: calls.append("vault")
    )
    monkeypatch.setattr(service, "_refresh_connection_caches", lambda: None)

    result = service.set_sso_federation(database_name="catalog", enabled=True)

    assert calls == ["catalog", "vault"]
    assert result["legacy_copy_cleared"] is True


def test_commit_secret_present_blank_failure_aborts_before_vault(
    monkeypatch: MonkeyPatch,
) -> None:
    from auto_ontology.server.connections import service

    stored = {**_federated_connection(), "sso_federation": False}
    _patch_stored(monkeypatch, service, stored)
    monkeypatch.setattr(service, "is_vault_configured", lambda: True)
    monkeypatch.setattr(service, "has_secret", lambda name: True)

    def blank_fails(**kwargs: Any) -> None:
        raise ConnectionError("catalog write failed")

    monkeypatch.setattr(service, "clear_connection", blank_fails)
    monkeypatch.setattr(
        service,
        "write_secret",
        lambda name, conn: (_ for _ in ()).throw(AssertionError("vault written")),
    )

    with pytest.raises(ConnectionError, match="catalog write failed"):
        service.set_sso_federation(database_name="catalog", enabled=True)


def test_commit_legacy_double_failure_reports_uncleared(
    monkeypatch: MonkeyPatch,
) -> None:
    """Blanking and rollback both fail: the committed change is reported
    with legacy_copy_cleared false rather than claimed clean."""
    from auto_ontology.server.connections import service

    stored = {**_federated_connection(), "sso_federation": False}
    _patch_stored(monkeypatch, service, stored)
    monkeypatch.setattr(service, "is_vault_configured", lambda: True)
    # No secret before; secret remains after the failed rollback.
    secret_checks = iter([False, True])
    monkeypatch.setattr(service, "has_secret", lambda name: next(secret_checks))
    monkeypatch.setattr(service, "write_secret", lambda name, conn: None)
    monkeypatch.setattr(service, "_catalog_payload_present", lambda name: "present")
    monkeypatch.setattr(
        service,
        "clear_connection",
        lambda **kwargs: (_ for _ in ()).throw(ConnectionError("catalog down")),
    )
    monkeypatch.setattr(
        service,
        "delete_secrets",
        lambda name: (_ for _ in ()).throw(ConnectionError("vault down")),
    )
    monkeypatch.setattr(service, "_refresh_connection_caches", lambda: None)

    result = service.set_sso_federation(database_name="catalog", enabled=True)

    assert result["legacy_copy_cleared"] is False


def test_get_connectors_store_failure_env_fallback_uncached(
    monkeypatch: MonkeyPatch,
) -> None:
    """Whole-store failure with CONNECTION_STRINGS set: env connectors
    serve this call only, uncached, so env ingestion does not stall
    on a Vault login and recovery is automatic."""
    from types import SimpleNamespace

    import auto_ontology.dal.connections as dal
    from auto_ontology.connectors import registry

    def boom() -> list[Any]:
        raise ConnectionError("vault login failed")

    monkeypatch.setattr(dal, "read_connection_records", boom)
    monkeypatch.setenv("CONNECTION_STRINGS", "postgresql://envuser@envhost/envdb")
    monkeypatch.setattr(registry, "_connectors", None)
    monkeypatch.setattr(registry, "_ephemeral_connectors", {})
    built: list[Any] = []

    def fake_create(connection_string: str, **kwargs: Any) -> Any:
        connector = SimpleNamespace(
            database_name="envdb", close=lambda: built.append("closed")
        )
        built.append(connector)
        return connector

    monkeypatch.setattr(registry, "create_connector", fake_create)

    monkeypatch.setattr(registry, "_connectors_meta", [])
    loaded, meta = registry._get_connectors_with_meta()
    assert [c.database_name for c in loaded] == ["envdb"]
    assert registry._connectors is None
    # Meta bound to the ephemeral set, not published globally.
    assert meta == [("envdb", "env")]
    assert registry._connectors_meta == []

    # Next call rebuilds and closes the previous ephemeral set.
    loaded2 = registry.get_connectors()
    assert loaded2[0] is not loaded[0]
    assert "closed" in built
    registry.close_ephemeral_connectors(loaded2)


def test_partial_load_previous_set_closed_on_rebuild(
    monkeypatch: MonkeyPatch,
) -> None:
    """While a record stays corrupt, each rebuild closes the previous
    partial set instead of leaking connectors per call."""
    from types import SimpleNamespace

    import auto_ontology.dal.connections as dal
    from auto_ontology.connectors import registry

    healthy = {**_federated_connection(), "sso_federation": False, "password": "pat"}
    records = [
        dal.ConnectionRecord(name="catalog", connection=healthy),
        dal.ConnectionRecord(name="hr", connection=None, corrupt=True),
    ]
    monkeypatch.setattr(dal, "read_connection_records", lambda: records)
    monkeypatch.setattr(registry, "_connectors", None)
    monkeypatch.setattr(registry, "_ephemeral_connectors", {})
    closed: list[str] = []

    def fake_create(connection_string: str, **kwargs: Any) -> Any:
        connector = SimpleNamespace(database_name="catalog")
        connector.close = lambda: closed.append("catalog")
        return connector

    monkeypatch.setattr(registry, "create_connector", fake_create)

    first = registry.get_connectors()
    second = registry.get_connectors()
    assert closed == ["catalog"]
    registry.close_ephemeral_connectors(second)
    assert closed == ["catalog", "catalog"]
    # Exactly once: closing again is a no-op.
    registry.close_ephemeral_connectors(second)
    assert closed == ["catalog", "catalog"]
    assert first[0] is not second[0]


def test_get_connectors_build_failure_closes_loaded(
    monkeypatch: MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    import auto_ontology.dal.connections as dal
    from auto_ontology.connectors import registry

    records = [
        dal.ConnectionRecord(
            name="a",
            connection={
                "type": "postgres",
                "database": "a",
                "host": "h",
                "user": "u",
                "password": "p",
            },
        ),
        dal.ConnectionRecord(
            name="b",
            connection={
                "type": "postgres",
                "database": "b",
                "host": "h",
                "user": "u",
                "password": "p",
            },
        ),
    ]
    monkeypatch.setattr(dal, "read_connection_records", lambda: records)
    monkeypatch.setattr(registry, "_connectors", None)
    closed: list[str] = []
    calls = {"n": 0}

    def fake_create(connection_string: str, **kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 2:
            raise ConnectionError("driver down")
        connector = SimpleNamespace(database_name="a")
        connector.close = lambda: closed.append("a")
        return connector

    monkeypatch.setattr(registry, "create_connector", fake_create)

    with pytest.raises(ConnectionError, match="driver down"):
        registry.get_connectors()
    assert closed == ["a"]


def test_chat_env_connectors_dropped_beside_corrupt_record(
    monkeypatch: MonkeyPatch,
) -> None:
    """Store-failure env fallback inside get_connectors must not run
    beside a corrupt UI record the chat read already saw."""
    from types import SimpleNamespace

    import auto_ontology.dal.connections as dal
    from auto_ontology.connectors import registry

    records = [dal.ConnectionRecord(name="hr", connection=None, corrupt=True)]
    monkeypatch.setattr(dal, "read_connection_records", lambda: records)
    cached = [
        SimpleNamespace(database_name="envdb"),
        SimpleNamespace(database_name="otherdb"),
    ]
    monkeypatch.setattr(
        registry,
        "_get_connectors_with_meta",
        lambda **kwargs: (list(cached), list(registry._connectors_meta)),
    )
    monkeypatch.setattr(
        registry, "_connectors_meta", [("envdb", "env"), ("otherdb", "env")]
    )

    with pytest.raises(DatabricksOAuthError, match="route safely"):
        registry.get_chat_connectors(None, None)


def test_get_connectors_incomplete_record_skipped_not_fatal(
    monkeypatch: MonkeyPatch,
) -> None:
    """One readable-but-incomplete record must not take down every
    connector: it is skipped, the load is partial, healthy ones load."""
    from types import SimpleNamespace

    import auto_ontology.dal.connections as dal
    from auto_ontology.connectors import registry

    healthy = {**_federated_connection(), "sso_federation": False, "password": "pat"}
    records = [
        dal.ConnectionRecord(name="catalog", connection=healthy),
        dal.ConnectionRecord(
            name="broken",
            connection={"type": "postgres", "database": "broken", "host": "h"},
        ),
    ]
    monkeypatch.setattr(dal, "read_connection_records", lambda: records)
    monkeypatch.setattr(registry, "_connectors", None)
    monkeypatch.setattr(registry, "_ephemeral_connectors", {})
    monkeypatch.setattr(
        registry,
        "create_connector",
        lambda cs, **kwargs: SimpleNamespace(
            database_name="catalog", close=lambda: None
        ),
    )

    loaded = registry.get_connectors()
    assert [c.database_name for c in loaded] == ["catalog"]
    assert registry._connectors is None
    registry.close_ephemeral_connectors(loaded)


def test_chat_unbuildable_record_untargeted_and_targeted_refuse(
    monkeypatch: MonkeyPatch,
) -> None:
    """A readable record that cannot build a spec is excluded like a
    corrupt one: untargeted with one survivor refuses, and a turn
    targeted at the broken record must not run on the healthy sibling."""
    from types import SimpleNamespace

    import auto_ontology.dal.connections as dal
    from auto_ontology.connectors import registry

    healthy = {**_federated_connection(), "sso_federation": False, "password": "pat"}
    records = [
        dal.ConnectionRecord(name="catalog", connection=healthy),
        dal.ConnectionRecord(
            name="broken",
            connection={"type": "postgres", "database": "broken", "host": "h"},
        ),
    ]
    monkeypatch.setattr(dal, "read_connection_records", lambda: records)
    monkeypatch.setattr(
        registry,
        "_get_connectors_with_meta",
        lambda **kwargs: (
            [SimpleNamespace(database_name="catalog")],
            list(registry._connectors_meta),
        ),
    )
    monkeypatch.setattr(registry, "_connectors_meta", [("catalog", "databricks")])

    with pytest.raises(DatabricksOAuthError, match="route safely"):
        registry.get_chat_connectors(None, None)
    with pytest.raises(DatabricksOAuthError):
        registry.get_chat_connectors(None, "broken")
    loaded = registry.get_chat_connectors(None, "catalog")
    assert [c.database_name for c in loaded] == ["catalog"]


def test_get_connectors_env_fallback_blocked_beside_lookup_failed_record(
    monkeypatch: MonkeyPatch,
) -> None:
    """Fail closed (round 8): a same-name record whose Vault lookup
    failed proves a UI connection exists, so env credentials must not
    substitute for it in ingestion and widen scope past its saved
    schema/table filters. This replaces the earlier envdb expectation
    that env ingestion continued beside the failed record. An empty
    successfully-read row beside it does not change that."""
    from types import SimpleNamespace

    import auto_ontology.dal.connections as dal
    from auto_ontology.connectors import registry

    records = [
        dal.ConnectionRecord(name="envdb", connection=None, lookup_failed=True),
        dal.ConnectionRecord(name="empty", connection=None),
    ]
    monkeypatch.setattr(dal, "read_connection_records", lambda: records)
    monkeypatch.setenv("CONNECTION_STRINGS", "postgresql://envuser@envhost/envdb")
    monkeypatch.setattr(registry, "_connectors", None)
    monkeypatch.setattr(registry, "_ephemeral_connectors", {})
    monkeypatch.setattr(
        registry,
        "create_connector",
        lambda cs, **kwargs: SimpleNamespace(database_name="envdb", close=lambda: None),
    )

    assert registry.get_connectors() == []
    assert registry._connectors is None


def test_partial_load_leased_set_survives_rebuild(
    monkeypatch: MonkeyPatch,
) -> None:
    """A leased partial set (ingestion holding it) is retired, not
    closed, by the next rebuild; it closes on release."""
    from types import SimpleNamespace

    import auto_ontology.dal.connections as dal
    from auto_ontology.connectors import registry

    healthy = {**_federated_connection(), "sso_federation": False, "password": "pat"}
    records = [
        dal.ConnectionRecord(name="catalog", connection=healthy),
        dal.ConnectionRecord(name="hr", connection=None, corrupt=True),
    ]
    monkeypatch.setattr(dal, "read_connection_records", lambda: records)
    monkeypatch.setattr(registry, "_connectors", None)
    monkeypatch.setattr(registry, "_ephemeral_connectors", {})
    closed: list[str] = []

    def fake_create(connection_string: str, **kwargs: Any) -> Any:
        connector = SimpleNamespace(database_name="catalog")
        connector.close = lambda: closed.append("catalog")
        return connector

    monkeypatch.setattr(registry, "create_connector", fake_create)

    first = registry.get_connectors(lease=True)
    second = registry.get_connectors()
    assert closed == []
    registry.close_ephemeral_connectors(first)
    assert closed == ["catalog"]
    registry.close_ephemeral_connectors(second)
    assert closed == ["catalog", "catalog"]


def test_queued_reset_stands_down_when_successor_exists(
    monkeypatch: MonkeyPatch,
) -> None:
    """A reset queued by name must not erase a same-name successor
    created (and ingested) before it ran."""
    from contextlib import nullcontext

    import auto_ontology.dal.connections as dal
    from auto_ontology.dal import reset

    monkeypatch.setattr(reset, "hold_scope", lambda name: nullcontext())
    monkeypatch.setattr(dal, "connection_exists", lambda name: True)

    result = reset.delete_all_data("catalog")
    assert result.data_rows == 0
    assert result.semantic_rows == 0
    assert result.status == "skipped_successor"


def test_cached_set_leased_survives_invalidation(
    monkeypatch: MonkeyPatch,
) -> None:
    """Leases cover complete/cached loads too: invalidation retires a
    leased cached set instead of closing it under its holder."""
    from types import SimpleNamespace

    import auto_ontology.dal.connections as dal
    from auto_ontology.connectors import registry

    healthy = {**_federated_connection(), "sso_federation": False}
    records = [dal.ConnectionRecord(name="catalog", connection=healthy)]
    monkeypatch.setattr(dal, "read_connection_records", lambda: records)
    monkeypatch.setattr(registry, "_connectors", None)
    monkeypatch.setattr(registry, "_ephemeral_connectors", {})
    monkeypatch.setattr(registry, "_ephemeral_leases", {})
    monkeypatch.setattr(registry, "_ephemeral_retired", set())
    closed: list[str] = []

    def fake_create(connection_string: str, **kwargs: Any) -> Any:
        connector = SimpleNamespace(database_name="catalog")
        connector.close = lambda: closed.append("catalog")
        return connector

    monkeypatch.setattr(registry, "create_connector", fake_create)

    loaded = registry.get_connectors(lease=True)
    registry.invalidate_connectors_cache()
    assert closed == []
    registry.close_ephemeral_connectors(loaded)
    assert closed == ["catalog"]


def test_get_connectors_env_fallback_beside_empty_rows_only(
    monkeypatch: MonkeyPatch,
) -> None:
    """Empty successfully-read catalog rows are not UI connections:
    env ingestion still runs beside them (the ingested env database
    is exactly such a row)."""
    from types import SimpleNamespace

    import auto_ontology.dal.connections as dal
    from auto_ontology.connectors import registry

    records = [dal.ConnectionRecord(name="envdb", connection=None)]
    monkeypatch.setattr(dal, "read_connection_records", lambda: records)
    monkeypatch.setenv("CONNECTION_STRINGS", "postgresql://envuser@envhost/envdb")
    monkeypatch.setattr(registry, "_connectors", None)
    monkeypatch.setattr(registry, "_ephemeral_connectors", {})
    monkeypatch.setattr(
        registry,
        "create_connector",
        lambda cs, **kwargs: SimpleNamespace(database_name="envdb", close=lambda: None),
    )

    loaded = registry.get_connectors()
    assert [c.database_name for c in loaded] == ["envdb"]
    registry.close_ephemeral_connectors(loaded)


@pytest.mark.parametrize(
    "record",
    [
        {"name": "envdb", "connection": None, "corrupt": True},
        {
            "name": "envdb",
            "connection": {
                "type": "postgres",
                "database": "envdb",
                "host": "h",
                "password": "SECRETXYZ",
            },
        },
    ],
)
def test_get_connectors_env_blocked_by_corrupt_or_unbuildable(
    monkeypatch: MonkeyPatch, record: dict[str, Any], caplog: Any
) -> None:
    """Corrupt and readable-but-unbuildable UI records block env
    substitution in ingestion, like a failed lookup. The unbuildable
    log carries the name and exception type only, never the raw
    message or any credential fragment."""
    from types import SimpleNamespace

    import auto_ontology.dal.connections as dal
    from auto_ontology.connectors import registry

    monkeypatch.setattr(
        dal, "read_connection_records", lambda: [dal.ConnectionRecord(**record)]
    )
    monkeypatch.setenv("CONNECTION_STRINGS", "postgresql://envuser@envhost/envdb")
    monkeypatch.setattr(registry, "_connectors", None)
    monkeypatch.setattr(registry, "_ephemeral_connectors", {})
    monkeypatch.setattr(
        registry,
        "create_connector",
        lambda cs, **kwargs: SimpleNamespace(database_name="envdb", close=lambda: None),
    )

    with caplog.at_level(logging.WARNING):
        assert registry.get_connectors() == []
    assert "SECRETXYZ" not in caplog.text
    if record.get("connection"):
        assert "envdb" in caplog.text
        assert "ValueError" in caplog.text


def test_chat_env_connector_kept_beside_empty_catalog_row(
    monkeypatch: MonkeyPatch,
) -> None:
    """After the first env ingest creates the catalog row, chat must
    keep the env connector: an empty row is not a UI connection.
    Targeted (any case) and untargeted turns both run."""
    from types import SimpleNamespace

    import auto_ontology.dal.connections as dal
    from auto_ontology.connectors import registry

    env = SimpleNamespace(database_name="envdb", close=lambda: None)
    records = [dal.ConnectionRecord(name="EnvDB", connection=None)]
    monkeypatch.setattr(dal, "read_connection_records", lambda: records)
    monkeypatch.setattr(
        registry,
        "_get_connectors_with_meta",
        lambda **kwargs: ([env], list(registry._connectors_meta)),
    )
    monkeypatch.setattr(registry, "_connectors_meta", [("envdb", "env")])

    assert registry.get_chat_connectors(None, None) == [env]
    assert registry.get_chat_connectors(None, "ENVDB") == [env]


def test_chat_store_outage_fallback_release_never_closes_cached(
    monkeypatch: MonkeyPatch,
) -> None:
    """The outage fallback must lease the cached set it hands out:
    the worker's release (even twice) must not close connectors the
    cache still holds."""
    from types import SimpleNamespace

    closed: list[str] = []
    cached = SimpleNamespace(
        database_name="warehouse", close=lambda: closed.append("warehouse")
    )
    registry = _chat_registry(monkeypatch, [], [cached], [("warehouse", "other")])
    monkeypatch.setattr(registry, "_connectors", [cached])
    monkeypatch.setattr(registry, "_ephemeral_connectors", {})
    monkeypatch.setattr(registry, "_ephemeral_leases", {})
    monkeypatch.setattr(registry, "_ephemeral_retired", set())
    # A prior leased turn returned this set: tracked, zero leases.
    registry._track_ephemeral([cached], lease=True)
    registry.close_ephemeral_connectors([cached])
    _strict_read_fails(monkeypatch)

    loaded = registry.get_chat_connectors(None, None)
    assert loaded == [cached]
    registry.close_ephemeral_connectors(loaded)
    registry.close_ephemeral_connectors(loaded)
    assert closed == []
    assert registry._connectors == [cached]


def test_delete_cleanup_check_failure_raises_instead_of_standing_down(
    monkeypatch: MonkeyPatch,
) -> None:
    """Unknown is not successor: a transient existence-check failure
    must raise so the caller can retry, never return a silent zero."""
    from contextlib import nullcontext

    import auto_ontology.dal.connections as dal
    from auto_ontology.dal import reset

    monkeypatch.setattr(reset, "hold_scope", lambda name: nullcontext())
    monkeypatch.setattr(
        reset, "hold_operator_reset", lambda name: nullcontext(), raising=False
    )

    def boom(name: str) -> bool:
        raise ConnectionError("vault unreachable")

    monkeypatch.setattr(dal, "connection_exists", boom)

    with pytest.raises(ConnectionError, match="vault unreachable"):
        reset.delete_all_data("catalog")


@pytest.mark.parametrize(
    "payload",
    [
        {"type": "postgres", "database": "catalog", "host": "h"},
        None,
        "sso",
        False,
        0,
        [],
        {},
    ],
)
def test_operator_reset_preserves_connection_identity(
    monkeypatch: MonkeyPatch, payload: Any
) -> None:
    """Operator reset wipes ingested data for a connected database
    but preserves its identity row payload (legacy copy here); the
    successor guard does not apply and the secret is untouched."""
    from contextlib import nullcontext
    from types import SimpleNamespace

    import auto_ontology.dal.connections as dal
    from auto_ontology.dal import reset

    monkeypatch.setattr(reset, "hold_scope", lambda name: nullcontext())
    monkeypatch.setattr(
        reset, "hold_operator_reset", lambda name: nullcontext(), raising=False
    )
    monkeypatch.setattr(
        reset,
        "store",
        lambda: SimpleNamespace(
            query_read=lambda stmt: [{"name": "catalog", "connection": payload}]
        ),
    )
    monkeypatch.setattr(reset, "write_transaction", lambda: nullcontext())
    monkeypatch.setattr(reset, "_delete_semantic_rows", lambda name: 1)
    monkeypatch.setattr(reset, "_delete_data_rows", lambda name: 1)
    monkeypatch.setattr(reset, "_delete_semantic_vectors", lambda name: 2)
    monkeypatch.setattr(reset, "_delete_data_vectors", lambda name, done=None: 3)
    monkeypatch.setattr(
        dal,
        "connection_exists",
        lambda name: (_ for _ in ()).throw(AssertionError("guard must not run")),
    )
    inserted: list[dict[str, Any]] = []
    monkeypatch.setattr(
        dal, "insert_connection", lambda **kwargs: inserted.append(kwargs)
    )

    result = reset.delete_all_data("catalog", mode=reset.ResetMode.OPERATOR_RESET)

    assert result.status == "deleted"
    assert result.data_rows == 3
    assert result.semantic_rows == 2
    assert len(inserted) == 1
    assert inserted[0]["database_name"] == "catalog"
    if payload is None:
        # Vault-backed: empty payload, identity row alone restored.
        assert inserted[0]["connection"] == ""
    else:
        # Every stored JSON value round-trips exactly, corrupt
        # falsey/string payloads included -- never laundered empty,
        # never handed to json.loads raw.
        assert json.loads(inserted[0]["connection"]) == payload


def test_concurrent_lease_release_invalidate_closes_exactly_once(
    monkeypatch: MonkeyPatch,
) -> None:
    """Lease counters under one lock: concurrent lease/release plus
    invalidation never closes under a holder and closes exactly once
    after the last release."""
    import threading
    from types import SimpleNamespace

    from auto_ontology.connectors import registry

    closed: list[str] = []
    connector = SimpleNamespace(
        database_name="catalog", close=lambda: closed.append("catalog")
    )
    monkeypatch.setattr(registry, "_connectors", [connector])
    monkeypatch.setattr(registry, "_connectors_meta", [("catalog", "other")])
    monkeypatch.setattr(registry, "_ephemeral_connectors", {})
    monkeypatch.setattr(registry, "_ephemeral_leases", {})
    monkeypatch.setattr(registry, "_ephemeral_retired", set())

    borrowers = 16
    tracked = threading.Barrier(borrowers + 1)
    release = threading.Event()

    def borrow() -> None:
        registry._track_ephemeral([connector], lease=True)
        tracked.wait(timeout=10)
        release.wait(timeout=10)
        registry.close_ephemeral_connectors([connector])

    threads = [threading.Thread(target=borrow) for _ in range(borrowers)]
    for thread in threads:
        thread.start()
    tracked.wait(timeout=10)
    registry.invalidate_connectors_cache()
    assert closed == []
    release.set()
    for thread in threads:
        thread.join(timeout=10)
    assert closed == ["catalog"]


def test_partial_load_does_not_publish_meta_over_installed_cache(
    monkeypatch: MonkeyPatch,
) -> None:
    """A partial load returns meta bound to its own set and leaves an
    installed cache's metadata untouched."""
    from types import SimpleNamespace

    import auto_ontology.dal.connections as dal
    from auto_ontology.connectors import registry

    healthy = {**_federated_connection(), "sso_federation": False, "password": "pat"}
    records = [
        dal.ConnectionRecord(name="catalog", connection=healthy),
        dal.ConnectionRecord(name="hr", connection=None, corrupt=True),
    ]
    monkeypatch.setattr(dal, "read_connection_records", lambda: records)
    monkeypatch.setattr(registry, "_connectors", None)
    monkeypatch.setattr(registry, "_connectors_meta", [("installed", "other")])
    monkeypatch.setattr(registry, "_ephemeral_connectors", {})

    def fake_create(connection_string: str, **kwargs: Any) -> Any:
        connector = SimpleNamespace(database_name="catalog")
        connector.close = lambda: None
        return connector

    monkeypatch.setattr(registry, "create_connector", fake_create)
    loaded, meta = registry._get_connectors_with_meta()
    assert [c.database_name for c in loaded] == ["catalog"]
    assert meta == [("catalog", "databricks")]
    assert registry._connectors_meta == [("installed", "other")]
    registry.close_ephemeral_connectors(loaded)


def test_matching_rows_uses_casefold_key(monkeypatch: MonkeyPatch) -> None:
    """Name matching is strip+casefold on both sides: ß/ss and tab
    padding match, which SQL lower(trim()) missed."""
    import auto_ontology.dal.connections as dal

    rows = [
        {"name": "straße", "connection": {"database": "straße"}},
        {"name": "\tdemo\t", "connection": None},
        {"name": "other", "connection": None},
    ]
    monkeypatch.setattr(dal, "_connection_rows", lambda: rows)
    assert [r["name"] for r in dal._matching_rows("STRASSE")] == ["straße"]
    assert [r["name"] for r in dal._matching_rows("demo")] == ["\tdemo\t"]
    monkeypatch.setattr(dal, "has_secret", lambda name: False)
    assert dal.connection_exists("STRASSE") is True
    # Falsey stored payload is a corrupt record, not an empty row.
    record = dal._record_from_row({"name": "x", "connection": False}, None, False)
    assert record.state is dal.ConnectionRecordState.CORRUPT
