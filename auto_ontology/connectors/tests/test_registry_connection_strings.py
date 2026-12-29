# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import logging
from unittest.mock import patch

import pytest
from pytest import MonkeyPatch

from auto_ontology.connectors.registry import (
    PostgresDatabase,
    create_connector,
    get_connectors,
    invalidate_connectors_cache,
    parse_connection_strings,
    redact_connection_string,
)


@pytest.mark.parametrize(
    "connection_string, expected",
    [
        (
            "postgresql://test-secret:test-secret@db.example/test",
            "postgresql://test-secret:***@db.example/test",
        ),
        (
            "postgresql://my-test-secret:test-secret@db.example/test",
            "postgresql://my-test-secret:***@db.example/test",
        ),
        (
            "postgresql://user:p%40ss%3Aword@[::1]:5432/test",
            "postgresql://user:***@[::1]:5432/test",
        ),
        ("postgresql://user@db.example/test", "postgresql://user@db.example/test"),
    ],
)
def test_redact_masks_the_password_segment(
    connection_string: str, expected: str
) -> None:
    assert redact_connection_string(connection_string) == expected


@pytest.mark.parametrize(
    "connection_string, secret",
    [
        ("snowflake://u@acct?private_key=PEMBODY&warehouse=WH", "PEMBODY"),
        ("snowflake://u@acct?private_key_passphrase=PHRASE", "PHRASE"),
        ("kyuubi://u@h:10000/db?truststore_password=TSPW", "TSPW"),
        ("trino://u@h/hive?access_token=TOK", "TOK"),
        ("postgresql://u@h/db?password=PW", "PW"),
    ],
)
def test_redact_masks_secrets_in_the_query_string(
    connection_string: str, secret: str
) -> None:
    redacted = redact_connection_string(connection_string)
    assert secret not in redacted
    assert "***" in redacted


def test_redact_keeps_non_secret_query_params() -> None:
    redacted = redact_connection_string(
        "snowflake://u:pw@acct?warehouse=WH&database=DB&private_key=K"
    )
    assert redacted == "snowflake://u:***@acct?warehouse=WH&database=DB&private_key=***"


def test_connector_failure_logs_the_redacted_password(
    caplog: pytest.LogCaptureFixture,
) -> None:
    connection_string = "postgresql://test-secret:test-secret@db.example/test"
    with patch.object(
        PostgresDatabase,
        "__init__",
        side_effect=RuntimeError("test connection failure"),
    ):
        with (
            caplog.at_level(logging.ERROR),
            pytest.raises(RuntimeError, match="test connection failure"),
        ):
            create_connector(connection_string)

    assert "postgresql://test-secret:***@db.example/test" in caplog.text
    assert connection_string not in caplog.text


def test_parse_connection_strings_accepts_commas_and_newlines() -> None:
    raw = """
        postgresql://localhost/first
        clickhouse://localhost/second,

        snowflake://account?database=third
    """

    assert parse_connection_strings(raw) == [
        "postgresql://localhost/first",
        "clickhouse://localhost/second",
        "snowflake://account?database=third",
    ]


class _FakeConnector:
    def __init__(self, database_name: str) -> None:
        self.database_name = database_name
        self.closed = False

    def close(self) -> None:
        self.closed = True


def _reset_registry(monkeypatch: pytest.MonkeyPatch) -> list:
    """Reset the cache and capture background retry jobs instead of running them."""
    from auto_ontology.connectors import registry

    jobs: list = []
    monkeypatch.setattr(registry, "_connectors", None)
    monkeypatch.setattr(registry, "_retired_connectors", [])
    monkeypatch.setattr(registry, "_catalog_unread", False)
    monkeypatch.setattr(registry, "_catalog_rejected_count", 0)
    monkeypatch.setattr(registry, "_rejected_specs", [])
    monkeypatch.setattr(registry, "_rejected_retry_after", 0.0)
    monkeypatch.setattr(registry, "_retry_in_progress", False)
    monkeypatch.setattr(registry, "_start_retry", jobs.append)
    monkeypatch.setattr("auto_ontology.dal.connections.list_connections", lambda: [])
    return jobs


def _drain(jobs: list) -> None:
    while jobs:
        jobs.pop(0)()


def _rejected(registry: object) -> int:
    return len(registry._rejected_specs)  # type: ignore[attr-defined]


def test_get_connectors_skips_a_misconfigured_connection(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """One bad connection must not block the unrelated good ones."""
    from auto_ontology.connectors import registry

    _reset_registry(monkeypatch)
    monkeypatch.setenv(
        "CONNECTION_STRINGS",
        "bogus://user:topsecret@db.example/bad?password=querysecret&token=tokensecret,"
        "clickhouse://ch.example.com:8443/good",
    )
    with caplog.at_level(logging.WARNING):
        connectors = registry.get_connectors()

    assert [connector.database_name for connector in connectors] == ["good"]
    assert _rejected(registry) == 1
    assert "Skipping misconfigured connection" in caplog.text
    assert "topsecret" not in caplog.text
    assert "querysecret" not in caplog.text
    assert "tokensecret" not in caplog.text


def test_get_connectors_retries_a_rejected_connection_until_it_heals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A recoverable rejection is not a permanent cached omission.

    The Oracle ssl_ca case: the CA file is temporarily unreadable, so
    construction raises ValueError, then the file is restored. The next
    load after the retry interval must pick the connection up without a
    restart or a cache invalidation, and must not rebuild the good one.
    """
    from auto_ontology.connectors import registry

    jobs = _reset_registry(monkeypatch)
    monkeypatch.setattr(registry, "_REJECTED_RETRY_INTERVAL_S", 0.0)
    monkeypatch.setenv(
        "CONNECTION_STRINGS",
        "oracle://u:p@db.example:2484/heals?protocol=tcps&ssl_ca=/no/ca.pem,"
        "clickhouse://ch.example.com:8443/good",
    )
    attempts: list[str] = []
    real_create = registry.create_connector

    def flaky_create(connection_string: str, **kwargs: object) -> object:
        attempts.append(connection_string)
        if "heals" in connection_string and attempts.count(connection_string) > 1:
            return _FakeConnector("heals")
        return real_create(connection_string, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(registry, "create_connector", flaky_create)

    first = registry.get_connectors()
    assert [connector.database_name for connector in first] == ["good"]
    assert _rejected(registry) == 1

    # The retry runs off the caller's path: this call is served from
    # cache and only schedules the rebuild.
    second = registry.get_connectors()
    assert [connector.database_name for connector in second] == ["good"]
    assert len(jobs) == 1
    _drain(jobs)

    third = registry.get_connectors()
    assert [connector.database_name for connector in third] == ["good", "heals"]
    assert _rejected(registry) == 0
    # The good connector was built once and served from cache on the retry.
    assert sum("good" in attempt for attempt in attempts) == 1


def test_get_connectors_all_rejected_is_not_cached_as_no_connections(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All-rejected stays distinguishable from nothing configured."""
    from auto_ontology.connectors import registry

    _reset_registry(monkeypatch)
    monkeypatch.setenv(
        "CONNECTION_STRINGS",
        "bogus://db.example/bad,clickhouse://ch.example.com:8443",
    )

    assert registry.get_connectors() == []
    assert _rejected(registry) == 2

    registry.invalidate_connectors_cache()
    assert _rejected(registry) == 0


def test_get_connectors_transient_failure_still_raises_uncached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only ValueError is isolated; an OSError keeps raising for retry."""
    from auto_ontology.connectors import registry

    _reset_registry(monkeypatch)
    monkeypatch.setenv("CONNECTION_STRINGS", "clickhouse://ch.example.com:8443/good")
    with patch.object(
        registry.ClickHouseDatabase,
        "__init__",
        side_effect=OSError("connection refused"),
    ):
        with pytest.raises(OSError, match="connection refused"):
            registry.get_connectors()
    assert registry._connectors is None
    assert _rejected(registry) == 0


def test_get_connectors_isolates_a_stored_connection_that_fails_to_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stored connection whose string cannot be built is rejected alone.

    It must not drop every stored connection, and it must not fall back
    to CONNECTION_STRINGS: the catalog is configured, it is just broken.
    """
    from auto_ontology.connectors import registry

    jobs = _reset_registry(monkeypatch)
    monkeypatch.setattr(registry, "_REJECTED_RETRY_INTERVAL_S", 0.0)
    monkeypatch.setenv(
        "CONNECTION_STRINGS", "clickhouse://env.example.com:8443/from_env"
    )
    monkeypatch.setattr(
        "auto_ontology.dal.connections.list_connections",
        lambda: [{"database": "bad"}, {"database": "good"}],
    )

    def build(connection: dict) -> str:
        if connection["database"] == "bad":
            raise ValueError("Connection is missing required field: 'host'")
        return "clickhouse://ch.example.com:8443/good"

    monkeypatch.setattr(registry, "build_connection_string", build)

    connectors = registry.get_connectors()
    assert [connector.database_name for connector in connectors] == ["good"]
    assert _rejected(registry) == 1

    # Building from the same stored dict cannot heal, so the retry does
    # not rebuild it; editing the connection invalidates the cache.
    # The interval is 0 and the retry time is reset, so this call really
    # reaches the retry path instead of being throttled away from it.
    monkeypatch.setattr(registry, "_rejected_retry_after", 0.0)
    builds: list[dict] = []
    real_build = build

    def counting_build(connection: dict) -> str:
        builds.append(connection)
        return real_build(connection)

    monkeypatch.setattr(registry, "build_connection_string", counting_build)
    assert [c.database_name for c in registry.get_connectors()] == ["good"]
    _drain(jobs)
    assert builds == []
    assert _rejected(registry) == 1


def test_get_connectors_retry_is_throttled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A permanently bad connection is not rebuilt on every call."""
    from auto_ontology.connectors import registry

    _reset_registry(monkeypatch)
    monkeypatch.setenv(
        "CONNECTION_STRINGS",
        "bogus://db.example/bad,clickhouse://ch.example.com:8443/good",
    )
    attempts: list[str] = []
    real_create = registry.create_connector

    def counting_create(connection_string: str, **kwargs: object) -> object:
        attempts.append(connection_string)
        return real_create(connection_string, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(registry, "create_connector", counting_create)

    registry.get_connectors()
    registry.get_connectors()
    registry.get_connectors()

    assert sum("bogus" in attempt for attempt in attempts) == 1
    assert _rejected(registry) == 1


def test_get_connectors_transient_error_during_retry_keeps_what_healed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A transient error mid-retry does not fail a call the cache can serve.

    The connection that healed before the error stays cached, the one
    that hit the transient error stays rejected, the caller still gets
    the cached connectors, and the next retry finishes the job exactly
    once.
    """
    from auto_ontology.connectors import registry

    jobs = _reset_registry(monkeypatch)
    monkeypatch.setattr(registry, "_REJECTED_RETRY_INTERVAL_S", 0.0)
    monkeypatch.setenv(
        "CONNECTION_STRINGS",
        "bogus://db.example/first,bogus://db.example/second,"
        "clickhouse://ch.example.com:8443/good",
    )
    attempts: dict[str, int] = {}

    def flaky_create(connection_string: str, **kwargs: object) -> object:
        attempts[connection_string] = attempts.get(connection_string, 0) + 1
        name = connection_string.rsplit("/", 1)[-1]
        if attempts[connection_string] == 1 and name in ("first", "second"):
            raise ValueError("misconfigured")
        if name == "second" and attempts[connection_string] == 2:
            raise OSError("connection refused")
        return _FakeConnector(name)

    monkeypatch.setattr(registry, "create_connector", flaky_create)

    assert [c.database_name for c in registry.get_connectors()] == ["good"]
    assert _rejected(registry) == 2

    served = registry.get_connectors()
    assert [c.database_name for c in served] == ["good"]
    _drain(jobs)
    assert _rejected(registry) == 1

    partial = registry.get_connectors()
    assert [c.database_name for c in partial] == ["good", "first"]
    _drain(jobs)

    healed = registry.get_connectors()
    assert [c.database_name for c in healed] == ["good", "first", "second"]
    assert _rejected(registry) == 0


def test_get_connectors_invalidate_during_retry_drops_the_stale_heal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A retry overtaken by an invalidation drops its results.

    The background job must not merge connectors for connections that
    may no longer exist, and must not do a first load for nobody; the
    next caller loads afresh from the edited settings.
    """
    from auto_ontology.connectors import registry

    jobs = _reset_registry(monkeypatch)
    monkeypatch.setattr(registry, "_REJECTED_RETRY_INTERVAL_S", 0.0)
    monkeypatch.setenv(
        "CONNECTION_STRINGS",
        "bogus://db.example/heals,clickhouse://ch.example.com:8443/good",
    )
    attempts: dict[str, int] = {}

    def create(connection_string: str, **kwargs: object) -> object:
        attempts[connection_string] = attempts.get(connection_string, 0) + 1
        name = connection_string.rsplit("/", 1)[-1]
        if name == "heals" and attempts[connection_string] == 1:
            raise ValueError("misconfigured")
        if name == "heals" and attempts[connection_string] == 2:
            # A connection edit lands while the retry is building.
            registry.invalidate_connectors_cache()
        return _FakeConnector(name)

    monkeypatch.setattr(registry, "create_connector", create)

    assert [c.database_name for c in registry.get_connectors()] == ["good"]
    connectors, rejected = registry.get_connectors_and_rejected_count()
    assert [c.database_name for c in connectors] == ["good"]
    assert rejected == 1
    _drain(jobs)
    assert registry._connectors is None
    connectors, rejected = registry.get_connectors_and_rejected_count()
    assert [c.database_name for c in connectors] == ["heals", "good"]
    assert rejected == 0


def test_get_connectors_retry_start_failure_still_serves_the_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the background retry cannot start, the caller still gets the cache.

    The in-progress flag must clear so a later call can schedule again,
    instead of the retry being wedged for the life of the process.
    """
    from auto_ontology.connectors import registry

    _reset_registry(monkeypatch)
    monkeypatch.setattr(registry, "_REJECTED_RETRY_INTERVAL_S", 0.0)
    monkeypatch.setenv(
        "CONNECTION_STRINGS",
        "bogus://db.example/bad,clickhouse://ch.example.com:8443/good",
    )
    assert [c.database_name for c in registry.get_connectors()] == ["good"]

    def cannot_start(job: object) -> None:
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(registry, "_start_retry", cannot_start)
    monkeypatch.setattr(registry, "_rejected_retry_after", 0.0)
    assert [c.database_name for c in registry.get_connectors()] == ["good"]
    assert registry._retry_in_progress is False

    jobs: list = []
    monkeypatch.setattr(registry, "_start_retry", jobs.append)
    monkeypatch.setattr(registry, "_rejected_retry_after", 0.0)
    assert [c.database_name for c in registry.get_connectors()] == ["good"]
    assert len(jobs) == 1


def test_connector_failure_never_logs_credentials_from_the_error_message(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A constructor error echoing the connection string must not log secrets.

    Snowflake's missing-account error used to embed the raw string, so
    the traceback logged by create_connector carried the password and
    private key, on the first load and on every rejected retry.
    """
    connection_string = (
        "snowflake://u:S3CRETPW@/?warehouse=WH&database=DB&private_key=PRIVKEYBLOB"
    )
    with caplog.at_level(logging.WARNING), pytest.raises(ValueError):
        create_connector(connection_string)
    assert "S3CRETPW" not in caplog.text
    assert "PRIVKEYBLOB" not in caplog.text
    assert connection_string not in caplog.text


def test_redact_connection_string_never_raises() -> None:
    """Redaction runs inside except blocks, so it must be total."""
    redacted = redact_connection_string("postgresql://u:pw@[::1/db")
    assert "pw" not in redacted


def test_get_connectors_isolates_an_unparseable_connection_string(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A malformed CONNECTION_STRINGS entry must not lose the healthy ones.

    The entry is rejected by the URL parser; the rejection warning
    used to re-parse it for redaction, raise again, and fail the
    whole cold load, closing the connectors already built.
    """
    from auto_ontology.connectors import registry

    _reset_registry(monkeypatch)
    monkeypatch.setenv(
        "CONNECTION_STRINGS",
        "postgresql://u:pw@[::1/db,clickhouse://ch.example.com:8443/good",
    )
    connectors, rejected = registry.get_connectors_and_rejected_count()
    assert [c.database_name for c in connectors] == ["good"]
    assert rejected == 1


def test_retry_stops_before_building_specs_after_an_invalidation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An obsolete retry must not connect to the former endpoint.

    If Settings change while a retry is building one rejected
    connection, the specs still queued belong to the old settings
    and must not be attempted at all.
    """
    from auto_ontology.connectors import registry

    jobs = _reset_registry(monkeypatch)
    monkeypatch.setattr(registry, "_REJECTED_RETRY_INTERVAL_S", 0.0)
    monkeypatch.setenv(
        "CONNECTION_STRINGS",
        "bogus://db.example/first,bogus://db.example/second,"
        "clickhouse://ch.example.com:8443/good",
    )
    attempts: dict[str, int] = {}

    def create(connection_string: str, **kwargs: object) -> object:
        attempts[connection_string] = attempts.get(connection_string, 0) + 1
        name = connection_string.rsplit("/", 1)[-1]
        if name in ("first", "second") and attempts[connection_string] == 1:
            raise ValueError("misconfigured")
        if name == "first":
            registry.invalidate_connectors_cache()
        return _FakeConnector(name)

    monkeypatch.setattr(registry, "create_connector", create)
    assert [c.database_name for c in registry.get_connectors()] == ["good"]
    registry.get_connectors()
    _drain(jobs)
    assert attempts["bogus://db.example/second"] == 1


def test_retry_throttle_runs_from_batch_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Successive attempts of one rejected connection stay an interval apart.

    The deadline used to be set when the batch was scheduled, so a
    spec attempted late in a slow batch could be retried almost
    immediately by the next batch.
    """
    from auto_ontology.connectors import registry

    jobs = _reset_registry(monkeypatch)
    clock = [1000.0]
    monkeypatch.setattr(registry.time, "monotonic", lambda: clock[0])
    monkeypatch.setenv(
        "CONNECTION_STRINGS",
        "bogus://db.example/bad,clickhouse://ch.example.com:8443/good",
    )

    def slow_create(connection_string: str, **kwargs: object) -> object:
        if "bad" in connection_string:
            clock[0] += 50.0  # the attempt itself takes most of the interval
            raise ValueError("misconfigured")
        return _FakeConnector("good")

    monkeypatch.setattr(registry, "create_connector", slow_create)
    assert [c.database_name for c in registry.get_connectors()] == ["good"]
    # Cold load attempted at t=1000..1050; retry due at 1110.
    clock[0] = 1110.0
    registry.get_connectors()
    assert len(jobs) == 1
    _drain(jobs)  # attempt runs 1110..1160, still rejected
    clock[0] = 1171.0  # 11s after completion, 61s after scheduling
    registry.get_connectors()
    assert jobs == []
    clock[0] = 1221.0  # 61s after completion
    registry.get_connectors()
    assert len(jobs) == 1


def test_obsolete_retry_closes_healed_connectors_outside_the_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Discarding a stale heal must not block readers of the cache."""
    import threading

    from auto_ontology.connectors import registry

    jobs = _reset_registry(monkeypatch)
    monkeypatch.setattr(registry, "_REJECTED_RETRY_INTERVAL_S", 0.0)
    monkeypatch.setenv(
        "CONNECTION_STRINGS",
        "bogus://db.example/heals,clickhouse://ch.example.com:8443/good",
    )
    lock_was_free: list[bool] = []

    class _ClosingConnector(_FakeConnector):
        def close(self) -> None:
            acquired: list[bool] = []

            def probe() -> None:
                got = registry._connectors_lock.acquire(timeout=2)
                acquired.append(got)
                if got:
                    registry._connectors_lock.release()

            thread = threading.Thread(target=probe)
            thread.start()
            thread.join()
            lock_was_free.append(acquired == [True])

    attempts: dict[str, int] = {}

    def create(connection_string: str, **kwargs: object) -> object:
        attempts[connection_string] = attempts.get(connection_string, 0) + 1
        name = connection_string.rsplit("/", 1)[-1]
        if name == "heals" and attempts[connection_string] == 1:
            raise ValueError("misconfigured")
        if name == "heals":
            registry.invalidate_connectors_cache()
            return _ClosingConnector(name)
        return _FakeConnector(name)

    monkeypatch.setattr(registry, "create_connector", create)
    assert [c.database_name for c in registry.get_connectors()] == ["good"]
    registry.get_connectors()
    _drain(jobs)
    assert lock_was_free == [True]


def test_parse_connection_strings_keeps_comma_separated_schemas_inside_uri() -> None:
    raw = (
        "postgresql://user:pass@localhost:5432/pagila?schemas=public,analytics,"
        "clickhouse://localhost/second"
    )

    assert parse_connection_strings(raw) == [
        "postgresql://user:pass@localhost:5432/pagila?schemas=public,analytics",
        "clickhouse://localhost/second",
    ]


def test_get_connectors_loads_multi_schema_postgres_from_env(
    monkeypatch: MonkeyPatch,
) -> None:
    class _FakePool:
        check_connection = staticmethod(lambda conn: None)

        def __init__(self, dsn: str, **kwargs: object) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr("auto_ontology.connectors.postgres.ConnectionPool", _FakePool)
    monkeypatch.setattr(
        PostgresDatabase,
        "execute",
        lambda self, sql, parameters=None, **kw: __import__("pandas").DataFrame(
            [["pagila"]]
        ),
    )
    monkeypatch.setattr("auto_ontology.dal.connections.list_connections", lambda: [])
    monkeypatch.setenv(
        "CONNECTION_STRINGS",
        "postgresql://user:pass@localhost:5432/pagila?schemas=public,analytics",
    )
    invalidate_connectors_cache()
    try:
        connectors = get_connectors()
        assert len(connectors) == 1
        assert isinstance(connectors[0], PostgresDatabase)
        assert connectors[0]._schemas == ["public", "analytics"]
    finally:
        invalidate_connectors_cache()


def _catalog_outage(monkeypatch: MonkeyPatch, env: str) -> tuple[list, dict]:
    """Catalog read fails; env serves. Returns (retry jobs, mutable state)."""
    from auto_ontology.connectors import registry

    jobs = _reset_registry(monkeypatch)
    monkeypatch.setattr(registry, "_REJECTED_RETRY_INTERVAL_S", 0.0)
    monkeypatch.setenv("CONNECTION_STRINGS", env)
    state: dict = {
        "catalog": None,
        "reads": 0,
        "heal_bad": False,
        "catalog_build_fails": False,
        "fail_good": False,
        "invalidate_on_catalog_build": False,
        "created": [],
        "attempts": [],
    }

    def list_connections() -> list:
        state["reads"] += 1
        if state["catalog"] is None:
            raise RuntimeError("catalog unavailable")
        return state["catalog"]

    monkeypatch.setattr(
        "auto_ontology.dal.connections.list_connections", list_connections
    )
    monkeypatch.setattr(
        registry,
        "build_connection_string",
        lambda connection: f"clickhouse://ch.example.com:8443/{connection['database']}",
    )

    def create(connection_string: str, **kwargs: object) -> _FakeConnector:
        name = connection_string.rsplit("/", 1)[-1]
        state["attempts"].append(name)
        if name == "bad" and not state["heal_bad"]:
            raise ValueError("misconfigured")
        if name == "good" and state["fail_good"]:
            raise ValueError("misconfigured")
        if name == "catalogbad" and not state.get("heal_catalogbad"):
            raise ValueError("misconfigured")
        if name == "catalog" and state["catalog_build_fails"]:
            raise OSError("catalog connector unreachable")
        if name == "catalog" and state["invalidate_on_catalog_build"]:
            registry.invalidate_connectors_cache()
        connector = _FakeConnector(name)
        state["created"].append(connector)
        return connector

    monkeypatch.setattr(registry, "create_connector", create)
    return jobs, state


def test_catalog_outage_fallback_recovers_to_the_catalog(
    monkeypatch: MonkeyPatch,
) -> None:
    """A partial env fallback must not pin the process after recovery.

    The catalog read fails, one env entry loads and one is rejected.
    Healthy env entries serve during the outage, but once the catalog
    is readable again a later call must reload from it instead of
    retrying only the rejected env entry forever.
    """
    from auto_ontology.connectors import registry

    jobs, state = _catalog_outage(
        monkeypatch,
        "bogus://db.example/bad,clickhouse://ch.example.com:8443/good",
    )
    connectors, rejected = registry.get_connectors_and_rejected_count()
    assert [c.database_name for c in connectors] == ["good"]
    assert rejected == 1

    state["catalog"] = [{"database": "catalog"}]
    # Served from the fallback cache; the probe runs in the background.
    connectors, _ = registry.get_connectors_and_rejected_count()
    assert [c.database_name for c in connectors] == ["good"]
    _drain(jobs)

    connectors, rejected = registry.get_connectors_and_rejected_count()
    assert [c.database_name for c in connectors] == ["catalog"]
    assert rejected == 0


def test_catalog_outage_all_rejected_recovers_to_the_catalog(
    monkeypatch: MonkeyPatch,
) -> None:
    """All env entries rejected during an outage is not a pinned cache."""
    from auto_ontology.connectors import registry

    jobs, state = _catalog_outage(monkeypatch, "bogus://db.example/bad")
    connectors, rejected = registry.get_connectors_and_rejected_count()
    assert connectors == []
    assert rejected == 1

    state["catalog"] = [{"database": "catalog"}]
    registry.get_connectors()
    _drain(jobs)

    connectors, rejected = registry.get_connectors_and_rejected_count()
    assert [c.database_name for c in connectors] == ["catalog"]
    assert rejected == 0


def test_catalog_outage_healthy_env_recovers_to_the_catalog(
    monkeypatch: MonkeyPatch,
) -> None:
    """Even a fully healthy env fallback is provisional, not pinned."""
    from auto_ontology.connectors import registry

    jobs, state = _catalog_outage(monkeypatch, "clickhouse://ch.example.com:8443/good")
    assert [c.database_name for c in registry.get_connectors()] == ["good"]

    state["catalog"] = [{"database": "catalog"}]
    registry.get_connectors()
    _drain(jobs)

    assert [c.database_name for c in registry.get_connectors()] == ["catalog"]


def test_catalog_probe_continues_after_rejected_env_entry_heals(
    monkeypatch: MonkeyPatch,
) -> None:
    """Healing the env entry does not end catalog recovery.

    While the catalog is still down the rejected entry heals and joins
    the fallback. The fallback stays provisional, so a later recovery
    still reloads from the catalog; and once the catalog reads empty,
    the env fallback is a normal load and probing stops.
    """
    from auto_ontology.connectors import registry

    jobs, state = _catalog_outage(
        monkeypatch,
        "bogus://db.example/bad,clickhouse://ch.example.com:8443/good",
    )
    assert [c.database_name for c in registry.get_connectors()] == ["good"]

    state["heal_bad"] = True
    registry.get_connectors()
    _drain(jobs)
    assert [c.database_name for c in registry.get_connectors()] == ["good", "bad"]
    _drain(jobs)

    state["catalog"] = []
    registry.get_connectors()
    _drain(jobs)
    # Catalog readable and empty: the env fallback already is that
    # load, so it is kept in place (healed entries stay appended)
    # rather than rebuilt, and probing stops.
    connectors, rejected = registry.get_connectors_and_rejected_count()
    assert [c.database_name for c in connectors] == ["good", "bad"]
    assert rejected == 0
    reads = state["reads"]
    registry.get_connectors()
    _drain(jobs)
    assert state["reads"] == reads


def test_catalog_recovery_build_failure_keeps_the_fallback(
    monkeypatch: MonkeyPatch,
) -> None:
    """A readable catalog whose connector fails must not drop the fallback.

    Recovery builds the replacement first; only a successful build
    replaces the healthy env fallback. A transient build failure
    keeps serving it and probes again next interval.
    """
    from auto_ontology.connectors import registry

    jobs, state = _catalog_outage(monkeypatch, "clickhouse://ch.example.com:8443/good")
    assert [c.database_name for c in registry.get_connectors()] == ["good"]

    state["catalog"] = [{"database": "catalog"}]
    state["catalog_build_fails"] = True
    registry.get_connectors()
    _drain(jobs)
    # Still the healthy fallback, not a raising empty cache, and
    # still provisional so probing continues.
    assert registry._catalog_unread is True
    # The unreachable catalog connection counts as unloaded, so the
    # fallback is not treated as the only configured database.
    connectors, rejected = registry.get_connectors_and_rejected_count()
    assert [c.database_name for c in connectors] == ["good"]
    assert rejected == 1
    _drain(jobs)

    state["catalog_build_fails"] = False
    registry.get_connectors()
    _drain(jobs)
    assert [c.database_name for c in registry.get_connectors()] == ["catalog"]


def test_catalog_recovery_all_rejected_keeps_the_fallback(
    monkeypatch: MonkeyPatch,
) -> None:
    """A readable catalog with no usable connector keeps the fallback.

    Every stored connection failing to build is a successful read with
    an empty replacement, not a reason to withdraw a healthy env set.
    The cache stays provisional, so once the stored connection heals
    the next probe swaps it in.
    """
    from auto_ontology.connectors import registry

    jobs, state = _catalog_outage(monkeypatch, "clickhouse://ch.example.com:8443/good")
    assert [c.database_name for c in registry.get_connectors()] == ["good"]

    state["catalog"] = [{"database": "bad"}]
    registry.get_connectors()
    _drain(jobs)
    assert registry._catalog_unread is True
    # The rejected catalog connection still counts as unloaded, so
    # list-only consumers do not treat the fallback as the only
    # configured database.
    connectors, rejected = registry.get_connectors_and_rejected_count()
    assert [c.database_name for c in connectors] == ["good"]
    assert rejected == 1
    _drain(jobs)

    state["heal_bad"] = True
    registry.get_connectors()
    _drain(jobs)
    assert [c.database_name for c in registry.get_connectors()] == ["bad"]


def test_env_rejected_entry_retries_while_catalog_unusable(
    monkeypatch: MonkeyPatch,
) -> None:
    """A retained fallback still retries its rejected env entries.

    The catalog reads but its only connection is rejected, so the
    env fallback stays. That must not starve the rejected env
    entry: fixing its cause joins it to the fallback on the next
    probe, and the catalog rejection keeps counting as unloaded.
    """
    from auto_ontology.connectors import registry

    jobs, state = _catalog_outage(
        monkeypatch,
        "bogus://db.example/bad,clickhouse://ch.example.com:8443/good",
    )
    connectors, rejected = registry.get_connectors_and_rejected_count()
    assert [c.database_name for c in connectors] == ["good"]
    assert rejected == 1

    state["catalog"] = [{"database": "catalogbad"}]
    registry.get_connectors()
    _drain(jobs)
    connectors, rejected = registry.get_connectors_and_rejected_count()
    assert [c.database_name for c in connectors] == ["good"]
    assert rejected == 2
    _drain(jobs)

    state["heal_bad"] = True
    registry.get_connectors()
    _drain(jobs)
    connectors, rejected = registry.get_connectors_and_rejected_count()
    assert [c.database_name for c in connectors] == ["good", "bad"]
    assert rejected == 1


def test_recovered_federated_connector_carries_its_requirement(
    monkeypatch: MonkeyPatch,
) -> None:
    """The federation requirement travels with the connector object.

    A catalog connection that authenticates as the signed-in user is
    built with its stored credential in the shared cache. Tagging it at
    build time lets the chat worker refuse that snapshot even when the
    router admitted the request tokenless from a stale check.
    """
    from auto_ontology.connectors import registry

    jobs, state = _catalog_outage(monkeypatch, "clickhouse://ch.example.com:8443/good")
    fallback = registry.get_connectors()
    assert [c.requires_sso_federation for c in fallback] == [False]

    state["catalog"] = [{"database": "catalog", "sso_federation": True}]
    registry.get_connectors()
    _drain(jobs)

    recovered = registry.get_connectors()
    assert [c.database_name for c in recovered] == ["catalog"]
    assert [c.requires_sso_federation for c in recovered] == [True]


def test_empty_catalog_probe_retries_each_env_entry_once(
    monkeypatch: MonkeyPatch,
) -> None:
    """A readable empty catalog does not rebuild the env fallback.

    The fallback already is the env load an empty catalog selects, so
    the probe only ends the provisional state and retries the rejected
    env entries once. Rebuilding them as a "replacement" attempted the
    rejected entry twice in one probe and counted the env rejections
    again as catalog rejections.
    """
    from auto_ontology.connectors import registry

    jobs, state = _catalog_outage(
        monkeypatch,
        "bogus://db.example/bad,clickhouse://ch.example.com:8443/good",
    )
    held, rejected = registry.get_connectors_and_rejected_count()
    assert [c.database_name for c in held] == ["good"]
    assert rejected == 1

    state["catalog"] = []
    state["fail_good"] = True
    state["attempts"] = []
    registry.get_connectors()
    _drain(jobs)

    assert state["attempts"] == ["bad"]
    assert registry._catalog_unread is False
    connectors, rejected = registry.get_connectors_and_rejected_count()
    assert connectors == held
    assert rejected == 1
    _drain(jobs)
    reads = state["reads"]
    registry.get_connectors()
    _drain(jobs)
    assert state["reads"] == reads


def test_catalog_recovery_stops_building_after_invalidation(
    monkeypatch: MonkeyPatch,
) -> None:
    """Entries not yet started are not built from stale settings.

    Settings invalidates the cache while the first catalog entry is
    building. The remaining captured entries carry the former
    endpoint and credential, so the builder must not start them;
    only the attempt already in progress finishes, unpublished.
    """
    from auto_ontology.connectors import registry

    jobs, state = _catalog_outage(monkeypatch, "clickhouse://ch.example.com:8443/good")
    assert [c.database_name for c in registry.get_connectors()] == ["good"]

    state["catalog"] = [{"database": "catalog"}, {"database": "second"}]
    state["invalidate_on_catalog_build"] = True
    registry.get_connectors()
    _drain(jobs)

    created = [c.database_name for c in state["created"]]
    assert "second" not in created
    replacement = state["created"][-1]
    assert replacement.database_name == "catalog"
    assert replacement.closed is True


def test_catalog_recovery_does_not_close_a_held_fallback(
    monkeypatch: MonkeyPatch,
) -> None:
    """Connectors a caller already holds stay usable across recovery.

    The superseded fallback is retired, not closed under its holders;
    it closes when the cache is invalidated.
    """
    from auto_ontology.connectors import registry

    jobs, state = _catalog_outage(monkeypatch, "clickhouse://ch.example.com:8443/good")
    held = registry.get_connectors()
    assert [c.database_name for c in held] == ["good"]

    state["catalog"] = [{"database": "catalog"}]
    registry.get_connectors()
    _drain(jobs)
    assert [c.database_name for c in registry.get_connectors()] == ["catalog"]
    assert held[0].closed is False

    registry.invalidate_connectors_cache()
    assert held[0].closed is True


def test_catalog_recovery_losing_to_invalidation_closes_the_replacement(
    monkeypatch: MonkeyPatch,
) -> None:
    """A replacement built across an invalidation is never published.

    Nobody holds it, so it closes at once and the next caller does a
    fresh catalog-first load.
    """
    from auto_ontology.connectors import registry

    jobs, state = _catalog_outage(monkeypatch, "clickhouse://ch.example.com:8443/good")
    assert [c.database_name for c in registry.get_connectors()] == ["good"]

    state["catalog"] = [{"database": "catalog"}]
    state["invalidate_on_catalog_build"] = True
    registry.get_connectors()
    _drain(jobs)

    state["invalidate_on_catalog_build"] = False
    replacement = state["created"][-1]
    assert replacement.database_name == "catalog"
    assert replacement.closed is True
    assert [c.database_name for c in registry.get_connectors()] == ["catalog"]
