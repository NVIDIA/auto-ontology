# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from unittest.mock import patch

import pytest

from auto_ontology.dal.connections import ConnectionRecord
from auto_ontology.server.connections import service
from auto_ontology.server.connections.router import _serialize_connection


def _snowflake_connection() -> dict[str, object]:
    return {
        "type": "snowflake",
        "account": "account",
        "warehouse": "warehouse",
        "user": "user",
        "password": "secret",
        "database": "database",
        "schemas": ["GPU_FLEET"],
    }


def _fabric_connection() -> dict[str, object]:
    return {
        "type": "fabric",
        "host": "abc.datawarehouse.fabric.microsoft.com",
        "tenant_id": "tenant-id",
        "user": "client-id",
        "password": "secret",
        "database": "database",
    }


def _kyuubi_connection() -> dict[str, object]:
    return {
        "type": "kyuubi",
        "host": "hive.example.com",
        "port": "10000",
        "user": "user",
        "database": "database",
        "truststore": "/etc/ssl/ca.jks",
        "truststore_password": "secret",
    }


def test_create_connection_persists_connection_without_vault() -> None:
    connection = _snowflake_connection()

    with (
        patch.object(service, "_database_already_connected", return_value=False),
        patch.object(service, "is_vault_configured", return_value=False),
        patch.object(service, "insert_connection") as insert_connection,
        patch.object(service, "invalidate_connectors_cache"),
        patch.object(service, "refresh_chat_workers"),
        patch.object(service, "trigger_ingest") as trigger_ingest,
    ):
        service.create_connection(connection=connection)

    stored = json.loads(insert_connection.call_args.kwargs["connection"])
    assert stored["password"] == "secret"
    assert stored["schemas"] == ["GPU_FLEET"]
    trigger_ingest.assert_called_once_with(connection)


def test_public_connection_payload_redacts_credentials() -> None:
    serialized = _serialize_connection(
        {
            **_snowflake_connection(),
            "password_env": "SNOWFLAKE_PASSWORD",
        }
    )

    assert serialized["database_name"] == "database"
    assert "password" not in serialized["connection"]
    assert "password_env" not in serialized["connection"]


def test_public_connection_payload_redacts_the_private_key() -> None:
    serialized = _serialize_connection(
        {
            **_snowflake_connection(),
            "private_key": "-----BEGIN PRIVATE KEY-----\nsecret\n",
            "private_key_passphrase": "phrase",
        }
    )

    assert "private_key" not in serialized["connection"]
    assert "private_key_passphrase" not in serialized["connection"]
    assert "BEGIN PRIVATE KEY" not in json.dumps(serialized)


def test_public_connection_payload_redacts_the_truststore_password() -> None:
    """Kyuubi's truststore password unlocks the keystore, so it is a credential
    like any other -- only the truststore path itself is safe to show."""
    serialized = _serialize_connection(_kyuubi_connection())

    assert "truststore_password" not in serialized["connection"]
    assert serialized["connection"]["truststore"] == "/etc/ssl/ca.jks"


def test_public_connection_payload_redacts_the_bigquery_key() -> None:
    serialized = _serialize_connection(
        {
            "type": "bigquery",
            "database": "my-project",
            "credentials_json": '{"type": "service_account", "private_key": "x"}',
            "location": "US",
        }
    )

    assert "credentials_json" not in serialized["connection"]
    assert "service_account" not in json.dumps(serialized)
    assert serialized["connection"]["location"] == "US"


class _StubConnector:
    def __init__(self, schemas: list[str]) -> None:
        self._schemas = schemas
        self.closed = False

    def get_schemas(self) -> list[str]:
        return self._schemas

    def close(self) -> None:
        self.closed = True


def _databricks_connection(**extra: object) -> dict[str, object]:
    return {
        "type": "databricks",
        "host": "example.databricks.com",
        "http_path": "/sql/1.0/warehouses/w",
        "password": "secret",
        "database": "main",
        **extra,
    }


def test_test_connection_accepts_a_schema_that_exists() -> None:
    connector = _StubConnector(["Sales", "marketing"])

    with (
        patch.object(service, "_database_already_connected", return_value=False),
        patch.object(service, "create_connector", return_value=connector),
    ):
        # Case-insensitive: Databricks reports its own casing.
        schemas = service.test_connection(_databricks_connection(schema="sales"))

    assert schemas == ["Sales", "marketing"]
    assert connector.closed


def test_test_connection_enumerates_postgres_schemas() -> None:
    connector = _StubConnector(["analytics", "public"])
    postgres_connection = {
        "type": "postgresql",
        "host": "localhost",
        "port": "5432",
        "user": "postgres",
        "password": "secret",
        "database": "pagila",
    }

    with (
        patch.object(service, "_database_already_connected", return_value=False),
        patch.object(
            service, "create_connector", return_value=connector
        ) as create_connector,
    ):
        schemas = service.test_connection(postgres_connection)

    create_connector.assert_called_once_with(
        "postgresql://postgres:secret@localhost:5432/pagila"
    )
    assert schemas == ["analytics", "public"]
    assert connector.closed


def test_test_connection_rejects_a_schema_that_does_not_exist() -> None:
    """The UI skips schema selection once a schema is named, so a typo has to fail
    here — otherwise it surfaces later as an ingest that silently finds nothing."""
    connector = _StubConnector(["sales"])

    with (
        patch.object(service, "_database_already_connected", return_value=False),
        patch.object(service, "create_connector", return_value=connector),
    ):
        try:
            service.test_connection(_databricks_connection(schema="typo_schema"))
        except ValueError as exc:
            assert "typo_schema" in str(exc)
        else:
            raise AssertionError("expected a ValueError for the missing schema")

    assert connector.closed


def test_test_connection_allows_the_connection_an_edit_replaces() -> None:
    """Without `replacing`, re-testing an existing connection fails the duplicate
    check — an edit could never be validated before saving."""
    connector = _StubConnector(["sales"])
    stored = _databricks_connection()

    with (
        patch.object(service, "_stored_connection", return_value=stored),
        patch.object(service, "create_connector", return_value=connector),
    ):
        schemas = service.test_connection(
            _databricks_connection(password=""), replacing="main"
        )

    assert schemas == ["sales"]


def test_test_connection_rejects_renaming_the_database_it_replaces() -> None:
    with patch.object(
        service, "_stored_connection", return_value=_databricks_connection()
    ):
        try:
            service.test_connection(
                _databricks_connection(database="other"), replacing="main"
            )
        except ValueError as exc:
            assert "cannot be changed" in str(exc)
        else:
            raise AssertionError("expected a ValueError for the renamed database")


def test_update_connection_keeps_the_stored_secret_when_left_blank() -> None:
    """The UI never receives credentials, so it cannot send them back; a blank
    field means "unchanged" rather than "clear it"."""
    stored = _snowflake_connection()

    with (
        patch.object(service, "_stored_connection", return_value=stored),
        patch.object(service, "is_vault_configured", return_value=False),
        patch.object(service, "insert_connection") as insert_connection,
        patch.object(service, "_refresh_connection_caches"),
        patch.object(service, "trigger_ingest") as trigger_ingest,
    ):
        service.update_connection(
            database_name="database",
            connection={
                **_snowflake_connection(),
                "password": "",
                "warehouse": "warehouse",
            },
        )

    updated = json.loads(insert_connection.call_args.kwargs["connection"])
    assert updated["password"] == "secret"
    # The schema allowlist is untouched, so the ingested graph is still correct.
    trigger_ingest.assert_not_called()


def test_update_connection_keeps_the_stored_truststore_password() -> None:
    """Redacted on the way out like every other credential, so the edit form has
    none to send back and a blank field must not wipe it."""
    with (
        patch.object(service, "_stored_connection", return_value=_kyuubi_connection()),
        patch.object(service, "is_vault_configured", return_value=False),
        patch.object(service, "insert_connection") as insert_connection,
        patch.object(service, "_refresh_connection_caches"),
        patch.object(service, "trigger_ingest"),
    ):
        service.update_connection(
            database_name="database",
            connection={
                **_kyuubi_connection(),
                "truststore_password": "",
            },
        )

    updated = json.loads(insert_connection.call_args.kwargs["connection"])
    assert updated["truststore_password"] == "secret"


@pytest.mark.parametrize(
    ("stored", "secret", "changes"),
    [
        (_snowflake_connection, "password", {"account": "attacker"}),
        (_fabric_connection, "password", {"host": "attacker.example.com"}),
        (_fabric_connection, "password", {"tenant_id": "other-tenant"}),
        (_kyuubi_connection, "truststore_password", {"host": "attacker.example.com"}),
        (_kyuubi_connection, "truststore_password", {"port": "10001"}),
        (_kyuubi_connection, "truststore_password", {"truststore": "/tmp/own.jks"}),
        (_databricks_connection, "password", {"host": "attacker.databricks.com"}),
        (_databricks_connection, "password", {"http_path": "/sql/1.0/other"}),
        # A setting no one thought of: anything outside the identity and scope
        # fields counts as a possible destination.
        (_snowflake_connection, "password", {"warehouse": "other"}),
        # The user too: a stored password is not tried for another account.
        (_snowflake_connection, "password", {"user": "other"}),
        (_kyuubi_connection, "truststore_password", {"user": "other"}),
        (_databricks_connection, "password", {"token_url": "https://attacker.example"}),
        # Case matters: paths and some hosts are case-sensitive.
        (_databricks_connection, "password", {"http_path": "/SQL/1.0/warehouses/W"}),
    ],
)
@pytest.mark.parametrize("operation", ["test_replacing", "update"])
def test_stored_secret_is_not_sent_to_a_changed_destination(
    stored: object, secret: str, changes: dict[str, object], operation: str
) -> None:
    """A blank credential is "unchanged" only while the connection still points at
    the server it was saved for. Otherwise a caller could name its own host, leave
    the secret blank and read it off the wire, nothing persisted."""
    stored_connection = stored()  # type: ignore[operator]
    incoming = {**stored_connection, **changes, secret: ""}
    # A database name unchanged and no type change: only the destination moves.
    with (
        patch.object(service, "_stored_connection", return_value=stored_connection),
        patch.object(service, "is_vault_configured", return_value=False),
        patch.object(service, "create_connector") as create_connector,
        patch.object(service, "insert_connection") as insert_connection,
    ):
        with pytest.raises(ValueError, match="is not reused"):
            if operation == "test_replacing":
                service.test_connection(
                    incoming, replacing=str(stored_connection["database"])
                )
            else:
                service.update_connection(
                    database_name=str(stored_connection["database"]),
                    connection=incoming,
                )
    create_connector.assert_not_called()
    insert_connection.assert_not_called()


def _clickhouse_connection(**changes: object) -> dict[str, object]:
    return {
        "type": "clickhouse",
        "host": "ch.example.com",
        "user": "ro",
        "password": "secret",
        "database": "d",
        **changes,
    }


def _postgres_connection(**changes: object) -> dict[str, object]:
    return {
        "type": "postgresql",
        "host": "db.example.com",
        "user": "svc",
        "password": "secret",
        "database": "sales",
        **changes,
    }


@pytest.mark.parametrize(
    ("stored", "incoming"),
    [
        # A port left out is the connector's default.
        (_postgres_connection(), _postgres_connection(port="5432")),
        (_postgres_connection(port="5432"), _postgres_connection()),
        # Booleans the form always sends but an older row may lack.
        (
            _fabric_connection(),
            {
                **_fabric_connection(),
                "token_auth": "true",
                "include_query_history": False,
            },
        ),
        (
            {**_fabric_connection(), "token_auth": "TRUE"},
            {**_fabric_connection(), "token_auth": True},
        ),
        # BigQuery chooses what is read, not who receives the key.
        (
            {"type": "bigquery", "database": "p", "credentials_json": "{}"},
            {
                "type": "bigquery",
                "database": "p",
                "project": "p",
                "datasets": ["new"],
                "location": "EU",
                "auth_mode": "service_account",
            },
        ),
        # HeavyDB's protocol left out is "binary".
        (
            {
                "type": "heavydb",
                "host": "h",
                "user": "u",
                "password": "secret",
                "database": "d",
            },
            {
                "type": "heavydb",
                "host": "h",
                "user": "u",
                "password": "",
                "database": "d",
                "protocol": "binary",
            },
        ),
        # Flags the connectors read as on or off in more than one spelling.
        (
            {**_fabric_connection(), "token_auth": "1"},
            {**_fabric_connection(), "token_auth": "true"},
        ),
        (
            {**_fabric_connection(), "include_query_history": "yes"},
            {**_fabric_connection(), "include_query_history": "1"},
        ),
        # A pasted URL is the host to the connectors that take one.
        (
            _databricks_connection(host="https://example.databricks.com/"),
            _databricks_connection(host="example.databricks.com"),
        ),
        (_postgres_connection(host="db.example.com/"), _postgres_connection()),
        (
            _clickhouse_connection(host="ch.example.com:9440"),
            _clickhouse_connection(host="ch.example.com:9440"),
        ),
    ],
)
def test_stored_secret_is_reused_when_only_defaults_or_scope_differ(
    stored: dict[str, object], incoming: dict[str, object]
) -> None:
    secret = "password" if "password" in stored else "credentials_json"
    merged = service._with_stored_secrets({**incoming, secret: ""}, stored)
    assert merged[secret] == stored[secret]


@pytest.mark.parametrize(
    ("stored", "changes"),
    [
        (_postgres_connection(), {"port": "5433"}),
        # A setting the request clears is not "unchanged": the connector fills in
        # a default, which can be another account or a weaker transport.
        (
            {**_clickhouse_connection(), "protocol": "https"},
            {"protocol": ""},
        ),
        (_clickhouse_connection(), {"user": ""}),
        (_postgres_connection(ssl_verify="false"), {"ssl_verify": ""}),
        # A host that pastes its own port is not the connector's default port.
        (_clickhouse_connection(host="ch.example.com:9440"), {"port": "8123"}),
        (_postgres_connection(port="5432"), {"port": "5433"}),
        ({**_fabric_connection(), "token_auth": "true"}, {"token_auth": "false"}),
        (_fabric_connection(), {"include_query_history": "true"}),
        (_databricks_connection(), {"host": "https://other.databricks.com/"}),
        (
            {
                "type": "heavydb",
                "host": "h",
                "user": "u",
                "password": "secret",
                "database": "d",
            },
            {"protocol": "http"},
        ),
        (
            {
                "type": "clickhouse",
                "host": "https://ch.example.com",
                "user": "u",
                "password": "secret",
                "database": "d",
            },
            {"host": "ch.example.com"},
        ),
    ],
)
def test_a_genuinely_different_port_or_flag_is_still_a_change(
    stored: dict[str, object], changes: dict[str, object]
) -> None:
    with pytest.raises(ValueError, match="is not reused"):
        service._with_stored_secrets({**stored, **changes, "password": ""}, stored)


def test_an_odbc_user_change_does_not_reuse_the_stored_password() -> None:
    stored = _odbc_connection()
    with pytest.raises(ValueError, match="user changed"):
        service._with_stored_secrets(
            {**stored, "user": "admin", "password": ""}, stored
        )
    unchanged = service._with_stored_secrets({**stored, "password": ""}, stored)
    assert unchanged["password"] == "secret"


def test_a_changed_destination_is_accepted_when_the_secret_is_typed_again() -> None:
    stored = _databricks_connection()
    incoming = {**stored, "host": "other.databricks.com", "password": "new-secret"}
    with (
        patch.object(service, "_stored_connection", return_value=stored),
        patch.object(
            service, "build_connection_string", return_value="unused"
        ) as build,
        patch.object(
            service, "create_connector", return_value=_StubConnector(["sales"])
        ),
    ):
        assert service.test_connection(incoming, replacing="main") == ["sales"]
    assert build.call_args.args[0]["password"] == "new-secret"


@pytest.mark.parametrize(
    "changes",
    [
        {"host": " example.databricks.com "},
        {"schemas": ["sales"]},
        {"sso_federation": True},
    ],
)
def test_stored_secret_is_still_reused_when_the_destination_is_unchanged(
    changes: dict[str, object],
) -> None:
    """Surrounding whitespace and the scope fields do not change where the secret
    goes, so editing them does not force it to be retyped."""
    stored = _databricks_connection()
    merged = service._with_stored_secrets({**stored, **changes, "password": ""}, stored)
    assert merged["password"] == "secret"


def test_update_connection_reingests_even_when_a_cache_refresh_fails() -> None:
    """Caches are refreshed after the write lands, so a failure there must not
    swallow the ingest: the new allowlist is already stored, and a retry would
    compare it against itself and skip the ingest for good."""
    with (
        patch.object(
            service, "_stored_connection", return_value=_snowflake_connection()
        ),
        patch.object(service, "is_vault_configured", return_value=False),
        patch.object(service, "insert_connection"),
        patch.object(service, "invalidate_connectors_cache"),
        patch.object(
            service, "refresh_chat_workers", side_effect=RuntimeError("no workers")
        ),
        patch.object(service, "trigger_ingest") as trigger_ingest,
    ):
        service.update_connection(
            database_name="database",
            connection={**_snowflake_connection(), "schemas": ["GPU_FLEET", "BILLING"]},
        )

    trigger_ingest.assert_called_once()


def test_update_connection_reingests_when_the_schema_allowlist_changes() -> None:
    with (
        patch.object(
            service, "_stored_connection", return_value=_snowflake_connection()
        ),
        patch.object(service, "is_vault_configured", return_value=False),
        patch.object(service, "insert_connection"),
        patch.object(service, "_refresh_connection_caches"),
        patch.object(service, "trigger_ingest") as trigger_ingest,
    ):
        service.update_connection(
            database_name="database",
            connection={**_snowflake_connection(), "schemas": ["GPU_FLEET", "BILLING"]},
        )

    trigger_ingest.assert_called_once()


def _oracle_connection(**overrides: object) -> dict[str, object]:
    return {
        "type": "oracle",
        "host": "db.example.com",
        "port": "1521",
        "user": "HR",
        "password": "secret",
        "database": "database",
        **overrides,
    }


@pytest.mark.parametrize(
    ("stored", "edit", "reingests"),
    [
        # No allowlist: Oracle ingests the connecting user's schema.
        ({}, {"user": "SALES"}, True),
        # Oracle reads an unquoted user name as upper case.
        ({}, {"user": "hr"}, False),
        ({}, {"user": '"hr"'}, True),
        ({}, {"password": "rotated"}, False),
        # The create path stores the type as sent; the factory reads it
        # case-insensitively, so this is still an Oracle connection.
        ({"type": "Oracle"}, {"user": "SALES"}, True),
        # With an allowlist the user no longer decides what is ingested.
        ({"schemas": ["HR"]}, {"user": "SALES"}, False),
        # The connector drops blank names, so a blank-only list is no
        # allowlist and the user's schema is what gets ingested.
        ({"schemas": [" "]}, {"user": "SALES"}, True),
        ({"schemas": ["HR", " "]}, {"user": "SALES"}, False),
        # A quoted schema can be named like Oracle's own scope term. Choosing
        # it is still a new allowlist, not the user's schema by another name.
        ({}, {"schemas": ["user=HR"]}, True),
    ],
)
def test_update_connection_reingests_when_the_oracle_default_schema_changes(
    stored: dict[str, object], edit: dict[str, object], reingests: bool
) -> None:
    with (
        patch.object(
            service, "_stored_connection", return_value=_oracle_connection(**stored)
        ),
        patch.object(service, "is_vault_configured", return_value=False),
        patch.object(service, "insert_connection"),
        patch.object(service, "_refresh_connection_caches"),
        patch.object(service, "trigger_ingest") as trigger_ingest,
    ):
        service.update_connection(
            database_name="database",
            connection=_oracle_connection(**stored, **edit),
        )

    assert trigger_ingest.called is reingests


def test_update_connection_ignores_the_user_for_other_connectors() -> None:
    with (
        patch.object(service, "_stored_connection", return_value=_kyuubi_connection()),
        patch.object(service, "is_vault_configured", return_value=False),
        patch.object(service, "insert_connection"),
        patch.object(service, "_refresh_connection_caches"),
        patch.object(service, "trigger_ingest") as trigger_ingest,
    ):
        service.update_connection(
            database_name="database",
            connection={**_kyuubi_connection(), "user": "someone-else"},
        )

    trigger_ingest.assert_not_called()


def test_update_connection_rejects_changing_the_connector_type() -> None:
    """The ingested graph was built by the stored connector, so pointing the same
    catalog row at a different driver is a new connection, not an edit."""
    with patch.object(
        service, "_stored_connection", return_value=_snowflake_connection()
    ):
        try:
            service.update_connection(
                database_name="database",
                connection={**_snowflake_connection(), "type": "postgresql"},
            )
        except ValueError as exc:
            assert "cannot be changed" in str(exc)
        else:
            raise AssertionError("expected a ValueError for the changed type")


def test_update_connection_reports_an_unknown_database_as_missing() -> None:
    with patch.object(service, "_stored_connection", return_value=None):
        try:
            service.update_connection(
                database_name="ghost", connection=_snowflake_connection()
            )
        except LookupError as exc:
            assert "ghost" in str(exc)
        else:
            raise AssertionError("expected a LookupError for the unknown database")


def test_delete_connection_clears_the_stored_record() -> None:
    """The record has to go from this process. Leaving it to the ingestion
    service meant a delete did nothing whenever that service was unreachable,
    and the connection came back on the next page load."""
    with (
        patch.object(
            service,
            "find_connection_records",
            return_value=[
                ConnectionRecord(name="database", connection={"database": "database"})
            ],
        ),
        patch.object(service, "connection_exists", return_value=True),
        patch.object(service, "is_vault_configured", return_value=False),
        patch.object(
            service, "clear_connection", return_value=True
        ) as clear_connection,
        patch.object(service, "_refresh_connection_caches"),
        patch.object(service, "trigger_reset") as trigger_reset,
    ):
        result = service.delete_connection("database")

    clear_connection.assert_called_once_with(database_name="database")
    trigger_reset.assert_called_once_with("database", preexisting_identities=[])
    assert result == {"database_name": "database"}


def test_delete_connection_clears_the_row_before_the_vault_secret() -> None:
    """Clearing first means a clear failure deletes nothing, and a secret
    failure after it leaves the connection listed via Vault to retry
    against. The reverse order resurrects a deleted connection from
    its obsolete catalog copy when the clear fails."""
    calls: list[str] = []

    with (
        patch.object(
            service,
            "find_connection_records",
            return_value=[
                ConnectionRecord(name="database", connection={"database": "database"})
            ],
        ),
        patch.object(service, "connection_exists", return_value=True),
        patch.object(service, "is_vault_configured", return_value=True),
        patch.object(
            service, "delete_secrets", side_effect=lambda *_: calls.append("vault")
        ),
        patch.object(
            service,
            "clear_connection",
            side_effect=lambda **_: calls.append("row") or True,
        ),
        patch.object(service, "_refresh_connection_caches"),
        patch.object(service, "trigger_reset"),
    ):
        service.delete_connection("database")

    assert calls == ["row", "vault"]


def test_delete_connection_reports_an_unknown_database_as_missing() -> None:
    with (
        patch.object(service, "find_connection_records", return_value=[]),
        patch.object(service, "connection_exists", return_value=False),
        patch.object(service, "clear_connection") as clear_connection,
        patch.object(service, "trigger_reset") as trigger_reset,
    ):
        assert service.delete_connection("ghost") is None

    clear_connection.assert_not_called()
    trigger_reset.assert_not_called()


def test_create_connection_drops_the_schema_shorthand() -> None:
    """`schema` is the form's shorthand for `schemas`; storing both would leave two
    sources of truth for what gets ingested."""
    connection = _databricks_connection(schema="sales", schemas=["sales"])

    with (
        patch.object(service, "_database_already_connected", return_value=False),
        patch.object(service, "is_vault_configured", return_value=False),
        patch.object(service, "insert_connection") as insert_connection,
        patch.object(service, "invalidate_connectors_cache"),
        patch.object(service, "refresh_chat_workers"),
        patch.object(service, "trigger_ingest"),
    ):
        service.create_connection(connection=connection)

    stored = json.loads(insert_connection.call_args.kwargs["connection"])
    assert "schema" not in stored
    assert stored["schemas"] == ["sales"]


def test_create_connection_refuses_a_fabric_record_missing_a_required_field() -> None:
    """A record the factory rejects would fail the load of every saved
    connection, so it is refused at save time instead."""
    with (
        patch.object(service, "_database_already_connected", return_value=False),
        patch.object(service, "insert_connection") as insert_connection,
        patch.object(service, "write_secret") as write_secret,
        patch.object(service, "trigger_ingest"),
    ):
        try:
            service.create_connection(connection={**_fabric_connection(), "host": ""})
        except ValueError as exc:
            assert "'host'" in str(exc)
        else:
            raise AssertionError("expected a ValueError for the missing host")

    insert_connection.assert_not_called()
    write_secret.assert_not_called()


def test_update_connection_refuses_a_fabric_record_missing_a_required_field() -> None:
    with (
        patch.object(service, "_stored_connection", return_value=_fabric_connection()),
        patch.object(service, "insert_connection") as insert_connection,
        patch.object(service, "write_secret") as write_secret,
    ):
        try:
            service.update_connection(
                database_name="database",
                connection={**_fabric_connection(), "tenant_id": ""},
            )
        except ValueError as exc:
            assert "'tenant_id'" in str(exc)
        else:
            raise AssertionError("expected a ValueError for the missing tenant_id")

    insert_connection.assert_not_called()
    write_secret.assert_not_called()


def test_update_connection_accepts_a_fabric_record_with_its_stored_secret() -> None:
    """A blank secret means "unchanged", so the stored one satisfies the check."""
    with (
        patch.object(service, "_stored_connection", return_value=_fabric_connection()),
        patch.object(service, "is_vault_configured", return_value=False),
        patch.object(service, "insert_connection") as insert_connection,
        patch.object(service, "_refresh_connection_caches"),
        patch.object(service, "trigger_ingest"),
    ):
        service.update_connection(
            database_name="database",
            connection={**_fabric_connection(), "password": ""},
        )

    updated = json.loads(insert_connection.call_args.kwargs["connection"])
    assert updated["password"] == "secret"


def test_update_fabric_query_history_does_not_trigger_ingestion() -> None:
    for previous, enabled, expected_calls in [
        (None, True, 0),
        (True, False, 0),
        (None, False, 0),
        (True, "true", 0),
    ]:
        with (
            patch.object(
                service,
                "_stored_connection",
                return_value={
                    **_fabric_connection(),
                    "include_query_history": previous,
                },
            ),
            patch.object(service, "is_vault_configured", return_value=False),
            patch.object(service, "insert_connection") as insert_connection,
            patch.object(service, "_refresh_connection_caches"),
            patch.object(service, "trigger_ingest") as trigger_ingest,
        ):
            service.update_connection(
                database_name="database",
                connection={
                    **_fabric_connection(),
                    "include_query_history": enabled,
                },
            )
        saved = json.loads(insert_connection.call_args.kwargs["connection"])
        assert saved["include_query_history"] == enabled
        assert trigger_ingest.call_count == expected_calls


@pytest.mark.parametrize("editing", [False, True])
@pytest.mark.parametrize("vault", [False, True])
@pytest.mark.parametrize(
    "endpoint",
    [
        {"port": "1433/db?include_query_history=true&tenant_id=t#"},
        {"host": "abc.example?include_query_history=true"},
    ],
)
def test_fabric_endpoint_injection_is_rejected_before_any_write(
    editing: bool,
    vault: bool,
    endpoint: dict[str, str],
) -> None:
    connection = {**_fabric_connection(), "include_query_history": False, **endpoint}
    with (
        patch.object(service, "_stored_connection", return_value=_fabric_connection()),
        patch.object(service, "_database_already_connected", return_value=False),
        patch.object(service, "is_vault_configured", return_value=vault),
        patch.object(service, "insert_connection") as insert_connection,
        patch.object(service, "write_secret") as write_secret,
        patch.object(service, "_refresh_connection_caches") as refresh,
        patch.object(service, "trigger_ingest") as trigger_ingest,
    ):
        with pytest.raises(ValueError, match="Fabric (host|port)"):
            if editing:
                service.update_connection(
                    database_name="database", connection=connection
                )
            else:
                service.create_connection(connection=connection)
    insert_connection.assert_not_called()
    write_secret.assert_not_called()
    refresh.assert_not_called()
    trigger_ingest.assert_not_called()


@pytest.mark.parametrize("incoming_type", ["postgres", "snowflake"])
def test_replacement_test_rejects_type_change_before_reusing_secrets(
    incoming_type: str,
) -> None:
    with (
        patch.object(service, "_stored_connection", return_value=_fabric_connection()),
        patch.object(service, "_with_stored_secrets") as merge_secrets,
        patch.object(service, "create_connector") as create_connector,
    ):
        with pytest.raises(ValueError, match="type cannot be changed"):
            service.test_connection(
                {**_fabric_connection(), "type": incoming_type, "password": ""},
                replacing="database",
            )
    merge_secrets.assert_not_called()
    create_connector.assert_not_called()


def test_replacement_test_inherits_type_and_accepts_a_new_host() -> None:
    stored = _databricks_connection()
    incoming = {**stored, "host": "other.databricks.com", "password": "typed"}
    incoming.pop("type")
    with (
        patch.object(service, "_stored_connection", return_value=stored),
        patch.object(
            service, "build_connection_string", return_value="unused"
        ) as build,
        patch.object(
            service, "create_connector", return_value=_StubConnector(["sales"])
        ),
    ):
        assert service.test_connection(incoming, replacing="main") == ["sales"]
    tested = build.call_args.args[0]
    assert tested["type"] == "databricks"
    assert tested["host"] == "other.databricks.com"
    assert tested["password"] == "typed"


@pytest.mark.parametrize("editing", [False, True])
@pytest.mark.parametrize("schemas", [["HR", "hr"], ["HR", '"hr"']])
def test_oracle_case_colliding_schemas_are_rejected_before_saving(
    editing: bool,
    schemas: list[str],
) -> None:
    connection = _oracle_connection(schemas=schemas)
    with (
        patch.object(service, "_stored_connection", return_value=_oracle_connection()),
        patch.object(service, "_database_already_connected", return_value=False),
        patch.object(service, "is_vault_configured", return_value=False),
        patch.object(service, "insert_connection") as insert_connection,
        patch.object(service, "write_secret") as write_secret,
        patch.object(service, "_refresh_connection_caches") as refresh,
        patch.object(service, "trigger_ingest") as trigger_ingest,
    ):
        with pytest.raises(ValueError, match="differ only in case"):
            if editing:
                service.update_connection(
                    database_name="database", connection=connection
                )
            else:
                service.create_connection(connection=connection)
    insert_connection.assert_not_called()
    write_secret.assert_not_called()
    refresh.assert_not_called()
    trigger_ingest.assert_not_called()


@pytest.mark.parametrize("editing", [False, True])
@pytest.mark.parametrize("schemas", [["HR"], ["hr"], ['"hr"'], ["HR", '"hr "']])
def test_oracle_individual_schema_selection_is_allowed(
    editing: bool,
    schemas: list[str],
) -> None:
    connection = _oracle_connection(schemas=schemas)
    with (
        patch.object(service, "_stored_connection", return_value=_oracle_connection()),
        patch.object(service, "_database_already_connected", return_value=False),
        patch.object(service, "is_vault_configured", return_value=False),
        patch.object(service, "insert_connection") as insert_connection,
        patch.object(service, "_refresh_connection_caches"),
        patch.object(service, "trigger_ingest") as trigger_ingest,
    ):
        if editing:
            service.update_connection(database_name="database", connection=connection)
        else:
            service.create_connection(connection=connection)

    stored = json.loads(insert_connection.call_args.kwargs["connection"])
    assert stored["schemas"] == schemas
    trigger_ingest.assert_called_once()


@pytest.mark.parametrize("replacing", [None, "database"])
@pytest.mark.parametrize("schemas", [["HR", "hr"], ["HR", '"hr"'], ["ß", "SS"]])
def test_test_connection_rejects_oracle_case_colliding_schemas(
    replacing: str | None,
    schemas: list[str],
) -> None:
    connection = _oracle_connection(schemas=schemas)
    if replacing is not None:
        connection["password"] = ""
        connection.pop("type")

    with (
        patch.object(service, "_stored_connection", return_value=_oracle_connection()),
        patch.object(service, "_database_already_connected", return_value=False),
        patch.object(service, "create_connector") as create_connector,
    ):
        with pytest.raises(ValueError, match="differ only in case"):
            service.test_connection(connection, replacing=replacing)

    create_connector.assert_not_called()


@pytest.mark.parametrize("replacing", [None, "database"])
@pytest.mark.parametrize(
    "schemas", [["HR"], ["hr"], ['"hr"'], ["HR", '"hr "'], ["I", "ı"]]
)
def test_test_connection_accepts_non_colliding_oracle_schemas(
    replacing: str | None,
    schemas: list[str],
) -> None:
    connector = _StubConnector(["HR", "hr", "SALES"])
    connection = _oracle_connection(schemas=schemas)
    if replacing is not None:
        connection["password"] = ""

    with (
        patch.object(service, "_stored_connection", return_value=_oracle_connection()),
        patch.object(service, "_database_already_connected", return_value=False),
        patch.object(service, "create_connector", return_value=connector),
    ):
        assert service.test_connection(connection, replacing=replacing) == [
            "HR",
            "hr",
            "SALES",
        ]

    assert connector.closed


@pytest.mark.parametrize("operation", ["test", "test_replacing", "create", "update"])
@pytest.mark.parametrize("schemas", [["HR", "hr"], ["HR", '"hr"']])
def test_oracle_explicit_schema_with_colliding_schemas_is_rejected(
    operation: str,
    schemas: list[str],
) -> None:
    """Explicit ``schema`` does not bypass validating ``schemas`` on any path."""
    connection = _oracle_connection(schema="HR", schemas=schemas)
    with (
        patch.object(service, "_stored_connection", return_value=_oracle_connection()),
        patch.object(service, "_database_already_connected", return_value=False),
        patch.object(service, "is_vault_configured", return_value=False),
        patch.object(service, "create_connector") as create_connector,
        patch.object(service, "insert_connection") as insert_connection,
        patch.object(service, "write_secret") as write_secret,
        patch.object(service, "_refresh_connection_caches") as refresh,
        patch.object(service, "trigger_ingest") as trigger_ingest,
    ):
        with pytest.raises(ValueError, match="differ only in case"):
            if operation == "test":
                service.test_connection(connection)
            elif operation == "test_replacing":
                service.test_connection(connection, replacing="database")
            elif operation == "create":
                service.create_connection(connection=connection)
            else:
                service.update_connection(
                    database_name="database", connection=connection
                )

    create_connector.assert_not_called()
    insert_connection.assert_not_called()
    write_secret.assert_not_called()
    refresh.assert_not_called()
    trigger_ingest.assert_not_called()


@pytest.mark.parametrize("operation", ["test", "test_replacing", "create", "update"])
def test_oracle_explicit_schema_with_single_schema_is_accepted(
    operation: str,
) -> None:
    """Explicit ``schema`` paired with its single-element ``schemas`` succeeds everywhere."""
    connector = _StubConnector(["HR", "SALES"])
    connection = _oracle_connection(schema="HR", schemas=["HR"])
    with (
        patch.object(service, "_stored_connection", return_value=_oracle_connection()),
        patch.object(service, "_database_already_connected", return_value=False),
        patch.object(service, "is_vault_configured", return_value=False),
        patch.object(service, "create_connector", return_value=connector),
        patch.object(service, "insert_connection") as insert_connection,
        patch.object(service, "_refresh_connection_caches"),
        patch.object(service, "trigger_ingest") as trigger_ingest,
    ):
        if operation == "test":
            assert service.test_connection(connection) == ["HR", "SALES"]
            assert connector.closed
        elif operation == "test_replacing":
            assert service.test_connection(connection, replacing="database") == [
                "HR",
                "SALES",
            ]
            assert connector.closed
        elif operation == "create":
            service.create_connection(connection=connection)
            stored = json.loads(insert_connection.call_args.kwargs["connection"])
            assert "schema" not in stored
            assert stored["schemas"] == ["HR"]
            trigger_ingest.assert_called_once()
        else:
            service.update_connection(database_name="database", connection=connection)
            stored = json.loads(insert_connection.call_args.kwargs["connection"])
            assert "schema" not in stored
            assert stored["schemas"] == ["HR"]
            trigger_ingest.assert_called_once()


def test_create_connection_rejects_unrecognised_sso_federation() -> None:
    """A bad flag must fail at write time, not later as a chat outage."""
    with (
        patch.object(service, "_database_already_connected", return_value=False),
        patch.object(service, "insert_connection") as insert_connection,
        pytest.raises(ValueError, match="sso_federation must be a boolean"),
    ):
        service.create_connection(
            connection=_databricks_connection(sso_federation="enabled")
        )
    insert_connection.assert_not_called()


def test_create_connection_normalises_sso_federation_to_bool() -> None:
    """Persisting a real bool keeps Settings and older readers in agreement
    with the effective mode."""
    with (
        patch.object(service, "_database_already_connected", return_value=False),
        patch.object(service, "is_vault_configured", return_value=False),
        patch.object(service, "insert_connection") as insert_connection,
        patch.object(service, "_refresh_connection_caches"),
        patch.object(service, "trigger_ingest"),
    ):
        service.create_connection(
            connection=_databricks_connection(sso_federation="on")
        )

    stored = json.loads(insert_connection.call_args.kwargs["connection"])
    assert stored["sso_federation"] is True


def test_create_connection_rejects_sso_federation_on_non_databricks() -> None:
    connection = {**_snowflake_connection(), "sso_federation": "on"}
    with (
        patch.object(service, "_database_already_connected", return_value=False),
        patch.object(service, "insert_connection") as insert_connection,
        pytest.raises(ValueError, match="only supported for Databricks"),
    ):
        service.create_connection(connection=connection)
    insert_connection.assert_not_called()


def test_update_connection_rejects_unrecognised_sso_federation() -> None:
    with (
        patch.object(
            service, "_stored_connection", return_value=_databricks_connection()
        ),
        patch.object(service, "insert_connection") as insert_connection,
        pytest.raises(ValueError, match="sso_federation must be a boolean"),
    ):
        service.update_connection(
            database_name="main",
            connection=_databricks_connection(sso_federation="enabled"),
        )
    insert_connection.assert_not_called()


def test_test_connection_rejects_unrecognised_sso_federation() -> None:
    with (
        patch.object(service, "_database_already_connected", return_value=False),
        patch.object(service, "create_connector") as create_connector,
        pytest.raises(ValueError, match="sso_federation must be a boolean"),
    ):
        service.test_connection(_databricks_connection(sso_federation="enabled"))
    create_connector.assert_not_called()


@pytest.mark.parametrize(
    ("stored", "expected"), [("on", True), ("yes", True), (1, True), ("off", False)]
)
def test_public_connection_payload_reports_effective_sso_federation(
    stored: object, expected: bool
) -> None:
    """Settings compares against ``true``, so the API must send the effective
    boolean, not the stored spelling."""
    serialized = _serialize_connection(
        _databricks_connection(sso_federation=stored)  # type: ignore[arg-type]
    )
    assert serialized["connection"]["sso_federation"] is expected


def test_public_connection_payload_sso_federation_off_for_non_databricks() -> None:
    """A legacy flag on another type blocks that connection at runtime, so
    Settings must surface it as invalid, not as off."""
    serialized = _serialize_connection(
        {**_snowflake_connection(), "sso_federation": "on"}  # type: ignore[dict-item]
    )
    assert serialized["connection"]["sso_federation"] is None
    assert serialized["connection"]["sso_federation_invalid"] is True


def test_public_connection_payload_invalid_sso_federation() -> None:
    """Invalid flag must not display as off, and the raw value must not echo."""
    serialized = _serialize_connection(
        _databricks_connection(sso_federation={"access_token": "SECRETVALUE123"})  # type: ignore[arg-type]
    )
    assert serialized["connection"]["sso_federation"] is None
    assert serialized["connection"]["sso_federation_invalid"] is True
    assert "SECRETVALUE123" not in str(serialized)


def test_delete_orphaned_vault_secret_queues_no_reset() -> None:
    """A secret with no catalog row has no ingested graph under this
    identity; a name-keyed reset queued for it could erase a same-name
    successor created and ingested before the reset runs."""
    with (
        patch.object(service, "find_connection_records", return_value=[]),
        patch.object(service, "connection_exists", return_value=True),
        patch.object(service, "is_vault_configured", return_value=True),
        patch.object(service, "delete_secrets") as delete_secrets,
        patch.object(service, "clear_connection", return_value=False),
        patch.object(service, "_refresh_connection_caches"),
        patch.object(service, "trigger_reset") as trigger_reset,
    ):
        result = service.delete_connection("orphan")

    delete_secrets.assert_called_once_with("orphan")
    trigger_reset.assert_not_called()
    assert result == {"database_name": "orphan"}


def test_update_connection_reports_legacy_copy_cleanup_failure() -> None:
    """General update must not claim success while the obsolete catalog
    copy remains; the toggle already reports this, update must too."""
    with (
        patch.object(
            service, "_stored_connection", return_value=_databricks_connection()
        ),
        patch.object(service, "_commit_connection", return_value=False),
        patch.object(service, "_refresh_connection_caches"),
        patch.object(service, "trigger_ingest"),
    ):
        result = service.update_connection(
            database_name="main", connection=_databricks_connection()
        )

    assert result["legacy_copy_cleared"] is False


def test_update_unrelated_edit_cannot_turn_off_unrecognised_sso_federation() -> None:
    """The edit form seeds an invalid flag as off; saving an unrelated
    change must not silently downgrade per-user auth to the stored token."""
    stored = _databricks_connection(sso_federation="enabled")
    with (
        patch.object(service, "_stored_connection", return_value=stored),
        patch.object(service, "_commit_connection") as commit,
        pytest.raises(ValueError, match="sso_federation"),
    ):
        service.update_connection(
            database_name="main",
            connection=_databricks_connection(sso_federation=False),
        )
    commit.assert_not_called()


def test_update_without_sso_federation_preserves_the_stored_flag() -> None:
    """Omitting the flag is not choosing off: an unrelated edit keeps the
    stored credential mode, invalid values included (chat stays closed)."""
    for stored_flag in (True, "enabled"):
        stored = _databricks_connection(sso_federation=stored_flag)
        with (
            patch.object(service, "_stored_connection", return_value=stored),
            patch.object(service, "_commit_connection", return_value=True) as commit,
            patch.object(service, "_refresh_connection_caches"),
            patch.object(service, "trigger_ingest"),
        ):
            service.update_connection(
                database_name="main", connection=_databricks_connection()
            )
        committed = commit.call_args.args[1]
        assert committed["sso_federation"] == stored_flag


def test_update_strips_client_supplied_legacy_copy_cleared() -> None:
    """The cleanup flag is API output; echoing it back must not persist
    it into the stored connection."""
    with (
        patch.object(
            service, "_stored_connection", return_value=_databricks_connection()
        ),
        patch.object(service, "_commit_connection", return_value=True) as commit,
        patch.object(service, "_refresh_connection_caches"),
        patch.object(service, "trigger_ingest"),
    ):
        service.update_connection(
            database_name="main",
            connection=_databricks_connection(legacy_copy_cleared=False),
        )
    assert "legacy_copy_cleared" not in commit.call_args.args[1]


def test_create_connection_trims_padded_database_name() -> None:
    """A padded name is stored canonical, so it stays editable."""
    connection = {**_snowflake_connection(), "database": " demo "}
    with (
        patch.object(service, "_database_already_connected", return_value=False),
        patch.object(service, "is_vault_configured", return_value=False),
        patch.object(service, "insert_connection") as insert_connection,
        patch.object(service, "_refresh_connection_caches"),
        patch.object(service, "trigger_ingest") as trigger_ingest,
    ):
        result = service.create_connection(connection=connection)

    assert insert_connection.call_args.kwargs["database_name"] == "demo"
    stored = json.loads(insert_connection.call_args.kwargs["connection"])
    assert stored["database"] == "demo"
    assert result["database"] == "demo"
    assert trigger_ingest.call_args.args[0]["database"] == "demo"


def test_stored_connection_reads_legacy_padded_row() -> None:
    """A legacy padded row is readable under its canonical name, in
    any case; a payload naming a genuinely different database is not."""
    stored = {**_snowflake_connection(), "database": " demo "}
    with patch.object(
        service,
        "find_connection_records",
        return_value=[ConnectionRecord(name=" demo ", connection=stored)],
    ):
        assert service._stored_connection("DEMO")["user"] == "user"

    other = {**_snowflake_connection(), "database": "other"}
    with patch.object(
        service,
        "find_connection_records",
        return_value=[ConnectionRecord(name="demo", connection=other)],
    ):
        assert service._stored_connection("demo") is None


def test_update_and_toggle_legacy_padded_connection() -> None:
    """Update/toggle compare canonically and commit under the actual
    stored identity, so a legacy padded connection is editable."""
    stored = {**_snowflake_connection(), "database": " demo "}
    with (
        patch.object(service, "_stored_connection", return_value=dict(stored)),
        patch.object(service, "_commit_connection", return_value=True) as commit,
        patch.object(service, "_refresh_connection_caches"),
        patch.object(service, "trigger_ingest"),
    ):
        service.update_connection(
            database_name="demo",
            connection={**_snowflake_connection(), "database": " demo "},
        )
    assert commit.call_args.args[0] == " demo "
    assert commit.call_args.args[1]["database"] == "demo"

    databricks = {**_databricks_connection(), "database": " main "}
    with (
        patch.object(service, "_stored_connection", return_value=dict(databricks)),
        patch.object(service, "_commit_connection", return_value=True) as commit,
        patch.object(service, "_refresh_connection_caches"),
    ):
        service.set_sso_federation(database_name="main", enabled=True)
    assert commit.call_args.args[0] == " main "


def test_delete_connection_empty_row_is_not_detach_evidence() -> None:
    """An empty catalog row alone (an ingested env database looks
    exactly like this) must not queue graph cleanup: repeat DELETE
    404s and no reset is triggered."""
    with (
        patch.object(
            service,
            "find_connection_records",
            return_value=[ConnectionRecord(name="demo", connection=None)],
        ),
        patch.object(service, "connection_exists", return_value=False),
        patch.object(service, "clear_connection") as clear_connection,
        patch.object(service, "trigger_reset") as trigger_reset,
    ):
        result = service.delete_connection(" demo ")

    assert result is None
    trigger_reset.assert_not_called()
    clear_connection.assert_not_called()


def test_update_alias_keeps_stored_database_spelling() -> None:
    """An alias edit commits under the stored identity and the
    payload keeps that spelling, not the caller's alias."""
    stored = {**_snowflake_connection(), "database": "Demo"}
    with (
        patch.object(service, "_stored_connection", return_value=dict(stored)),
        patch.object(service, "_commit_connection", return_value=True) as commit,
        patch.object(service, "_refresh_connection_caches"),
        patch.object(service, "trigger_ingest"),
    ):
        service.update_connection(
            database_name="DEMO",
            connection={**_snowflake_connection(), "database": "DEMO"},
        )
    assert commit.call_args.args[0] == "Demo"
    assert commit.call_args.args[1]["database"] == "Demo"


def test_trigger_reset_proxy_cannot_set_operator_mode() -> None:
    """Delete-cleanup proxy hard-codes delete_cleanup mode; it takes
    no mode argument an operator reset could be smuggled through."""
    from unittest.mock import MagicMock

    from auto_ontology.server.ingestion import proxy

    response = MagicMock()
    with patch.object(proxy.httpx, "post", return_value=response) as post:
        proxy.trigger_reset("demo")

    assert post.call_args.kwargs["params"] == [
        ("database_name", "demo"),
        ("mode", "delete_cleanup"),
    ]

    # Snapshot travels with its marker, empty included, so the
    # ingestion guard can tell "nothing pre-existed" from no snapshot.
    with patch.object(proxy.httpx, "post", return_value=response) as post:
        proxy.trigger_reset("demo", preexisting_identities=["Demo"])
    assert post.call_args.kwargs["params"] == [
        ("database_name", "demo"),
        ("mode", "delete_cleanup"),
        ("preexisting_snapshot", "true"),
        ("preexisting", "Demo"),
    ]
    with patch.object(proxy.httpx, "post", return_value=response) as post:
        proxy.trigger_reset("demo", preexisting_identities=[])
    assert ("preexisting_snapshot", "true") in post.call_args.kwargs["params"]


def _record(name: str, *, empty: bool = False) -> ConnectionRecord:
    if empty:
        return ConnectionRecord(name=name, connection=None)
    return ConnectionRecord(
        name=name, connection={**_snowflake_connection(), "database": name}
    )


def test_delete_casefold_collision_acts_on_exact_identity_only() -> None:
    """straße/strasse are distinct stored identities sharing a casefold
    key: deleting one must not clear, unsecret, or reset the other."""
    records = [_record("straße"), _record("strasse")]
    with (
        patch.object(service, "find_connection_records", return_value=records),
        patch.object(service, "connection_exists", return_value=True),
        patch.object(service, "is_vault_configured", return_value=True),
        patch.object(service, "clear_connection", return_value=True) as clear,
        patch.object(service, "delete_secrets") as delete_secrets,
        patch.object(service, "_refresh_connection_caches"),
        patch.object(service, "trigger_reset") as trigger_reset,
    ):
        result = service.delete_connection("straße")

    assert result == {"database_name": "straße"}
    clear.assert_called_once_with(database_name="straße")
    delete_secrets.assert_called_once_with("straße")
    trigger_reset.assert_called_once_with("straße", preexisting_identities=["strasse"])


def test_delete_casefold_alias_without_exact_match_is_ambiguous() -> None:
    """No exact identity and two casefold variants: refuse before any
    destructive step instead of picking or deleting both."""
    records = [_record("straße"), _record("strasse")]
    with (
        patch.object(service, "find_connection_records", return_value=records),
        patch.object(service, "connection_exists", return_value=True),
        patch.object(service, "clear_connection") as clear,
        patch.object(service, "delete_secrets") as delete_secrets,
        patch.object(service, "trigger_reset") as trigger_reset,
        pytest.raises(ValueError, match="ambiguous"),
    ):
        service.delete_connection("STRASSE")

    clear.assert_not_called()
    delete_secrets.assert_not_called()
    trigger_reset.assert_not_called()


def test_delete_exact_empty_row_does_not_hide_variant_connection() -> None:
    """An exact empty row is not a connection; the single variant UI
    connection is the identity to delete."""
    records = [_record("demo", empty=True), _record("Demo")]
    with (
        patch.object(service, "find_connection_records", return_value=records),
        patch.object(service, "connection_exists", return_value=True),
        patch.object(service, "is_vault_configured", return_value=True),
        patch.object(service, "has_secret", return_value=False),
        patch.object(service, "clear_connection", return_value=True) as clear,
        patch.object(service, "delete_secrets") as delete_secrets,
        patch.object(service, "_refresh_connection_caches"),
        patch.object(service, "trigger_reset") as trigger_reset,
    ):
        service.delete_connection("demo")

    clear.assert_called_once_with(database_name="Demo")
    delete_secrets.assert_called_once_with("Demo")
    trigger_reset.assert_called_once_with("Demo", preexisting_identities=[])


def test_stored_connection_casefold_alias_ambiguous() -> None:
    records = [_record("straße"), _record("strasse")]
    with (
        patch.object(service, "find_connection_records", return_value=records),
        pytest.raises(ValueError, match="ambiguous"),
    ):
        service._stored_connection("STRASSE")


def test_delete_variant_with_canonical_orphan_secret_is_ambiguous() -> None:
    """Split identity: variant row plus a canonical-name orphan secret.
    Deleting only the row would leave the orphan listed; refuse first."""
    records = [_record("Demo")]
    with (
        patch.object(service, "find_connection_records", return_value=records),
        patch.object(service, "is_vault_configured", return_value=True),
        patch.object(service, "has_secret", return_value=True),
        patch.object(service, "clear_connection") as clear,
        patch.object(service, "delete_secrets") as delete_secrets,
        patch.object(service, "trigger_reset") as trigger_reset,
        pytest.raises(ValueError, match="ambiguous"),
    ):
        service.delete_connection("demo")

    clear.assert_not_called()
    delete_secrets.assert_not_called()
    trigger_reset.assert_not_called()


def test_delete_exact_variant_spelling_escapes_orphan_guard() -> None:
    """Addressing the exact stored spelling is the escape hatch: it
    deletes that identity only; the canonical orphan can then be
    deleted by its own name. Without it a padded row whose secret
    sits under the canonical name would be undeletable."""
    records = [_record(" demo ")]
    with (
        patch.object(service, "find_connection_records", return_value=records),
        patch.object(service, "is_vault_configured", return_value=True),
        patch.object(service, "has_secret", return_value=True),
        patch.object(service, "clear_connection", return_value=True) as clear,
        patch.object(service, "delete_secrets") as delete_secrets,
        patch.object(service, "_refresh_connection_caches"),
        patch.object(service, "trigger_reset") as trigger_reset,
    ):
        service.delete_connection(" demo ")

    clear.assert_called_once_with(database_name=" demo ")
    delete_secrets.assert_called_once_with(" demo ")
    trigger_reset.assert_called_once_with(" demo ", preexisting_identities=["demo"])


def test_stored_connection_variant_with_canonical_orphan_is_ambiguous() -> None:
    """Split identity must refuse on update/toggle/test too, not just
    delete: resolving to the variant row would write the wrong
    identity under the addressed name."""
    records = [_record("Demo")]
    with (
        patch.object(service, "find_connection_records", return_value=records),
        patch.object(service, "is_vault_configured", return_value=True),
        patch.object(service, "has_secret", return_value=True),
        pytest.raises(ValueError, match="ambiguous"),
    ):
        service._stored_connection("demo")

    # Addressing the exact stored spelling is the escape hatch.
    with (
        patch.object(service, "find_connection_records", return_value=records),
        patch.object(service, "is_vault_configured", return_value=True),
        patch.object(service, "has_secret", return_value=True),
    ):
        assert service._stored_connection("Demo")["database"] == "Demo"


def test_delete_exact_padded_name_acts_on_padded_identity_only() -> None:
    """Exact spelling wins on DELETE too: requesting the legacy padded
    identity must not clear, unsecret, or reset its unpadded sibling.
    Trimming before selection made the sibling the apparent exact
    match."""
    records = [_record(" demo "), _record("demo")]
    with (
        patch.object(service, "find_connection_records", return_value=records),
        patch.object(service, "connection_exists", return_value=True),
        patch.object(service, "is_vault_configured", return_value=True),
        patch.object(service, "has_secret", return_value=False),
        patch.object(service, "clear_connection", return_value=True) as clear,
        patch.object(service, "delete_secrets") as delete_secrets,
        patch.object(service, "_refresh_connection_caches"),
        patch.object(service, "trigger_reset") as trigger_reset,
    ):
        service.delete_connection(" demo ")

    clear.assert_called_once_with(database_name=" demo ")
    delete_secrets.assert_called_once_with(" demo ")
    trigger_reset.assert_called_once_with(" demo ", preexisting_identities=["demo"])


def test_delete_exact_padded_name_with_case_variant_sibling() -> None:
    """A padded exact request succeeds without ambiguity when the
    sibling is a case variant, and acts only on the padded identity."""
    records = [_record(" demo "), _record("DEMO")]
    with (
        patch.object(service, "find_connection_records", return_value=records),
        patch.object(service, "connection_exists", return_value=True),
        patch.object(service, "is_vault_configured", return_value=True),
        patch.object(service, "has_secret", return_value=False),
        patch.object(service, "clear_connection", return_value=True) as clear,
        patch.object(service, "delete_secrets") as delete_secrets,
        patch.object(service, "_refresh_connection_caches"),
        patch.object(service, "trigger_reset") as trigger_reset,
    ):
        service.delete_connection(" demo ")

    clear.assert_called_once_with(database_name=" demo ")
    delete_secrets.assert_called_once_with(" demo ")
    trigger_reset.assert_called_once_with(" demo ", preexisting_identities=["DEMO"])


def test_delete_exact_padded_orphan_secret() -> None:
    """A padded-only orphan secret is deletable by its exact name;
    trimming first made it a 404 (or deleted the unpadded orphan)."""
    with (
        patch.object(service, "find_connection_records", return_value=[]),
        patch.object(service, "connection_exists", return_value=False),
        patch.object(service, "is_vault_configured", return_value=True),
        patch.object(service, "has_secret", side_effect=lambda name: name == " demo "),
        patch.object(service, "clear_connection", return_value=False),
        patch.object(service, "delete_secrets") as delete_secrets,
        patch.object(service, "_refresh_connection_caches"),
        patch.object(service, "trigger_reset") as trigger_reset,
    ):
        result = service.delete_connection(" demo ")

    assert result == {"database_name": "demo"}
    delete_secrets.assert_called_once_with(" demo ")
    trigger_reset.assert_not_called()


def _odbc_connection(**changes: object) -> dict[str, object]:
    return {
        "type": "odbc",
        "driver": "OpenLink Generic Unicode Driver",
        "attributes": "Host=db.example.com\nPort=5000",
        "user": "dba",
        "password": "secret",
        "database": "database",
        **changes,
    }


@pytest.fixture(autouse=True)
def _approved_odbc_drivers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "ODBC_ALLOWED_DRIVERS", "OpenLink Generic Unicode Driver,Another Driver"
    )


class _ClosingConnector:
    closed = False

    def close(self) -> None:
        self.closed = True


def _update_odbc(stored: dict[str, object], incoming: dict[str, object]) -> object:
    with (
        patch.object(service, "_stored_connection", return_value=stored),
        patch.object(service, "is_vault_configured", return_value=False),
        patch.object(service, "insert_connection") as insert_connection,
        patch.object(service, "_refresh_connection_caches"),
        patch.object(service, "trigger_ingest"),
        patch.object(service, "create_connector", return_value=_ClosingConnector()),
    ):
        service.update_connection(database_name="database", connection=incoming)
    return json.loads(insert_connection.call_args.kwargs["connection"])


@pytest.mark.parametrize(
    "changes",
    [
        {"attributes": "Host=elsewhere.example.com\nPort=5000"},
        {"driver": "Another Driver"},
        {"driver": "", "dsn": "Other"},
    ],
)
def test_an_odbc_edit_to_another_target_does_not_reuse_the_password(
    changes: dict[str, object],
) -> None:
    with pytest.raises(ValueError, match="password is not reused"):
        _update_odbc(_odbc_connection(), _odbc_connection(password="", **changes))


def test_an_odbc_edit_to_another_target_takes_a_typed_password() -> None:
    incoming = _odbc_connection(
        password="typed", attributes="Host=elsewhere.example.com\nPort=5000"
    )
    assert _update_odbc(_odbc_connection(), incoming)["password"] == "typed"


def test_an_odbc_edit_to_the_same_target_keeps_the_stored_password() -> None:
    # Same attributes, reordered and with the names in another case.
    incoming = _odbc_connection(
        password="", attributes="port=5000\n\nHOST=db.example.com"
    )
    assert _update_odbc(_odbc_connection(), incoming)["password"] == "secret"


def test_an_odbc_connection_is_connected_once_before_it_is_saved() -> None:
    connector = _ClosingConnector()
    with (
        patch.object(service, "_database_already_connected", return_value=False),
        patch.object(service, "is_vault_configured", return_value=False),
        patch.object(service, "insert_connection") as insert_connection,
        patch.object(service, "_refresh_connection_caches"),
        patch.object(service, "trigger_ingest"),
        patch.object(service, "create_connector", return_value=connector) as create,
    ):
        service.create_connection(connection=_odbc_connection())
    assert create.call_args.args[0].startswith("odbc://")
    assert connector.closed
    insert_connection.assert_called_once()


def test_an_odbc_connection_that_cannot_connect_is_not_saved() -> None:
    refused = ValueError("The ODBC driver cannot work in catalog 'Other'")
    with (
        patch.object(service, "_database_already_connected", return_value=False),
        patch.object(service, "is_vault_configured", return_value=False),
        patch.object(service, "insert_connection") as insert_connection,
        patch.object(service, "trigger_ingest") as trigger_ingest,
        patch.object(service, "create_connector", side_effect=refused),
    ):
        with pytest.raises(ValueError, match="cannot work in catalog"):
            service.create_connection(connection=_odbc_connection(catalog="Other"))
    insert_connection.assert_not_called()
    trigger_ingest.assert_not_called()


def test_an_odbc_edit_cannot_repeat_an_attribute() -> None:
    stored = _odbc_connection(attributes="Host=db.example.com\nPort=5000")
    incoming = _odbc_connection(
        password="typed",
        attributes="Host=other.example.com\nHost=db.example.com\nPort=5000",
    )
    with pytest.raises(ValueError, match="more than once"):
        _update_odbc(stored, incoming)


def test_commit_blank_ack_loss_keeps_the_only_copy() -> None:
    """Blanking committed but lost its ack: compensation must not
    delete the secret, now the only remaining copy."""
    with (
        patch.object(service, "is_vault_configured", return_value=True),
        patch.object(service, "has_secret", return_value=False),
        patch.object(service, "write_secret"),
        patch.object(service, "clear_connection", side_effect=RuntimeError("ack")),
        patch.object(service, "_catalog_payload_present", return_value="blank"),
        patch.object(service, "delete_secrets") as delete_secrets,
    ):
        assert service._commit_connection("db", {"database": "db"}) is True
    delete_secrets.assert_not_called()


def test_commit_rollback_ack_loss_is_honest_failure() -> None:
    """Blanking genuinely failed and the rollback delete applied
    but lost its ack: old copy is authoritative, so raise instead
    of reporting a committed change."""
    with (
        patch.object(service, "is_vault_configured", return_value=True),
        patch.object(service, "has_secret", side_effect=[False, False]),
        patch.object(service, "write_secret"),
        patch.object(service, "clear_connection", return_value=False),
        patch.object(service, "_catalog_payload_present", return_value="present"),
        patch.object(service, "delete_secrets", side_effect=RuntimeError("ack")),
    ):
        with pytest.raises(ConnectionError, match="rolled"):
            service._commit_connection("db", {"database": "db"})


def test_commit_unknown_blank_outcome_keeps_secret() -> None:
    with (
        patch.object(service, "is_vault_configured", return_value=True),
        patch.object(service, "has_secret", return_value=False),
        patch.object(service, "write_secret"),
        patch.object(service, "clear_connection", side_effect=RuntimeError("ack")),
        patch.object(service, "_catalog_payload_present", return_value=None),
        patch.object(service, "delete_secrets") as delete_secrets,
    ):
        assert service._commit_connection("db", {"database": "db"}) is False
    delete_secrets.assert_not_called()


def test_delete_vault_ack_loss_still_queues_cleanup() -> None:
    """Secret deleted but ack lost: repeat DELETE cannot resume
    (blank row, no secret), so cleanup queues on the re-read."""
    with (
        patch.object(
            service,
            "find_connection_records",
            return_value=[
                ConnectionRecord(name="database", connection={"database": "database"})
            ],
        ),
        patch.object(service, "connection_exists", return_value=True),
        patch.object(service, "is_vault_configured", return_value=True),
        patch.object(service, "clear_connection", return_value=True),
        patch.object(service, "delete_secrets", side_effect=RuntimeError("ack")),
        patch.object(service, "has_secret", return_value=False),
        patch.object(service, "_refresh_connection_caches"),
        patch.object(service, "trigger_reset") as trigger_reset,
    ):
        result = service.delete_connection("database")
    assert result == {"database_name": "database"}
    trigger_reset.assert_called_once_with("database", preexisting_identities=[])


def test_delete_vault_failure_with_secret_present_raises() -> None:
    with (
        patch.object(
            service,
            "find_connection_records",
            return_value=[
                ConnectionRecord(name="database", connection={"database": "database"})
            ],
        ),
        patch.object(service, "connection_exists", return_value=True),
        patch.object(service, "is_vault_configured", return_value=True),
        patch.object(service, "clear_connection", return_value=True),
        patch.object(service, "delete_secrets", side_effect=RuntimeError("down")),
        patch.object(service, "has_secret", return_value=True),
        patch.object(service, "_refresh_connection_caches"),
        patch.object(service, "trigger_reset") as trigger_reset,
    ):
        with pytest.raises(RuntimeError, match="down"):
            service.delete_connection("database")
    trigger_reset.assert_not_called()


def test_commit_existing_secret_write_ack_loss_is_a_commit() -> None:
    updated = {"database": "db", "sso_federation": True}
    with (
        patch.object(service, "is_vault_configured", return_value=True),
        patch.object(service, "has_secret", return_value=True),
        patch.object(service, "clear_connection", return_value=True),
        patch.object(service, "write_secret", side_effect=RuntimeError("ack")),
        patch.object(service, "read_secret_strict", return_value=updated),
    ):
        assert service._commit_connection("db", updated) is True


def test_commit_row_absent_is_not_success() -> None:
    with (
        patch.object(service, "is_vault_configured", return_value=True),
        patch.object(service, "has_secret", return_value=False),
        patch.object(service, "write_secret"),
        patch.object(service, "clear_connection", return_value=False),
        patch.object(service, "_catalog_payload_present", return_value="absent"),
        patch.object(service, "delete_secrets") as delete_secrets,
    ):
        with pytest.raises(ConnectionError, match="row is gone"):
            service._commit_connection("db", {"database": "db"})
    delete_secrets.assert_not_called()
