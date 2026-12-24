# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from unittest.mock import patch
from urllib.parse import urlsplit

import pytest

from auto_ontology.server.connections import service
from auto_ontology.server.connections.router import _serialize_connection


@pytest.fixture(autouse=True)
def _stub_scope_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(service, "hold_scope", lambda _: nullcontext())


def _snowflake_connection(**extra: object) -> dict[str, object]:
    return {
        "type": "snowflake",
        "account": "account",
        "warehouse": "warehouse",
        "user": "user",
        "password": "secret",
        "database": "database",
        "schemas": ["GPU_FLEET"],
        **extra,
    }


def _snowflake_keypair_connection(**extra: object) -> dict[str, object]:
    return {
        **_snowflake_connection(),
        "password": "",
        "private_key": "-----BEGIN PRIVATE KEY-----\nnew-key\n",
        **extra,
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
    trigger_ingest.assert_called_once_with(
        {"database": "database", "scope_version": stored["scope_version"]}
    )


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


def _mssql_connection(**extra: object) -> dict[str, object]:
    return {
        "type": "mssql",
        "host": "sql.example.test",
        "user": "service-account",
        "password": "stored-password",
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


def test_test_connection_reuses_a_password_at_the_same_effective_destination() -> None:
    stored = _mssql_connection(host="SQL.example.test", port="01433")
    with (
        patch.object(service, "_stored_connection", return_value=stored),
        patch.object(
            service, "create_connector", return_value=_StubConnector(["sales"])
        ) as create_connector,
    ):
        service.test_connection(
            _mssql_connection(port="", password="", schemas=["sales"]), replacing="main"
        )

    url = urlsplit(create_connector.call_args.args[0])
    assert url.port == 1433
    assert url.password == "stored-password"


@pytest.mark.parametrize(
    ("stored", "submitted"),
    [
        (_databricks_connection(), _mssql_connection(password="")),
        (
            _databricks_connection(),
            _databricks_connection(http_path="/sql/1.0/warehouses/other", password=""),
        ),
        (
            _mssql_connection(type="trino", http_scheme="https"),
            _mssql_connection(type="trino", http_scheme="http", password=""),
        ),
    ],
    ids=["engine", "warehouse-path", "http-transport"],
)
def test_test_connection_requires_credentials_for_a_different_destination(
    stored: dict[str, object], submitted: dict[str, object]
) -> None:
    with (
        patch.object(service, "_stored_connection", return_value=stored),
        patch.object(service, "create_connector") as create_connector,
        pytest.raises(
            ValueError,
            match=(
                "type cannot be changed"
                if stored.get("type") != submitted.get("type")
                else "access token"
                if stored.get("type") == "databricks"
                else "password"
            ),
        ),
    ):
        service.test_connection(submitted, replacing="main")

    create_connector.assert_not_called()


@pytest.mark.parametrize(
    "destination",
    [{"host": "other.example.test"}, {"port": "11433"}],
    ids=["host", "port"],
)
def test_test_connection_rejects_a_sql_server_endpoint_change(
    destination: dict[str, str],
) -> None:
    with (
        patch.object(service, "_stored_connection", return_value=_mssql_connection()),
        patch.object(service, "create_connector") as create_connector,
        pytest.raises(ValueError, match="SQL Server connection's host or port"),
    ):
        service.test_connection(
            _mssql_connection(password="fresh-password", **destination),
            replacing="main",
        )

    create_connector.assert_not_called()


def test_test_connection_accepts_a_fresh_snowflake_key_without_a_password() -> None:
    stored = _snowflake_connection(account="old-account")
    with (
        patch.object(service, "_stored_connection", return_value=stored),
        patch.object(
            service, "create_connector", return_value=_StubConnector([])
        ) as create_connector,
    ):
        service.test_connection(
            _snowflake_keypair_connection(account="new-account"),
            replacing="database",
        )

    url = create_connector.call_args.args[0]
    assert "password" not in url
    assert "private_key=" in url


def test_test_connection_accepts_password_auth_for_a_new_snowflake_account() -> None:
    stored = {
        **_snowflake_connection(account="old-account"),
        "private_key": "stored-key",
        "private_key_passphrase": "stored-passphrase",
    }
    with (
        patch.object(service, "_stored_connection", return_value=stored),
        patch.object(
            service, "create_connector", return_value=_StubConnector([])
        ) as create_connector,
    ):
        service.test_connection(
            _snowflake_connection(account="new-account", password="fresh-password"),
            replacing="database",
        )

    connection_string = create_connector.call_args.args[0]
    url = urlsplit(connection_string)
    assert url.password == "fresh-password"
    assert "private_key=" not in connection_string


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


@pytest.mark.parametrize(
    ("connection_type", "destination", "password"),
    [
        ("mssql", {"host": "other.example.test"}, "fresh-password"),
        ("sqlserver", {"port": "11433"}, "fresh-password"),
        ("mssql", {"host": "other.example.test"}, ""),
    ],
    ids=["host", "port-alias", "blank-password"],
)
def test_update_sql_server_rejects_an_endpoint_change_before_writing(
    connection_type: str, destination: dict[str, str], password: str
) -> None:
    with (
        patch.object(
            service,
            "_stored_connection",
            return_value=_mssql_connection(type=connection_type),
        ),
        patch.object(service, "write_secret") as write_secret,
        patch.object(service, "insert_connection") as insert_connection,
        patch.object(service, "_refresh_connection_caches") as refresh_caches,
        patch.object(service, "trigger_ingest") as trigger_ingest,
        pytest.raises(ValueError, match="SQL Server connection's host or port"),
    ):
        service.update_connection(
            database_name="main",
            connection=_mssql_connection(
                type=connection_type, password=password, **destination
            ),
        )

    write_secret.assert_not_called()
    insert_connection.assert_not_called()
    refresh_caches.assert_not_called()
    trigger_ingest.assert_not_called()


def test_update_sql_server_rotates_password_at_the_same_effective_endpoint() -> None:
    stored = _mssql_connection(host="SQL.example.test", port="01433", schemas=["sales"])
    with (
        patch.object(service, "_stored_connection", return_value=stored),
        patch.object(service, "is_vault_configured", return_value=False),
        patch.object(service, "insert_connection") as insert_connection,
        patch.object(service, "_refresh_connection_caches") as refresh_caches,
        patch.object(service, "trigger_ingest") as trigger_ingest,
    ):
        service.update_connection(
            database_name="main",
            connection=_mssql_connection(password="fresh-password", port=""),
        )

    saved = json.loads(insert_connection.call_args.kwargs["connection"])
    assert saved["password"] == "fresh-password"
    assert saved["schemas"] == ["sales"]
    refresh_caches.assert_called_once_with()
    trigger_ingest.assert_not_called()


@pytest.mark.parametrize("vault", [False, True], ids=["catalog", "vault"])
def test_update_sql_server_checks_the_connection_after_waiting_for_replacement(
    vault: bool,
) -> None:
    stored = _mssql_connection()
    replacement = _mssql_connection(host="replacement.example.test")

    @contextmanager
    def lock_after_replacement(database_name: str) -> Iterator[None]:
        nonlocal stored
        assert database_name == "main"
        # The handoff finishes while the edit waits to acquire the scope lock.
        stored = replacement
        yield

    with (
        patch.object(service, "hold_scope", lock_after_replacement),
        patch.object(service, "list_connections", side_effect=lambda: [stored]),
        patch.object(service, "is_vault_configured", return_value=vault),
        patch.object(service, "write_secret") as write_secret,
        patch.object(service, "insert_connection") as insert_connection,
        patch.object(service, "_refresh_connection_caches") as refresh_caches,
        patch.object(service, "trigger_ingest") as trigger_ingest,
        pytest.raises(ValueError, match="SQL Server connection's host or port"),
    ):
        service.update_connection(
            database_name="main",
            connection=_mssql_connection(password="rotated-password"),
        )

    write_secret.assert_not_called()
    insert_connection.assert_not_called()
    refresh_caches.assert_not_called()
    trigger_ingest.assert_not_called()


@pytest.mark.parametrize("schemas", [[], ["billing"]], ids=["clear", "replace"])
def test_update_sql_server_can_change_a_saved_schema_allowlist(
    schemas: list[str],
) -> None:
    stored = _mssql_connection(schemas=["sales"])
    with (
        patch.object(service, "_stored_connection", return_value=stored),
        patch.object(service, "is_vault_configured", return_value=False),
        patch.object(service, "insert_connection") as insert_connection,
        patch.object(service, "_refresh_connection_caches"),
        patch.object(service, "trigger_ingest") as trigger_ingest,
    ):
        service.update_connection(
            database_name="main",
            connection=_mssql_connection(password="fresh-password", schemas=schemas),
        )

    saved = json.loads(insert_connection.call_args.kwargs["connection"])
    assert saved["schemas"] == schemas
    trigger_ingest.assert_called_once()


def test_update_snowflake_keypair_does_not_restore_stored_password() -> None:
    stored = _snowflake_connection(account="old-account")
    with (
        patch.object(service, "_stored_connection", return_value=stored),
        patch.object(service, "is_vault_configured", return_value=False),
        patch.object(service, "insert_connection") as insert_connection,
        patch.object(service, "_refresh_connection_caches"),
        patch.object(service, "trigger_ingest"),
    ):
        updated = service.update_connection(
            database_name="database",
            connection=_snowflake_keypair_connection(account="new-account"),
        )

    assert updated["password"] == ""
    assert updated["private_key"]
    saved = json.loads(insert_connection.call_args.kwargs["connection"])
    assert saved["password"] == ""
    assert saved["private_key"]


def test_update_snowflake_password_does_not_restore_key_for_new_account() -> None:
    stored = {
        **_snowflake_connection(account="old-account", password=""),
        "private_key": "old-key",
        "private_key_passphrase": "old-passphrase",
    }
    with (
        patch.object(service, "_stored_connection", return_value=stored),
        patch.object(service, "is_vault_configured", return_value=False),
        patch.object(service, "insert_connection") as insert_connection,
        patch.object(service, "_refresh_connection_caches"),
        patch.object(service, "trigger_ingest"),
    ):
        updated = service.update_connection(
            database_name="database",
            connection=_snowflake_connection(
                account="new-account", password="fresh-password"
            ),
        )

    assert updated["password"] == "fresh-password"
    assert "private_key" not in updated
    assert "private_key_passphrase" not in updated
    saved = json.loads(insert_connection.call_args.kwargs["connection"])
    assert saved["password"] == "fresh-password"
    assert "private_key" not in saved
    assert "private_key_passphrase" not in saved


def test_test_connection_requires_stored_key_passphrase_for_new_account() -> None:
    stored = _snowflake_keypair_connection(
        account="old-account", private_key_passphrase="stored-passphrase"
    )
    incoming = _snowflake_keypair_connection(
        account="new-account",
        private_key="new-private-key",
        private_key_passphrase="",
    )

    updated = service._with_stored_secrets(
        incoming,
        stored,
    )

    assert updated["private_key"] == "new-private-key"


def test_test_connection_requires_a_passphrase_for_an_encrypted_key() -> None:
    stored = _snowflake_keypair_connection(
        account="old-account", private_key_passphrase="stored-passphrase"
    )
    incoming = _snowflake_keypair_connection(
        account="new-account",
        private_key="-----BEGIN ENCRYPTED PRIVATE KEY-----\nnew-key\n",
        private_key_passphrase="",
    )

    with pytest.raises(ValueError, match="private key passphrase is not reused"):
        service._with_stored_secrets(
            incoming,
            stored,
        )


def test_test_connection_requires_a_kyuubi_password_for_uploaded_truststores() -> None:
    stored = _kyuubi_connection()
    incoming = {
        **stored,
        "host": "new-hive.example.com",
        "truststore": "",
        "truststore_file": "base64-keystore",
        "truststore_password": "",
    }

    with pytest.raises(ValueError, match="truststore password is not reused"):
        service._with_stored_secrets(
            incoming,
            stored,
        )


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
    "stored",
    [
        {
            "type": "postgres",
            "host": "db.example.com",
            "port": "5432",
            "user": "analyst",
            "password": "secret",
            "database": "database",
        },
        {
            "type": "mysql",
            "host": "db.example.com",
            "port": "3306",
            "user": "analyst",
            "password": "secret",
            "database": "database",
        },
        {
            "type": "oracle",
            "host": "db.example.com",
            "port": "1521",
            "user": "HR",
            "password": "secret",
            "database": "database",
        },
    ],
    ids=["postgres", "mysql", "oracle"],
)
def test_update_and_test_connection_both_require_password_on_host_change(
    stored: dict[str, object],
) -> None:
    edited = {**stored, "host": "other.example.com", "password": ""}
    with (
        patch.object(service, "_stored_connection", return_value=stored),
        patch.object(service, "insert_connection") as insert_connection,
    ):
        with pytest.raises(ValueError, match="password is not reused"):
            service.test_connection(edited, replacing="database")
        with pytest.raises(ValueError, match="password is not reused"):
            service.update_connection(database_name="database", connection=edited)

    insert_connection.assert_not_called()


def test_update_sql_server_reports_missing_host_instead_of_endpoint_change() -> None:
    stored = _mssql_connection()
    incomplete = {key: value for key, value in stored.items() if key != "host"}
    with (
        patch.object(service, "_stored_connection", return_value=stored),
        patch.object(service, "insert_connection") as insert_connection,
        pytest.raises(ValueError, match=r"(?i)host") as exc_info,
    ):
        service.update_connection(database_name="main", connection=incomplete)

    assert "cannot be changed" not in str(exc_info.value)
    insert_connection.assert_not_called()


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
            service, "_stored_connection", return_value=_snowflake_connection()
        ),
        patch.object(service, "is_vault_configured", return_value=False),
        patch.object(service, "clear_connection") as clear_connection,
        patch.object(service, "_refresh_connection_caches"),
        patch.object(service, "trigger_reset") as trigger_reset,
    ):
        result = service.delete_connection("database")

    clear_connection.assert_called_once_with(database_name="database")
    trigger_reset.assert_called_once_with("database")
    assert result == {"database_name": "database"}


def test_delete_connection_removes_the_vault_secret_before_the_row() -> None:
    """`list_connections` prefers a Vault secret over the row, so clearing the
    row first would resurrect the connection if the secret delete then failed."""
    calls: list[str] = []

    with (
        patch.object(
            service, "_stored_connection", return_value=_snowflake_connection()
        ),
        patch.object(service, "is_vault_configured", return_value=True),
        patch.object(
            service, "delete_secrets", side_effect=lambda *_: calls.append("vault")
        ),
        patch.object(
            service, "clear_connection", side_effect=lambda **_: calls.append("row")
        ),
        patch.object(service, "_refresh_connection_caches"),
        patch.object(service, "trigger_reset"),
    ):
        service.delete_connection("database")

    assert calls == ["vault", "row"]


def test_delete_connection_reports_an_unknown_database_as_missing() -> None:
    with (
        patch.object(service, "_stored_connection", return_value=None),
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


@pytest.mark.parametrize("connection_type", ["mssql", "sqlserver"])
@pytest.mark.parametrize("vault", [False, True], ids=["catalog", "vault"])
def test_create_sql_server_rejects_an_existing_catalog_database(
    connection_type: str, vault: bool
) -> None:
    """A leftover or upload-created catalog row must not be silently attached."""
    with (
        patch.object(service, "_database_already_connected", return_value=False),
        patch.object(
            service, "find_catalog_name_for_connection", return_value="shop"
        ) as find_db,
        patch.object(service, "is_vault_configured", return_value=vault),
        patch.object(service, "write_secret") as write_secret,
        patch.object(service, "insert_connection") as insert_connection,
        patch.object(service, "_refresh_connection_caches") as refresh_caches,
        patch.object(service, "trigger_ingest") as trigger_ingest,
        pytest.raises(ValueError, match="catalog database named 'shop' already exists"),
    ):
        service.create_connection(
            connection=_mssql_connection(type=connection_type, database="Shop")
        )

    find_db.assert_called_once_with("Shop")
    write_secret.assert_not_called()
    insert_connection.assert_not_called()
    refresh_caches.assert_not_called()
    trigger_ingest.assert_not_called()


def test_create_sql_server_checks_catalog_database_after_acquiring_scope_lock() -> None:
    existing: str | None = None

    @contextmanager
    def upload_creates_scope(database_name: str) -> Iterator[None]:
        nonlocal existing
        assert database_name == "Shop"
        existing = "shop"
        yield

    with (
        patch.object(service, "hold_scope", upload_creates_scope),
        patch.object(service, "_database_already_connected", return_value=False),
        patch.object(
            service, "find_catalog_name_for_connection", side_effect=lambda _: existing
        ),
        patch.object(service, "write_secret") as write_secret,
        patch.object(service, "insert_connection") as insert_connection,
        patch.object(service, "trigger_ingest") as trigger_ingest,
        pytest.raises(ValueError, match="catalog database named 'shop' already exists"),
    ):
        service.create_connection(connection=_mssql_connection(database="Shop"))

    write_secret.assert_not_called()
    insert_connection.assert_not_called()
    trigger_ingest.assert_not_called()


def test_create_sql_server_succeeds_when_catalog_database_is_absent() -> None:
    connection = _mssql_connection(database="Shop")
    with (
        patch.object(service, "_database_already_connected", return_value=False),
        patch.object(
            service, "find_catalog_name_for_connection", return_value=None
        ) as find_db,
        patch.object(service, "is_vault_configured", return_value=False),
        patch.object(service, "insert_connection") as insert_connection,
        patch.object(service, "_refresh_connection_caches") as refresh_caches,
        patch.object(service, "trigger_ingest") as trigger_ingest,
    ):
        service.create_connection(connection=connection)

    find_db.assert_called_once_with("Shop")
    insert_connection.assert_called_once()
    refresh_caches.assert_called_once_with()
    saved = json.loads(insert_connection.call_args.kwargs["connection"])
    trigger_ingest.assert_called_once_with(
        {"database": "Shop", "scope_version": saved["scope_version"]}
    )


def test_test_connection_rejects_new_sql_server_when_catalog_database_exists() -> None:
    with (
        patch.object(service, "_database_already_connected", return_value=False),
        patch.object(
            service, "find_catalog_name_for_connection", return_value="shop"
        ) as find_db,
        patch.object(service, "create_connector") as create_connector,
        pytest.raises(ValueError, match="catalog database named 'shop' already exists"),
    ):
        service.test_connection(_mssql_connection(database="Shop"))

    find_db.assert_called_once_with("Shop")
    create_connector.assert_not_called()


@pytest.mark.parametrize("vault", [False, True], ids=["catalog", "vault"])
def test_create_connection_trims_database_and_type_consistently(vault: bool) -> None:
    locked: list[str] = []

    @contextmanager
    def record_lock(database_name: str) -> Iterator[None]:
        locked.append(database_name)
        yield

    with (
        patch.object(service, "hold_scope", record_lock),
        patch.object(service, "list_connections", return_value=[]),
        patch.object(
            service, "find_catalog_name_for_connection", return_value=None
        ) as find_db,
        patch.object(service, "is_vault_configured", return_value=vault),
        patch.object(service, "write_secret") as write_secret,
        patch.object(service, "insert_connection") as insert_connection,
        patch.object(service, "_refresh_connection_caches"),
        patch.object(service, "trigger_ingest") as trigger_ingest,
    ):
        created = service.create_connection(
            connection=_mssql_connection(type=" mssql ", database=" Shop ")
        )

    assert locked == ["Shop"]
    find_db.assert_called_once_with("Shop")
    assert created["database"] == "Shop"
    assert created["type"] == "mssql"
    assert insert_connection.call_args.kwargs["database_name"] == "Shop"
    if vault:
        write_secret.assert_called_once()
        secret_name, secret_payload = write_secret.call_args.args
        assert secret_name == "Shop"
        assert secret_payload["database"] == "Shop"
        assert secret_payload["type"] == "mssql"
    else:
        saved = json.loads(insert_connection.call_args.kwargs["connection"])
        assert saved["database"] == "Shop"
        assert saved["type"] == "mssql"
    ingested = trigger_ingest.call_args.args[0]
    assert ingested == {
        "database": "Shop",
        "scope_version": created["scope_version"],
    }
    assert "password" not in ingested
    assert "user" not in ingested


@pytest.mark.parametrize("database", [None, "", "   "])
def test_create_connection_rejects_missing_or_blank_database(
    database: str | None,
) -> None:
    with (
        patch.object(service, "insert_connection") as insert_connection,
        pytest.raises(ValueError, match="Database name is required"),
    ):
        service.create_connection(connection=_mssql_connection(database=database))

    insert_connection.assert_not_called()


def test_create_sql_server_padded_database_rejects_existing_connection() -> None:
    with (
        patch.object(
            service,
            "list_connections",
            return_value=[_mssql_connection(database="shop")],
        ),
        patch.object(service, "insert_connection") as insert_connection,
        pytest.raises(ValueError, match="already exists"),
    ):
        service.create_connection(connection=_mssql_connection(database=" Shop "))

    insert_connection.assert_not_called()


@pytest.mark.parametrize("padded_type", [" mssql ", "\tsqlserver\n"])
def test_sql_server_endpoint_guard_trims_stored_and_incoming_type(
    padded_type: str,
) -> None:
    stored = _mssql_connection(type=padded_type)
    edited = _mssql_connection(
        type=padded_type, host="other.example.test", password="fresh-password"
    )
    with pytest.raises(ValueError, match="SQL Server connection's host or port"):
        service._validate_sql_server_endpoint(edited, stored)

    with pytest.raises(ValueError, match="SQL Server connection's host or port"):
        service._validate_sql_server_endpoint({**edited, "type": "postgres"}, stored)

    with (
        patch.object(service, "_stored_connection", return_value=stored),
        patch.object(service, "create_connector") as create_connector,
        patch.object(service, "insert_connection") as insert_connection,
    ):
        with pytest.raises(ValueError, match="SQL Server connection's host or port"):
            service.test_connection(edited, replacing="main")
        with pytest.raises(ValueError, match="SQL Server connection's host or port"):
            service.update_connection(database_name="main", connection=edited)

    create_connector.assert_not_called()
    insert_connection.assert_not_called()


def test_admission_rejects_casefold_colliding_database_name() -> None:
    """Names indistinguishable under casefold must not both be admitted."""
    with (
        patch.object(
            service,
            "list_connections",
            return_value=[_mssql_connection(database="straße")],
        ),
        patch.object(service, "create_connector") as create_connector,
        patch.object(service, "insert_connection") as insert_connection,
    ):
        with pytest.raises(ValueError, match="already exists"):
            service.test_connection(_mssql_connection(database="STRASSE"))
        with pytest.raises(ValueError, match="already exists"):
            service.create_connection(connection=_mssql_connection(database="STRASSE"))

    create_connector.assert_not_called()
    insert_connection.assert_not_called()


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


@pytest.mark.parametrize("field,value", [("host", ""), ("port", "bad")])
def test_invalid_stored_sql_server_endpoint_requires_recreation(
    field: str, value: str
) -> None:
    with (
        patch.object(
            service,
            "_stored_connection",
            return_value=_mssql_connection(**{field: value}),
        ),
        patch.object(service, "create_connector") as connect,
        pytest.raises(ValueError, match="saved SQL Server endpoint is invalid"),
    ):
        service.test_connection(_mssql_connection(password=""), replacing="main")
    connect.assert_not_called()


@pytest.mark.parametrize(
    ("stored", "changes", "label"),
    [
        (
            _snowflake_keypair_connection(),
            {"account": "other", "private_key": ""},
            "private key",
        ),
        (_fabric_connection(), {"host": "other", "password": ""}, "client secret"),
        (
            {"type": "bigquery", "credentials_json": "{}"},
            {"auth_mode": "other", "credentials_json": ""},
            "service account JSON",
        ),
    ],
)
def test_credential_error_names_the_missing_secret(
    stored: dict[str, object], changes: dict[str, object], label: str
) -> None:
    with pytest.raises(ValueError, match=label):
        service._with_stored_secrets({**stored, **changes}, stored)


@pytest.mark.parametrize(
    ("saved", "incoming"), [("strasse", "straße"), ("straße", "STRASSE")]
)
def test_sql_server_rejects_folded_catalog_only_names(
    saved: str, incoming: str
) -> None:
    from auto_ontology.dal import connections, scope_lock

    assert scope_lock._scope_key(saved) == scope_lock._scope_key(incoming)
    with (
        patch.object(connections, "store") as store,
        patch.object(service, "_database_already_connected", return_value=False),
        patch.object(service, "create_connector") as connect,
        pytest.raises(ValueError, match="catalog database named"),
    ):
        store.return_value.query_read.return_value = [{"name": saved}]
        service.test_connection(_mssql_connection(database=incoming))
    connect.assert_not_called()


def test_scope_version_is_server_managed_and_stripped_from_public_payload() -> None:
    from auto_ontology.server.connections.router import _serialize_connection

    stored_payloads: list[dict[str, object]] = []

    def fake_insert(*, connection: str, database_name: str) -> dict[str, object]:
        stored_payloads.append(json.loads(connection))
        return {"name": database_name}

    with (
        patch.object(service, "_database_already_connected", return_value=False),
        patch.object(service, "find_catalog_name_for_connection", return_value=None),
        patch.object(service, "is_vault_configured", return_value=False),
        patch.object(service, "insert_connection", side_effect=fake_insert),
        patch.object(service, "_refresh_connection_caches"),
        patch.object(service, "trigger_ingest"),
    ):
        created = service.create_connection(
            connection=_mssql_connection(schemas=["hidden"], scope_version="forged")
        )

    assert created["scope_version"] != "forged"
    assert isinstance(created["scope_version"], str) and created["scope_version"]
    assert "scope_version" not in _serialize_connection(created)["connection"]

    # Credential-only edit keeps the saved scope_version and allows blank password reuse.
    with (
        patch.object(service, "_stored_connection", return_value=dict(created)),
        patch.object(service, "is_vault_configured", return_value=False),
        patch.object(service, "insert_connection", side_effect=fake_insert),
        patch.object(service, "_refresh_connection_caches"),
        patch.object(service, "trigger_ingest") as trigger_ingest,
    ):
        rotated = service.update_connection(
            database_name="main",
            connection=_mssql_connection(password="new-secret", schemas=["hidden"]),
        )
    assert rotated["scope_version"] == created["scope_version"]
    trigger_ingest.assert_not_called()

    # Widening the schema allowlist stamps a new scope_version and triggers re-ingest.
    with (
        patch.object(service, "_stored_connection", return_value=dict(rotated)),
        patch.object(service, "is_vault_configured", return_value=False),
        patch.object(service, "insert_connection", side_effect=fake_insert),
        patch.object(service, "_refresh_connection_caches"),
        patch.object(service, "trigger_ingest") as trigger_ingest,
    ):
        widened = service.update_connection(
            database_name="main",
            connection=_mssql_connection(password="", schemas=[]),
        )
    assert widened["scope_version"] != rotated["scope_version"]
    trigger_ingest.assert_called_once()

    # Changing the SQL Server login (without changing filters) also stamps a
    # new scope_version so the old login cannot erase the new login's catalog.
    with (
        patch.object(service, "_stored_connection", return_value=dict(widened)),
        patch.object(service, "is_vault_configured", return_value=False),
        patch.object(service, "insert_connection", side_effect=fake_insert),
        patch.object(service, "_refresh_connection_caches"),
        patch.object(service, "trigger_ingest") as trigger_ingest,
    ):
        reassigned = service.update_connection(
            database_name="main",
            connection=_mssql_connection(
                user="other-reader", password="other-password", schemas=[]
            ),
        )
    assert reassigned["scope_version"] != widened["scope_version"]
    trigger_ingest.assert_not_called()


def test_ingestion_proxy_trigger_ingest_never_sends_credentials() -> None:
    from unittest.mock import MagicMock

    from auto_ontology.server.ingestion import proxy

    response = MagicMock()
    with patch.object(proxy.httpx, "post", return_value=response) as post:
        proxy.trigger_ingest(
            _mssql_connection(
                database="Shop",
                user="sa_reader",
                password="top-secret-password",
                scope_version="rev-42",
            )
        )

    post.assert_called_once()
    sent = post.call_args.kwargs["json"]
    assert sent == {"database": "Shop", "scope_version": "rev-42"}
    assert "password" not in sent
    assert "user" not in sent
