# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``has_secret`` tells a missing secret from a Vault that could not answer."""

from __future__ import annotations

from unittest.mock import MagicMock

import hvac
import pytest

from auto_ontology.connectors import vault


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    client = MagicMock()
    monkeypatch.setattr(vault, "is_vault_configured", lambda: True)
    monkeypatch.setattr(vault, "get_client", lambda: client)
    return client


def test_a_stored_secret_is_found(client: MagicMock) -> None:
    client.secrets.kv.v1.read_secret.return_value = {"data": {"connection": "{}"}}

    assert vault.has_secret("sales")


def test_a_missing_secret_is_not(client: MagicMock) -> None:
    client.secrets.kv.v1.read_secret.side_effect = hvac.exceptions.InvalidPath()

    assert not vault.has_secret("sales")


def test_a_failed_lookup_raises_instead_of_reading_as_missing(
    client: MagicMock,
) -> None:
    client.secrets.kv.v1.read_secret.side_effect = hvac.exceptions.VaultDown()

    with pytest.raises(hvac.exceptions.VaultDown):
        vault.has_secret("sales")


def test_a_login_that_finds_no_path_is_not_a_missing_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def login() -> MagicMock:
        raise hvac.exceptions.InvalidPath()

    monkeypatch.setattr(vault, "is_vault_configured", lambda: True)
    monkeypatch.setattr(vault, "get_client", login)

    with pytest.raises(hvac.exceptions.InvalidPath):
        vault.has_secret("sales")


def test_without_vault_nothing_is_stored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(vault, "is_vault_configured", lambda: False)

    assert not vault.has_secret("sales")


def test_read_secret_strict_raises_on_failed_lookup(client: MagicMock) -> None:
    client.secrets.kv.v1.read_secret.side_effect = hvac.exceptions.VaultDown()

    with pytest.raises(hvac.exceptions.VaultDown):
        vault.read_secret_strict("sales")


def test_read_secret_strict_missing_secret_is_none(client: MagicMock) -> None:
    client.secrets.kv.v1.read_secret.side_effect = hvac.exceptions.InvalidPath()

    assert vault.read_secret_strict("sales") is None


def test_read_secret_strict_login_failure_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A login answering InvalidPath is a failed lookup, not a missing secret."""

    def login() -> MagicMock:
        raise hvac.exceptions.InvalidPath()

    monkeypatch.setattr(vault, "is_vault_configured", lambda: True)
    monkeypatch.setattr(vault, "get_client", login)

    with pytest.raises(hvac.exceptions.InvalidPath):
        vault.read_secret_strict("sales")


def test_read_secret_still_swallows_failure(client: MagicMock) -> None:
    """Existing callers keep the forgiving read: failure reads as no secret."""
    client.secrets.kv.v1.read_secret.side_effect = hvac.exceptions.VaultDown()

    assert vault.read_secret("sales") == ""


def test_read_secrets_strict_logs_in_once(
    client: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Per-turn revalidation reads the whole store: one login, not one per row."""
    logins: list[bool] = []
    monkeypatch.setattr(vault, "get_client", lambda: logins.append(True) or client)
    client.secrets.kv.v1.read_secret.return_value = {
        "data": {"connection": '{"database": "sales"}'}
    }

    secrets = vault.read_secrets_strict(["sales", "hr", "mart"])

    assert logins == [True]
    assert secrets == {
        "sales": {"database": "sales"},
        "hr": {"database": "sales"},
        "mart": {"database": "sales"},
    }
