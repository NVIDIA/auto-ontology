# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Where a Slack token is kept, with Vault and the connection row replaced."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from typing import Any

import pytest

from auto_ontology.conversations import slack_token


class FakeVault:
    def __init__(self, configured: bool) -> None:
        self.configured = configured
        self.secrets: dict[str, dict[str, str]] = {}

    def is_vault_configured(self) -> bool:
        return self.configured

    def write_secret(self, path: str, secret: dict[str, str]) -> None:
        self.secrets[path] = secret

    def read_secret(self, path: str) -> dict[str, str] | str:
        return self.secrets.get(path, "") if self.configured else ""

    def delete_secrets(self, path: str) -> None:
        self.secrets.pop(path, None)


@pytest.fixture
def rows(monkeypatch: pytest.MonkeyPatch) -> dict[str, str | None]:
    kept: dict[str, str | None] = {}
    monkeypatch.setattr(slack_token.slack_dal, "set_token", kept.__setitem__)
    monkeypatch.setattr(slack_token.slack_dal, "read_token", kept.get)
    monkeypatch.setattr(
        slack_token.slack_dal, "connection_lock", lambda _name: nullcontext()
    )
    return kept


def _vault(monkeypatch: pytest.MonkeyPatch, configured: bool) -> FakeVault:
    fake = FakeVault(configured)
    monkeypatch.setattr(slack_token, "vault", fake)
    return fake


def test_with_vault_the_token_is_only_in_vault(
    monkeypatch: pytest.MonkeyPatch, rows: dict[str, Any]
) -> None:
    vault = _vault(monkeypatch, configured=True)
    assert slack_token.store_token("nvidia", "xoxb-1") is True
    assert vault.secrets["slack-nvidia"] == {"token": "xoxb-1"}
    assert rows["nvidia"] is None
    assert slack_token.read_token("nvidia") == "xoxb-1"


def test_without_vault_the_token_is_kept_on_the_row_with_a_warning(
    monkeypatch: pytest.MonkeyPatch,
    rows: dict[str, Any],
    caplog: pytest.LogCaptureFixture,
) -> None:
    _vault(monkeypatch, configured=False)
    with caplog.at_level(logging.WARNING):
        assert slack_token.store_token("nvidia", "xoxb-1") is False
    assert rows["nvidia"] == "xoxb-1"
    assert "unencrypted" in caplog.text
    assert "xoxb-1" not in caplog.text
    assert slack_token.read_token("nvidia") == "xoxb-1"


def test_a_token_on_the_row_moves_to_vault_once_vault_is_configured(
    monkeypatch: pytest.MonkeyPatch, rows: dict[str, Any]
) -> None:
    vault = _vault(monkeypatch, configured=False)
    slack_token.store_token("nvidia", "xoxb-1")
    vault.configured = True
    assert slack_token.read_token("nvidia") == "xoxb-1"
    assert vault.secrets["slack-nvidia"] == {"token": "xoxb-1"}
    assert rows["nvidia"] is None


def test_a_failed_move_to_vault_keeps_the_token_on_the_row(
    monkeypatch: pytest.MonkeyPatch,
    rows: dict[str, Any],
    caplog: pytest.LogCaptureFixture,
) -> None:
    vault = _vault(monkeypatch, configured=False)
    slack_token.store_token("nvidia", "xoxb-1")
    vault.configured = True

    def down(_path: str, _secret: dict[str, str]) -> None:
        raise RuntimeError("vault down")

    monkeypatch.setattr(vault, "write_secret", down)
    with caplog.at_level(logging.WARNING):
        assert slack_token.read_token("nvidia") == "xoxb-1"
    assert rows["nvidia"] == "xoxb-1"
    assert "xoxb-1" not in caplog.text


@pytest.mark.parametrize("meanwhile", [None, "xoxb-new"])
def test_a_move_does_not_outlive_a_disconnect_or_replace_a_new_token(
    monkeypatch: pytest.MonkeyPatch, rows: dict[str, Any], meanwhile: str | None
) -> None:
    """The row changed while the move waited: disconnected, or connected again."""
    vault = _vault(monkeypatch, configured=False)
    slack_token.store_token("nvidia", "xoxb-old")
    vault.configured = True

    @contextmanager
    def lock(_name: str) -> Iterator[None]:
        rows["nvidia"] = meanwhile
        yield

    monkeypatch.setattr(slack_token.slack_dal, "connection_lock", lock)
    slack_token.read_token("nvidia")
    assert "slack-nvidia" not in vault.secrets
    assert rows["nvidia"] == meanwhile


def test_a_move_that_reached_vault_but_not_the_row_is_finished_on_read(
    monkeypatch: pytest.MonkeyPatch, rows: dict[str, Any]
) -> None:
    vault = _vault(monkeypatch, configured=True)
    vault.secrets["slack-nvidia"] = {"token": "xoxb-1"}
    rows["nvidia"] = "xoxb-1"
    assert slack_token.read_token("nvidia") == "xoxb-1"
    assert rows["nvidia"] is None


def test_a_token_stored_after_a_disconnect_without_vault_wins_over_vault(
    monkeypatch: pytest.MonkeyPatch, rows: dict[str, Any]
) -> None:
    """Disconnected while Vault was down, connected again: Vault has the old token."""
    vault = _vault(monkeypatch, configured=True)
    vault.secrets["slack-nvidia"] = {"token": "xoxb-old"}
    rows["nvidia"] = "xoxb-new"
    assert slack_token.read_token("nvidia") == "xoxb-new"
    assert vault.secrets["slack-nvidia"] == {"token": "xoxb-new"}
    assert rows["nvidia"] is None


def test_a_row_that_cannot_be_cleared_still_reads_the_vault_token(
    monkeypatch: pytest.MonkeyPatch,
    rows: dict[str, Any],
    caplog: pytest.LogCaptureFixture,
) -> None:
    vault = _vault(monkeypatch, configured=True)
    vault.secrets["slack-nvidia"] = {"token": "xoxb-1"}
    rows["nvidia"] = "xoxb-1"

    def down(_name: str, _token: str | None) -> None:
        raise RuntimeError("database down")

    monkeypatch.setattr(slack_token.slack_dal, "set_token", down)
    with caplog.at_level(logging.WARNING):
        assert slack_token.read_token("nvidia") == "xoxb-1"
    assert rows["nvidia"] == "xoxb-1"
    assert "xoxb-1" not in caplog.text


@pytest.mark.parametrize(
    ("name", "reserved"),
    [("slack", True), ("Slack-nvidia", True), ("slackers", False), ("sales", False)],
)
def test_database_names_that_would_meet_a_slack_token_are_reserved(
    name: str, reserved: bool
) -> None:
    assert slack_token.is_reserved_name(name) is reserved


def test_a_connection_with_no_token_reads_none(
    monkeypatch: pytest.MonkeyPatch, rows: dict[str, Any]
) -> None:
    _vault(monkeypatch, configured=True)
    assert slack_token.read_token("nvidia") is None
