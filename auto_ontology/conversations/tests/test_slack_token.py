# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Where a Slack token is kept, with Vault and the connection row replaced."""

from __future__ import annotations

import logging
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


def test_a_connection_with_no_token_reads_none(
    monkeypatch: pytest.MonkeyPatch, rows: dict[str, Any]
) -> None:
    _vault(monkeypatch, configured=True)
    assert slack_token.read_token("nvidia") is None
