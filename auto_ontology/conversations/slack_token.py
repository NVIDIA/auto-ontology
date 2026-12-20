# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Where a Slack connection's bot token is kept, and how to get it back.

The token is a credential, so it is never in the catalog: Vault holds it, as it
holds a database connection's password, under ``slack-<connection name>``.
Where Vault is not configured (local development) the token is read from the
environment, ``SLACK_BOT_TOKEN_<NAME>`` with the name upper-cased and every
other character an underscore, so a developer needs no Vault to try a
connection.

Nothing here logs or returns a token to a caller that did not ask for it, and
the one function that reads it is for the sync and the connection test.
"""

from __future__ import annotations

import os
import re

from auto_ontology.connectors import vault

__all__ = ["delete_token", "env_name", "read_token", "store_token", "vault_path"]

_TOKEN_KEY = "token"


def vault_path(connection_name: str) -> str:
    """The Vault path of a connection's token."""
    return f"slack-{connection_name}"


def env_name(connection_name: str) -> str:
    """The environment variable that stands in for Vault in development."""
    return "SLACK_BOT_TOKEN_" + re.sub(r"[^A-Za-z0-9]", "_", connection_name).upper()


def store_token(connection_name: str, token: str) -> bool:
    """Keep *token* in Vault. Returns whether it was kept.

    ``False`` when Vault is not configured, in which case the token is not
    stored anywhere and the connection only works while its environment
    variable is set. The caller says so rather than pretending.
    """
    if not vault.is_vault_configured():
        return False
    vault.write_secret(vault_path(connection_name), {_TOKEN_KEY: token})
    return True


def read_token(connection_name: str) -> str | None:
    """The token for a connection, from Vault and then the environment."""
    secret = vault.read_secret(vault_path(connection_name))
    if isinstance(secret, dict):
        token = secret.get(_TOKEN_KEY)
        if token:
            return token
    return os.environ.get(env_name(connection_name)) or None


def delete_token(connection_name: str) -> None:
    """Remove a connection's token from Vault. A no-op without Vault."""
    if vault.is_vault_configured():
        vault.delete_secrets(vault_path(connection_name))
