# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Where a Slack connection's bot token is kept, and how to get it back.

The token arrives only through the API, never from the environment. It is a
credential, so Vault holds it, as it holds a database connection's password,
under ``slack-<connection name>``, a name no database connection may take
(:func:`is_reserved_name`). Where Vault is not configured it is kept on
the connection's row instead, unencrypted, as a database connection's
credentials are then; that is logged as a warning and the connection says so
(``token_in_database``), so it is a known trade-off rather than a silent one.

Nothing here logs or returns a token to a caller that did not ask for it, and
the one function that reads it is for the sync and the connection test.
"""

from __future__ import annotations

import logging

from auto_ontology.connectors import vault
from auto_ontology.dal import slack as slack_dal

__all__ = [
    "delete_token",
    "is_reserved_name",
    "read_token",
    "store_token",
    "vault_path",
]

logger = logging.getLogger(__name__)

_TOKEN_KEY = "token"


def vault_path(connection_name: str) -> str:
    """The Vault path of a connection's token."""
    return f"slack-{connection_name}"


def store_token(connection_name: str, token: str) -> bool:
    """Keep *token* for the connection. Returns whether it went to Vault.

    Without Vault it is kept on the connection's row, which must exist.
    """
    if vault.is_vault_configured():
        vault.write_secret(vault_path(connection_name), {_TOKEN_KEY: token})
        slack_dal.set_token(connection_name, None)
        return True
    logger.warning(
        "Vault is not configured: the Slack bot token of connection %r is kept "
        "unencrypted in the database. It moves to Vault once Vault is configured.",
        connection_name,
    )
    slack_dal.set_token(connection_name, token)
    return False


def read_token(connection_name: str) -> str | None:
    """The token for a connection, from Vault and then the connection's row.

    A token on the row is moved to Vault the first time it is read with Vault
    configured, so configuring Vault later is all it takes to secure it. A move
    that fails keeps the row's copy and is tried again on the next read; one
    that wrote Vault but not the row is finished by clearing the row then.

    A row token that differs from Vault's is the newer one: it was stored
    while Vault was not configured, after a disconnect that could not reach
    Vault to delete the old token.
    """
    secret = vault.read_secret(vault_path(connection_name))
    stored = secret.get(_TOKEN_KEY) if isinstance(secret, dict) else None
    token = slack_dal.read_token(connection_name)
    if stored and token == stored:
        try:
            slack_dal.set_token(connection_name, None)
        except Exception:
            logger.warning(
                "Could not clear the database copy of the Slack bot token of "
                "connection %r; it is tried again on the next read.",
                connection_name,
                exc_info=True,
            )
        return stored
    if stored and not token:
        return stored
    if token and vault.is_vault_configured():
        try:
            _move_to_vault(connection_name, token)
        except Exception:
            logger.warning(
                "Could not move the Slack bot token of connection %r to Vault; "
                "it stays in the database for now.",
                connection_name,
                exc_info=True,
            )
    return token


def _move_to_vault(connection_name: str, token: str) -> None:
    """Move *token* from the row to Vault, unless the row changed since it was read.

    A disconnect or a new connection under the name in between has the row
    no longer holding *token*, and writing it then would bring a removed
    token back or replace the new one.
    """
    with slack_dal.connection_lock(connection_name):
        if slack_dal.read_token(connection_name) == token:
            store_token(connection_name, token)


def is_reserved_name(database_name: str) -> bool:
    """Whether a database connection may not be called *database_name*.

    Database credentials and Slack tokens share one Vault namespace, keyed by
    name, so a database called ``slack-<name>`` would overwrite a token; and
    ``slack`` is the scope Slack memory is filed under.
    """
    name = database_name.lower()
    return name == "slack" or name.startswith("slack-")


def delete_token(connection_name: str) -> None:
    """Remove a connection's token from Vault; the row's copy goes with the row."""
    if vault.is_vault_configured():
        vault.delete_secrets(vault_path(connection_name))
