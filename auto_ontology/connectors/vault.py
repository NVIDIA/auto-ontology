# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HashiCorp Vault access for UI-managed database connection secrets.

Connection credentials are stored in Vault keyed by catalog database name. This
module is the single place that reads/writes those secrets; callers should treat
a missing or unreachable Vault as "no secret" rather than an error.

This module performs no import-time side effects (it does not load ``.env``);
entrypoints are responsible for loading the environment before use.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Iterable
import hvac

logger = logging.getLogger(__name__)


class SecretDecodeError(ValueError):
    """Vault answered, but the secret contents cannot be decoded.

    Distinct from a failed lookup: the record is known-bad, so callers
    drop exactly that record instead of treating the store as unreadable
    and refusing unrelated work.
    """


REQUIRED_VAULT_ENV_VARS = (
    "VAULT_ADDR",
    "VAULT_NAMESPACE",
    "VAULT_ROLE_ID",
    "VAULT_SECRET_ID",
)


def is_vault_configured() -> bool:
    """Return True if the user provided all required Vault env vars.

    Warn on partial configuration (some but not all set), which is almost
    always a misconfiguration that would otherwise silently disable Vault.
    """
    missing = [var for var in REQUIRED_VAULT_ENV_VARS if not os.environ.get(var)]
    if missing and len(missing) < len(REQUIRED_VAULT_ENV_VARS):
        logger.warning(
            "Vault is partially configured; ignoring Vault and treating "
            "connections as unencrypted. Missing env vars: %s",
            ", ".join(missing),
        )
    return not missing


def get_client() -> hvac.Client:
    addr = os.environ["VAULT_ADDR"]
    auth_mount = os.environ.get("VAULT_AUTH_MOUNT", "approle/nvdcs/dc1")
    try:
        client = hvac.Client(
            url=addr,
            namespace=os.environ["VAULT_NAMESPACE"],
        )
        client.auth.approle.login(
            role_id=os.environ["VAULT_ROLE_ID"],
            secret_id=os.environ["VAULT_SECRET_ID"],
            mount_point=auth_mount,
        )
    except Exception:
        logger.exception(
            "Failed to authenticate to Vault at %s (auth_mount=%s)", addr, auth_mount
        )
        raise
    logger.debug("Authenticated to Vault at %s (auth_mount=%s)", addr, auth_mount)
    return client


def write_secret(database_name: str, secret: dict[str, str]) -> None:
    mount_point = os.environ.get("VAULT_KV_MOUNT", "auto-ontology")
    try:
        client = get_client()
        client.secrets.kv.v1.create_or_update_secret(
            path=database_name,
            secret={"connection": json.dumps(secret)},
            mount_point=mount_point,
        )
    except Exception:
        logger.exception(
            "Failed to write Vault secret for database %r (mount=%s)",
            database_name,
            mount_point,
        )
        raise
    logger.info(
        "Wrote Vault secret for database %r (mount=%s)", database_name, mount_point
    )


def read_secret_strict(database_name: str) -> dict[str, str] | None:
    """The stored connection, or ``None`` when Vault holds no secret.

    Unlike :func:`read_secret`, a lookup that fails raises instead of
    reading as no secret, following :func:`has_secret`: a caller deciding
    which credentials may run must not take a Vault outage for "nothing is
    stored there". Only a genuinely missing secret returns ``None``.
    """
    if not is_vault_configured():
        return None
    # get_client is outside the read try in _read_secret_strict: an AppRole
    # login answering 404 raises InvalidPath too, and that is a failed
    # lookup, not a missing secret.
    return _read_secret_strict(get_client(), database_name)


def read_secrets_strict(
    database_names: Iterable[str],
) -> dict[str, dict[str, str] | None]:
    """Strict-read many secrets with one Vault login.

    The chat path revalidates the whole store every turn; logging in per
    connection would multiply that cost by the number of catalog rows.
    """
    names = list(database_names)
    if not names or not is_vault_configured():
        return {name: None for name in names}
    client = get_client()
    return {name: _read_secret_strict(client, name) for name in names}


def read_secrets_partial(
    database_names: Iterable[str],
) -> tuple[dict[str, dict[str, str] | None], set[str], set[str]]:
    """Read many secrets with one login, isolating per-name failures.

    Returns ``(secrets, failed_names, corrupt_names)``. A failed login
    still raises: then nothing was read, and reporting every name as
    individually failed would hide a whole-store outage behind per-record
    handling. A name whose own lookup fails lands in ``failed_names``;
    a secret Vault returned but that cannot be decoded lands in
    ``corrupt_names``, so callers can drop exactly that record instead
    of vetoing unrelated ones.
    """
    names = list(database_names)
    if not names or not is_vault_configured():
        return {name: None for name in names}, set(), set()
    client = get_client()
    secrets: dict[str, dict[str, str] | None] = {}
    failed: set[str] = set()
    corrupt: set[str] = set()
    for name in names:
        try:
            secrets[name] = _read_secret_strict(client, name)
        except SecretDecodeError:
            logger.error("Vault secret for database %r cannot be decoded", name)
            corrupt.add(name)
        except Exception:
            logger.exception("Failed to read Vault secret for database %r", name)
            failed.add(name)
    return secrets, failed, corrupt


def _read_secret_strict(
    client: hvac.Client, database_name: str
) -> dict[str, str] | None:
    mount_point = os.environ.get("VAULT_KV_MOUNT", "auto-ontology")
    try:
        response = client.secrets.kv.v1.read_secret(
            path=database_name,
            mount_point=mount_point,
        )
    except hvac.exceptions.InvalidPath:
        return None
    try:
        decoded = json.loads(response["data"]["connection"])
    except (KeyError, TypeError, ValueError) as exc:
        raise SecretDecodeError(
            f"Vault secret for database {database_name!r} cannot be decoded"
        ) from exc
    if not isinstance(decoded, dict) or not decoded:
        # Known-bad, empty/falsy values included: returning one as the secret
        # would read as "no secret" downstream and revive the legacy
        # catalog copy behind it.
        raise SecretDecodeError(
            f"Vault secret for database {database_name!r} is not a connection object"
        )
    return decoded


def read_secret(database_name: str) -> dict[str, str] | str:
    try:
        return read_secret_strict(database_name) or ""
    except Exception:
        mount_point = os.environ.get("VAULT_KV_MOUNT", "auto-ontology")
        logger.warning(
            "Could not read Vault secret for database %r (mount=%s); "
            "treating as no secret",
            database_name,
            mount_point,
            exc_info=True,
        )
        return ""


def has_secret(database_name: str) -> bool:
    """Whether Vault holds a connection for *database_name*.

    Unlike :func:`read_secret`, a lookup that fails raises instead of reading
    as no secret: a caller deciding whether a database may be deleted must not
    take a Vault outage for "nothing is stored there".
    """
    if not is_vault_configured():
        return False
    mount_point = os.environ.get("VAULT_KV_MOUNT", "auto-ontology")
    # Outside the try: an AppRole login answering 404 raises InvalidPath too,
    # and that is a failed lookup, not a missing secret.
    client = get_client()
    try:
        client.secrets.kv.v1.read_secret(path=database_name, mount_point=mount_point)
    except hvac.exceptions.InvalidPath:
        return False
    return True


def delete_secrets(database_name: str | None = None) -> None:
    """Delete a single secret if database_name is given, otherwise delete all."""
    if not is_vault_configured():
        return

    client = get_client()
    mount_point = os.environ.get("VAULT_KV_MOUNT", "auto-ontology")

    def delete(path: str) -> None:
        try:
            client.secrets.kv.v1.delete_secret(path=path, mount_point=mount_point)
        except Exception:
            logger.exception(
                "Failed to delete Vault secret %r (mount=%s)", path, mount_point
            )
            raise
        logger.info("Deleted Vault secret %r (mount=%s)", path, mount_point)

    if database_name:
        delete(database_name)
        return

    try:
        # Use GET with ?list=true instead of the LIST HTTP verb, which the
        # Vault endpoint/proxy rejects ("Unsupported HTTP method").
        response = client.adapter.get(
            f"v1/{mount_point}",
            params={"list": "true"},
        )
        keys = response["data"]["keys"]
    except hvac.exceptions.InvalidPath:
        # Nothing stored under this mount.
        logger.info("No secrets found under mount %r.", mount_point)
        return
    except Exception:
        logger.exception("Failed to list Vault secrets under mount %r", mount_point)
        raise

    logger.info("Deleting %d Vault secret(s) under mount %r", len(keys), mount_point)
    for key in keys:
        delete(key)
