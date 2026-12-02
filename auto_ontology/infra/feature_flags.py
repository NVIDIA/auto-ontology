# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read instance-wide settings from the frontend's ``configurations`` table.

The frontend owns that key/value table through Prisma; the Python services read
it directly with psycopg so they can gate behaviour without a frontend
round-trip. Flag values are the strings ``"true"`` / ``"false"``; numeric
settings are stored as decimal integer strings.

A flag is resolved from three places, first decision wins: the Postgres row,
then an environment variable, then the default recorded in the registry
(``feature_flags.json``). Call ``is_flag_enabled``; it takes a call-site
``default=`` only for a fallback the registry can't know.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path

import psycopg

from auto_ontology.infra.postgres import FRONTEND_SCHEMA, get_postgres_connection_string

logger = logging.getLogger(__name__)

# The registry of boolean flags and their defaults lives in feature_flags.json
# next to this module. It is the single source of truth: the frontend's
# ``lib/featureFlags.generated.ts`` is generated from it by
# ``dev_tools/generate_frontend_feature_flags.py`` and CI fails on drift.
REGISTRY_PATH = Path(__file__).with_name("feature_flags.json")
_KEY_PATTERN = re.compile(r"^[a-z][a-z0-9_]*_enabled$")
_ENV_TRUE = {"1", "true", "yes", "on"}
_ENV_FALSE = {"0", "false", "no", "off"}


@dataclass(frozen=True)
class FeatureFlag:
    """One registered boolean flag.

    ``category`` is the sheet's "Flow" column (for example
    ``"Structured - population"``); ``group`` is the narrower step group.
    """

    key: str
    name: str
    group: str
    category: str
    description: str
    default: bool

    @property
    def env(self) -> str:
        """Env var consulted when Postgres holds no decision.

        Always the key in upper case: the frontend derives the same name with
        ``key.toUpperCase()`` instead of shipping a lookup table.
        """
        return self.key.upper()


def load_registry(path: Path = REGISTRY_PATH) -> dict[str, FeatureFlag]:
    """Parse and validate the registry file, keyed by flag key."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    flags: dict[str, FeatureFlag] = {}
    for entry in raw["flags"]:
        flag = FeatureFlag(
            key=entry["key"],
            name=entry["name"],
            group=entry["group"],
            category=entry["category"],
            description=entry["description"],
            default=entry["default"],
        )
        if not _KEY_PATTERN.match(flag.key):
            raise ValueError(f"Invalid feature flag key {flag.key!r}")
        if not isinstance(flag.category, str) or not flag.category.strip():
            raise ValueError(f"Feature flag {flag.key!r} needs a non-empty category")
        if not isinstance(flag.default, bool):
            raise ValueError(f"Feature flag {flag.key!r} default must be a boolean")
        if flag.key in flags:
            raise ValueError(f"Duplicate feature flag key {flag.key!r}")
        flags[flag.key] = flag
    return flags


FEATURE_FLAGS: dict[str, FeatureFlag] = load_registry()


def get_flag(key: str) -> FeatureFlag:
    """Return the registered flag for *key*; unknown keys are a programming error."""
    try:
        return FEATURE_FLAGS[key]
    except KeyError:
        raise KeyError(f"Unregistered feature flag {key!r}") from None


def is_flag_enabled(key: str) -> bool:
    """Whether the registered flag *key* is on.

    Checked in order, first decision wins:

    1. Postgres: a stored ``"true"``/``"false"`` in ``configurations``.
    2. Environment: the flag's env var (its key in upper case) set to a
       true/false value (``1/true/yes/on`` or ``0/false/no/off``).
    3. The default recorded in the registry.

    A missing row, unreadable DB, unset env var or junk value in either place
    is "no decision" and moves on to the next source. There is no call-site
    default: the registry is the only place a flag's default lives.
    """
    flag = get_flag(key)
    stored = _read_stored_flag(key)
    if stored is not None:
        return stored
    from_env = _read_env_flag(flag.env)
    if from_env is not None:
        return from_env
    return flag.default


def _read_env_flag(name: str) -> bool | None:
    """Return the boolean in env var *name*, or ``None`` if unset or unrecognised."""
    raw = os.environ.get(name)
    if raw is None:
        return None
    value = raw.strip().lower()
    if value in _ENV_TRUE:
        return True
    if value in _ENV_FALSE:
        return False
    if value:
        logger.warning("Env var %s holds unrecognised value %r; ignoring it", name, raw)
    return None


# Written by the PII Settings tab. Opt-in: ingest does not classify columns
# until an admin turns the toggle on.
PII_DETECTION_ENABLED_KEY = "pii_detection_enabled"

# Whether conversation graph building checks its edges back against the turns
# they came from. Opt-in by its registry default: it is extra model calls on
# every build, and an instance that has never chosen pays for nothing it did
# not ask for.
CONVERSATION_VERIFY_ENABLED_KEY = "conversation_verify_enabled"

# Written by the SQL Query Timeout field on Settings > Agent Settings: how long
# a statement the text-to-SQL agent issues may run before it is cancelled. An
# instance without the frontend never writes the row and gets the default.
SQL_QUERY_TIMEOUT_SECONDS_KEY = "sql_query_timeout_seconds"
DEFAULT_SQL_QUERY_TIMEOUT_SECONDS = 30
# Mirrored by the frontend's input bounds; a stored value outside them is
# treated like junk rather than clamped, so both sides agree on what it means.
MIN_SQL_QUERY_TIMEOUT_SECONDS = 1
MAX_SQL_QUERY_TIMEOUT_SECONDS = 3600


def _read_configuration_row(key: str) -> tuple[object, ...] | None:
    """Return the ``(value,)`` row for *key*, or ``None`` if it is absent."""
    with psycopg.connect(get_postgres_connection_string(), connect_timeout=3) as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"SELECT value FROM {FRONTEND_SCHEMA}.configurations WHERE key = %s",
                (key,),
            )
            return cur.fetchone()


def read_configuration_flag(key: str, *, default: bool) -> bool:
    """Return the boolean value of *key*, or *default* when it cannot be read."""
    stored = _read_stored_flag(key)
    return default if stored is None else stored


def _read_stored_flag(key: str) -> bool | None:
    """Return the stored boolean for *key*, or ``None`` when there is no decision.

    Best-effort by design: any DB error (including the table not existing yet,
    which is the case before the frontend's first migration) counts as no
    decision rather than raising, so a missing or unreachable config never
    crashes a service at startup.
    """
    try:
        row = _read_configuration_row(key)
    except Exception:
        logger.exception("Failed to read %s; treating it as unset", key)
        return None

    if not row:
        return None
    # Only the two values the frontend writes count as a decision. Anything
    # else -- an empty string, "1", "yes", a hand-edited or seeded row -- is no
    # decision, because the alternative is a silent disagreement with the
    # frontend, which reads such a row the same way.
    value = str(row[0]).strip().lower()
    if value == "true":
        return True
    if value == "false":
        return False
    logger.warning(
        "Configuration %s holds unrecognised value %r; ignoring it", key, row[0]
    )
    return None


def is_pii_detection_enabled() -> bool:
    """Whether ingest may classify catalog columns and attach the ``PII`` tag.

    Opt-in by its registry default, so an instance that has never touched
    Settings > PII Settings never classifies on its own. Read per ingest, so a
    change applies to the next database without a restart.
    """
    return is_flag_enabled(PII_DETECTION_ENABLED_KEY)


def is_conversation_verify_enabled() -> bool:
    """Whether building a conversation graph checks its edges against its turns.

    The one pass that reads an *edge* back against the text it was extracted
    from -- every other pass compares nodes -- and the only one that can catch
    a relation the transcript does not state. It is cheap relative to the
    build, roughly ten calls for a hundred turns, because an edge carries the
    turns it came from and so is checked against a few hundred characters
    rather than the transcript.

    Opt-in nonetheless, because it does not only report: edges their own turns
    contradict are dropped before the write. An instance that has not chosen
    gets the graph its extractor produced, which is what every build predating
    this toggle produced.

    Read per build, so a change applies to the next one without a restart.
    Callers that pin ``verify`` explicitly bypass this entirely -- a measured
    rebuild must not change behaviour because a row changed.
    """
    return is_flag_enabled(CONVERSATION_VERIFY_ENABLED_KEY)


def read_configuration_int(
    key: str, *, default: int, minimum: int, maximum: int
) -> int:
    """Return the integer value of *key*, or *default* when it cannot be used.

    Best-effort in the same way as :func:`read_configuration_flag`: a DB error,
    a missing row, a non-integer value or one outside ``[minimum, maximum]``
    all fall back to *default*.
    """
    try:
        row = _read_configuration_row(key)
    except Exception:
        logger.exception("Failed to read %s; falling back to %s", key, default)
        return default

    if not row:
        return default
    try:
        value = int(str(row[0]).strip())
    except ValueError:
        value = None
    if value is not None and minimum <= value <= maximum:
        return value
    logger.warning(
        "Configuration %s holds unusable value %r; using default %s",
        key,
        row[0],
        default,
    )
    return default


def get_sql_query_timeout_seconds() -> int:
    """How long one agent-issued SQL statement may run, in seconds.

    Read per statement, so a change on Settings > Agent Settings applies to the
    next query without a restart. Defaults to
    :data:`DEFAULT_SQL_QUERY_TIMEOUT_SECONDS` when the frontend has never
    written the setting, including deployments that run without it.
    """
    return read_configuration_int(
        SQL_QUERY_TIMEOUT_SECONDS_KEY,
        default=DEFAULT_SQL_QUERY_TIMEOUT_SECONDS,
        minimum=MIN_SQL_QUERY_TIMEOUT_SECONDS,
        maximum=MAX_SQL_QUERY_TIMEOUT_SECONDS,
    )
