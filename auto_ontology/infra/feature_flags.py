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
from auto_ontology.utils.model_config import resolve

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


# Written by the PII Detection toggle on Settings > Management. Opt-in: ingest does not classify columns
# until an admin turns the toggle on.
PII_DETECTION_ENABLED_KEY = "pii_detection_enabled"

CONVERSATION_BRIEFING_ENABLED_KEY = "conversation_briefing_enabled"
CONVERSATION_STANDING_REQUESTS_ENABLED_KEY = "conversation_standing_requests_enabled"
CONVERSATION_SUMMARY_COVERAGE_ENABLED_KEY = "conversation_summary_coverage_enabled"
CONVERSATION_ANSWER_SHAPE_ENABLED_KEY = "conversation_answer_shape_enabled"
CONVERSATION_CONTRADICTION_ASK_ENABLED_KEY = "conversation_contradiction_ask_enabled"
CONVERSATION_ANSWER_DETAIL_ENABLED_KEY = "conversation_answer_detail_enabled"

# Whether the chat agent searches conversation memory, and whether graph
# building checks its edges back against the turns they came from.
CONVERSATION_ENABLED_KEY = "conversation_enabled"

# Whether app chats become conversation memory for the database that answered them.
APP_CONVERSATION_ENABLED_KEY = "app_conversation_enabled"
SLACK_CONVERSATION_ENABLED_KEY = "slack_conversation_enabled"

# Written by the SQL Query Timeout field on Settings > Management: how long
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


def is_memory_source_enabled(key: str) -> bool:
    """Whether the memory source behind *key* is on, under Conversation Memory.

    Memory nothing recalls is model calls for nothing, and it would be built
    without the check against its turns that Conversation Memory turns on.
    """
    return is_flag_enabled(CONVERSATION_ENABLED_KEY) and is_flag_enabled(key)


def is_conversation_briefing_enabled() -> bool:
    """Whether an episode that searches conversations is briefed on them first.

    The briefing is derived from the transcripts and never from the question:
    how to read a transcript in which work arrives as a paste rather than as
    a claim, and the tools that list the subjects the graph holds, outline
    it, and read the dated notes written when the graph is built.

    On by its registry default, unlike the opt-in flags above: an episode
    that does not search conversations never sees any of it. Turned off, the
    graph build also stops writing the notes, which saves their model calls.
    """
    return is_flag_enabled(CONVERSATION_BRIEFING_ENABLED_KEY)


def is_conversation_standing_requests_enabled() -> bool:
    """Whether an episode that searches conversations sees the user's requests.

    Every preference the graph holds, in the system prompt, because a request
    about how to answer shares no words with the questions it governs and a
    search never returns it. On by its registry default for the reason the
    briefing is: an episode that does not search conversations never sees it.
    """
    return is_flag_enabled(CONVERSATION_STANDING_REQUESTS_ENABLED_KEY)


def is_conversation_summary_coverage_enabled() -> bool:
    """Whether a summary of past conversations covers every topic it can see.

    On, reading the notes without dates returns the detailed notes for the
    whole conversation, a summary submitted soon after them is sent back once
    to search what they show, the reading rules ask for every topic with its
    reasons, and an answer written as text on the last turn is kept. On by
    its registry default; a summary reads several times the context it would
    otherwise.
    """
    return is_flag_enabled(CONVERSATION_SUMMARY_COVERAGE_ENABLED_KEY)


def is_conversation_answer_shape_enabled() -> bool:
    """Whether answers about past conversations follow the shape rules.

    On, a list of a set number of things in order spans the whole
    conversation and stops at the number asked for. On by its registry
    default: on BEAM 100K it moved event ordering from 0.71 to 0.78-0.81
    under Mastra's judge and from 0.78 to 0.82 under BEAM's, with no ability
    falling beyond what a second answer run moves on its own.
    """
    return is_flag_enabled(CONVERSATION_ANSWER_SHAPE_ENABLED_KEY)


def is_conversation_contradiction_ask_enabled() -> bool:
    """Whether a contradiction in past conversations ends with a question.

    On, an answer to whether the user ever did something they both claimed
    and denied quotes both and asks which is correct; off, it answers as it
    otherwise would. Off by its registry default: judges disagree on which
    of the two a contradiction question is owed.
    """
    return is_flag_enabled(CONVERSATION_CONTRADICTION_ASK_ENABLED_KEY)


#: Readers that, given the same tools and finding as much, write a fraction of
#: what they found: gpt-4.1-mini's median answer on BEAM 100K was 78 words to
#: Claude Opus's 221. Matched on the end of the model name, so a provider prefix
#: such as ``azure/openai/`` or a dated version suffix does not hide it.
_BRIEF_READERS = ("gpt-4.1-mini",)


def is_conversation_answer_detail_enabled() -> bool:
    """Whether answers about past conversations give every detail found.

    On, an answer spells out each relevant name, figure, date, step and
    reason the search returned instead of summarizing them. A stored or
    environment decision wins; without one it follows the reader model, on
    for one in :data:`_BRIEF_READERS` and otherwise the registry default,
    off, because a reader that already writes everything out gains nothing.
    """
    key = CONVERSATION_ANSWER_DETAIL_ENABLED_KEY
    stored = _read_stored_flag(key)
    if stored is not None:
        return stored
    from_env = _read_env_flag(get_flag(key).env)
    if from_env is not None:
        return from_env
    reader = resolve("REASONING", "MODEL").lower()
    if any(reader.rsplit("/", 1)[-1].startswith(name) for name in _BRIEF_READERS):
        return True
    return get_flag(key).default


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

    Read per statement, so a change on Settings > Management applies to the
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
