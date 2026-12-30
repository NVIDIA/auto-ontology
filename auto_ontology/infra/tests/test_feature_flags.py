# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for reading instance-wide feature flags."""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import pytest

from auto_ontology.infra import feature_flags
from auto_ontology.infra.feature_flags import (
    PII_DETECTION_ENABLED_KEY,
    get_sql_query_timeout_seconds,
    is_flag_enabled,
    read_configuration_flag,
    read_configuration_int,
)


class _Cursor:
    def __init__(self, row: tuple[Any, ...] | None) -> None:
        self._row = row
        self.executed: list[tuple[str, tuple[Any, ...]]] = []

    def execute(self, sql: str, params: tuple[Any, ...]) -> None:
        self.executed.append((sql, params))

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._row

    def __enter__(self) -> "_Cursor":
        return self

    def __exit__(self, *args: object) -> None:
        return None


class _Connection:
    def __init__(self, cursor: _Cursor) -> None:
        self._cursor = cursor

    def cursor(self) -> _Cursor:
        return self._cursor

    def __enter__(self) -> "_Connection":
        return self

    def __exit__(self, *args: object) -> None:
        return None


@pytest.fixture(autouse=True)
def _isolate_flag_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Drop every flag's env var before each test.

    A developer shell often exports these. A missing row must still resolve to
    the registry default, and an explicit ``setenv`` in a test still wins
    because it runs after this fixture.
    """
    for flag in feature_flags.FEATURE_FLAGS.values():
        monkeypatch.delenv(flag.env, raising=False)


@contextmanager
def _patched(
    monkeypatch: pytest.MonkeyPatch, row: tuple[Any, ...] | None
) -> Iterator[_Cursor]:
    cursor = _Cursor(row)
    monkeypatch.setattr(
        feature_flags, "get_postgres_connection_string", lambda: "postgres://stub"
    )
    monkeypatch.setattr(
        feature_flags.psycopg, "connect", lambda *a, **k: _Connection(cursor)
    )
    yield cursor


@pytest.mark.parametrize(
    ("stored", "expected"),
    [
        ("true", True),
        ("TRUE", True),
        (" true ", True),
        ("false", False),
        ("FALSE", False),
    ],
)
def test_stored_value_wins_over_the_default(
    monkeypatch: pytest.MonkeyPatch, stored: str, expected: bool
) -> None:
    # Casing and stray whitespace must not flip a flag; the frontend writes
    # lowercase, but nothing stops an operator editing the row by hand.
    with _patched(monkeypatch, (stored,)):
        assert read_configuration_flag("k", default=not expected) is expected


@pytest.mark.parametrize("stored", ["", "1", "yes", "null", "  "])
def test_unrecognised_value_falls_back_to_the_default(
    monkeypatch: pytest.MonkeyPatch, stored: str
) -> None:
    """Must agree with the frontend, which reads opt-out flags as != 'false'.

    Treating junk as False would render the toggle ON while the backend
    silently stopped probing -- the divergence the route comment rules out.
    """
    with _patched(monkeypatch, (stored,)):
        assert read_configuration_flag("k", default=True) is True
        assert read_configuration_flag("k", default=False) is False


def test_distinct_probing_survives_a_junk_row(monkeypatch: pytest.MonkeyPatch) -> None:
    with _patched(monkeypatch, ("",)):
        assert is_flag_enabled("distinct_value_probing_enabled") is (
            feature_flags.get_flag("distinct_value_probing_enabled").default
        )


def test_missing_row_falls_back_to_the_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _patched(monkeypatch, None):
        assert read_configuration_flag("k", default=True) is True
        assert read_configuration_flag("k", default=False) is False


def test_db_error_falls_back_to_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    # Before the frontend's first migration the table does not exist. That must
    # not crash a service at startup, and must not silently flip an opt-out
    # flag to off.
    def _boom(*args: object, **kwargs: object) -> None:
        raise RuntimeError("relation does not exist")

    monkeypatch.setattr(
        feature_flags, "get_postgres_connection_string", lambda: "postgres://stub"
    )
    monkeypatch.setattr(feature_flags.psycopg, "connect", _boom)

    assert read_configuration_flag("k", default=True) is True
    assert read_configuration_flag("k", default=False) is False


def test_distinct_probing_uses_the_registry_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _patched(monkeypatch, None) as cursor:
        result = is_flag_enabled("distinct_value_probing_enabled")
    assert result is feature_flags.get_flag("distinct_value_probing_enabled").default
    assert cursor.executed[0][1] == ("distinct_value_probing_enabled",)


def test_distinct_probing_honours_an_explicit_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _patched(monkeypatch, ("false",)):
        assert is_flag_enabled("distinct_value_probing_enabled") is False


def test_pii_detection_uses_the_registry_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An instance that has never touched the toggle gets the registry default."""
    with _patched(monkeypatch, None) as cursor:
        assert (
            is_flag_enabled(PII_DETECTION_ENABLED_KEY)
            is feature_flags.get_flag("pii_detection_enabled").default
        )
    assert cursor.executed[0][1] == ("pii_detection_enabled",)


def test_pii_detection_honours_an_explicit_true(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _patched(monkeypatch, ("true",)):
        assert is_flag_enabled(PII_DETECTION_ENABLED_KEY) is True


def test_pii_detection_honours_an_explicit_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _patched(monkeypatch, ("false",)):
        assert is_flag_enabled(PII_DETECTION_ENABLED_KEY) is False


def test_pii_detection_survives_a_junk_row(monkeypatch: pytest.MonkeyPatch) -> None:
    with _patched(monkeypatch, ("",)):
        assert (
            is_flag_enabled(PII_DETECTION_ENABLED_KEY)
            is feature_flags.get_flag("pii_detection_enabled").default
        )


@pytest.mark.parametrize(
    ("conversation", "source", "expected"),
    [(True, True, True), (False, True, False), (True, False, False)],
)
def test_a_memory_source_needs_conversation_memory_too(
    monkeypatch: pytest.MonkeyPatch, conversation: bool, source: bool, expected: bool
) -> None:
    on = {"conversation_enabled": conversation, "slack_conversation_enabled": source}
    monkeypatch.setattr(feature_flags, "is_flag_enabled", lambda key: on[key])
    assert (
        feature_flags.is_memory_source_enabled("slack_conversation_enabled") is expected
    )


def test_conversation_briefing_is_registered_and_on_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("CONVERSATION_BRIEFING_ENABLED", raising=False)
    with _patched(monkeypatch, None) as cursor:
        assert feature_flags.is_conversation_briefing_enabled() is True
    assert feature_flags.get_flag("conversation_briefing_enabled").default is True
    assert cursor.executed[0][1] == ("conversation_briefing_enabled",)


def test_conversation_briefing_can_be_turned_off_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CONVERSATION_BRIEFING_ENABLED", "false")
    with _patched(monkeypatch, None):
        assert feature_flags.is_conversation_briefing_enabled() is False


def test_conversation_standing_requests_are_registered_and_on_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("CONVERSATION_STANDING_REQUESTS_ENABLED", raising=False)
    with _patched(monkeypatch, None) as cursor:
        assert feature_flags.is_conversation_standing_requests_enabled() is True
    assert (
        feature_flags.get_flag("conversation_standing_requests_enabled").default is True
    )
    assert cursor.executed[0][1] == ("conversation_standing_requests_enabled",)


def test_conversation_standing_requests_can_be_turned_off_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CONVERSATION_STANDING_REQUESTS_ENABLED", "false")
    with _patched(monkeypatch, None):
        assert feature_flags.is_conversation_standing_requests_enabled() is False


def test_conversation_summary_coverage_is_registered_on_and_settable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("CONVERSATION_SUMMARY_COVERAGE_ENABLED", raising=False)
    with _patched(monkeypatch, None) as cursor:
        assert feature_flags.is_conversation_summary_coverage_enabled() is True
    assert cursor.executed[0][1] == ("conversation_summary_coverage_enabled",)

    monkeypatch.setenv("CONVERSATION_SUMMARY_COVERAGE_ENABLED", "false")
    with _patched(monkeypatch, None):
        assert feature_flags.is_conversation_summary_coverage_enabled() is False


@pytest.mark.parametrize(
    ("stored", "expected"),
    [("45", 45), (" 45 ", 45), ("1", 1), ("3600", 3600)],
)
def test_sql_query_timeout_honours_a_stored_value(
    monkeypatch: pytest.MonkeyPatch, stored: str, expected: int
) -> None:
    with _patched(monkeypatch, (stored,)) as cursor:
        assert get_sql_query_timeout_seconds() == expected
    assert cursor.executed[0][1] == ("sql_query_timeout_seconds",)


@pytest.mark.parametrize("stored", ["", "abc", "1.5", "0", "-5", "3601"])
def test_unusable_int_falls_back_to_the_default(
    monkeypatch: pytest.MonkeyPatch, stored: str
) -> None:
    with _patched(monkeypatch, (stored,)):
        assert read_configuration_int("k", default=30, minimum=1, maximum=3600) == 30


def test_sql_query_timeout_defaults_to_30_seconds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An instance running without the frontend never writes the row."""
    with _patched(monkeypatch, None):
        assert get_sql_query_timeout_seconds() == 30


_TABLE_SQL = "table_sql_attributes_enabled"
_FK_VALIDATION = "semantic_fk_validation_enabled"


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("TABLE_SQL_ATTRIBUTES_ENABLED", "SEMANTIC_FK_VALIDATION_ENABLED"):
        monkeypatch.delenv(name, raising=False)


def test_table_sql_attributes_use_the_registry_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    with _patched(monkeypatch, None):
        assert is_flag_enabled(_TABLE_SQL) is feature_flags.get_flag(_TABLE_SQL).default


@pytest.mark.parametrize(
    ("value", "expected"),
    [("true", True), (" TRUE ", True), ("1", True), ("yes", True), ("false", False)],
)
def test_table_sql_attributes_read_the_env_var(
    monkeypatch: pytest.MonkeyPatch, value: str, expected: bool
) -> None:
    _clear_env(monkeypatch)
    monkeypatch.setenv("TABLE_SQL_ATTRIBUTES_ENABLED", value)
    with _patched(monkeypatch, None):
        assert is_flag_enabled(_TABLE_SQL) is expected


def test_table_sql_attributes_unrecognised_env_value_means_the_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    monkeypatch.setenv("TABLE_SQL_ATTRIBUTES_ENABLED", "maybe")
    with _patched(monkeypatch, None):
        assert is_flag_enabled(_TABLE_SQL) is feature_flags.get_flag(_TABLE_SQL).default


def test_a_stored_value_beats_the_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_env(monkeypatch)
    monkeypatch.setenv("TABLE_SQL_ATTRIBUTES_ENABLED", "false")
    with _patched(monkeypatch, ("true",)):
        assert is_flag_enabled(_TABLE_SQL) is True


def test_semantic_fk_validation_defaults_to_the_registry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    with _patched(monkeypatch, None):
        assert (
            is_flag_enabled(_FK_VALIDATION)
            is feature_flags.get_flag(_FK_VALIDATION).default
        )


@pytest.mark.parametrize(("value", "expected"), [("true", True), ("false", False)])
def test_semantic_fk_validation_reads_the_env_var(
    monkeypatch: pytest.MonkeyPatch, value: str, expected: bool
) -> None:
    _clear_env(monkeypatch)
    monkeypatch.setenv("SEMANTIC_FK_VALIDATION_ENABLED", value)
    with _patched(monkeypatch, None):
        assert is_flag_enabled(_FK_VALIDATION) is expected


def test_registry_loads_and_every_default_is_a_bool() -> None:
    assert feature_flags.FEATURE_FLAGS
    for key, flag in feature_flags.FEATURE_FLAGS.items():
        assert flag.key == key
        assert isinstance(flag.default, bool)


def test_registry_covers_the_flags_that_predate_it() -> None:
    for key in (
        "semantic_compilation_enabled",
        "distinct_value_probing_enabled",
        "visualization_enabled",
    ):
        assert key in feature_flags.FEATURE_FLAGS


def test_unknown_flag_is_an_error() -> None:
    with pytest.raises(KeyError):
        feature_flags.get_flag("no_such_flag_enabled")


@pytest.mark.parametrize("key", ["data_profiling_enabled", "pii_detection_enabled"])
@pytest.mark.parametrize("stored", ["true", "false"])
def test_is_flag_enabled_stored_value_beats_the_registry_default(
    monkeypatch: pytest.MonkeyPatch, key: str, stored: str
) -> None:
    with _patched(monkeypatch, (stored,)) as cursor:
        assert is_flag_enabled(key) is (stored == "true")
    assert cursor.executed[0][1] == (key,)


@pytest.mark.parametrize("key", ["data_profiling_enabled", "pii_detection_enabled"])
def test_is_flag_enabled_missing_row_uses_the_registry_default(
    monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    with _patched(monkeypatch, None):
        assert is_flag_enabled(key) is feature_flags.get_flag(key).default


@pytest.mark.parametrize(("stored", "env"), [("true", "false"), ("false", "true")])
def test_postgres_beats_the_env_var(
    monkeypatch: pytest.MonkeyPatch, stored: str, env: str
) -> None:
    monkeypatch.setenv("PII_DETECTION_ENABLED", env)
    with _patched(monkeypatch, (stored,)):
        assert is_flag_enabled("pii_detection_enabled") is (stored == "true")


@pytest.mark.parametrize(
    ("env", "expected"),
    [("true", True), (" ON ", True), ("1", True), ("false", False), ("0", False)],
)
@pytest.mark.parametrize("row", [None, ("",)])
def test_env_var_beats_the_default_when_postgres_has_no_decision(
    monkeypatch: pytest.MonkeyPatch,
    env: str,
    expected: bool,
    row: tuple[Any, ...] | None,
) -> None:
    monkeypatch.setenv("PII_DETECTION_ENABLED", env)
    with _patched(monkeypatch, row):
        assert is_flag_enabled("pii_detection_enabled") is expected


@pytest.mark.parametrize("env", ["", "maybe"])
def test_unrecognised_env_var_falls_back_to_the_default(
    monkeypatch: pytest.MonkeyPatch, env: str
) -> None:
    monkeypatch.setenv("DATA_PROFILING_ENABLED", env)
    with _patched(monkeypatch, None):
        assert (
            is_flag_enabled("data_profiling_enabled")
            is feature_flags.get_flag("data_profiling_enabled").default
        )


def test_env_var_is_the_upper_case_key() -> None:
    for key, flag in feature_flags.FEATURE_FLAGS.items():
        assert flag.env == key.upper()


def test_is_flag_enabled_rejects_unregistered_keys() -> None:
    with pytest.raises(KeyError):
        is_flag_enabled("no_such_flag_enabled")


def _write_registry(tmp_path: Path, flags: list[dict[str, Any]]) -> Path:
    path = tmp_path / "flags.json"
    path.write_text(json.dumps({"flags": flags}))
    return path


def _entry(key: str = "x_enabled", default: Any = True) -> dict[str, Any]:
    return {
        "key": key,
        "name": "X",
        "group": "G",
        "category": "C",
        "description": "d",
        "default": default,
    }


@pytest.mark.parametrize(
    "flags",
    [
        [_entry(), _entry()],
        [_entry(key="BadKey")],
        [_entry(key="no_suffix")],
        [_entry(default="yes")],
        [{k: v for k, v in _entry().items() if k != "category"}],
        [{**_entry(), "category": "  "}],
    ],
)
def test_load_registry_rejects_malformed_entries(
    tmp_path: Path, flags: list[dict[str, Any]]
) -> None:
    with pytest.raises((ValueError, KeyError)):
        feature_flags.load_registry(_write_registry(tmp_path, flags))


def test_every_flag_has_a_category() -> None:
    categories = {flag.category for flag in feature_flags.FEATURE_FLAGS.values()}
    assert all(c.strip() for c in categories)
    # The sheet's Flow values, as the registry uses them.
    assert {"Structured - population", "Structured - Retrieval"} <= categories


def test_conversation_contradiction_ask_is_registered_and_off_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("CONVERSATION_CONTRADICTION_ASK_ENABLED", raising=False)
    with _patched(monkeypatch, None) as cursor:
        assert feature_flags.is_conversation_contradiction_ask_enabled() is False
    assert (
        feature_flags.get_flag("conversation_contradiction_ask_enabled").default
        is False
    )
    assert cursor.executed[0][1] == ("conversation_contradiction_ask_enabled",)


@pytest.mark.parametrize(
    ("reader", "expected"),
    [
        ("azure/openai/gpt-4.1-mini", True),
        ("gpt-4.1-mini-2025-04-14", True),
        ("azure/anthropic/claude-opus-5-5", False),
        ("azure/openai/gpt-4.1", False),
    ],
)
def test_conversation_answer_detail_follows_the_reader_without_a_decision(
    monkeypatch: pytest.MonkeyPatch, reader: str, expected: bool
) -> None:
    monkeypatch.delenv("CONVERSATION_ANSWER_DETAIL_ENABLED", raising=False)
    monkeypatch.setenv("REASONING_MODEL", reader)
    with _patched(monkeypatch, None):
        assert feature_flags.is_conversation_answer_detail_enabled() is expected


@pytest.mark.parametrize(("stored", "env"), [(("false",), None), (None, "false")])
def test_a_conversation_answer_detail_decision_overrides_the_reader(
    monkeypatch: pytest.MonkeyPatch, stored: tuple[str, ...] | None, env: str | None
) -> None:
    monkeypatch.setenv("REASONING_MODEL", "azure/openai/gpt-4.1-mini")
    if env is None:
        monkeypatch.delenv("CONVERSATION_ANSWER_DETAIL_ENABLED", raising=False)
    else:
        monkeypatch.setenv("CONVERSATION_ANSWER_DETAIL_ENABLED", env)
    with _patched(monkeypatch, stored):
        assert feature_flags.is_conversation_answer_detail_enabled() is False
