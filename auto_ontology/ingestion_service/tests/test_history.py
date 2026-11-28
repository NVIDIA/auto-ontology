# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Semantic compilation history.

The table is declared in :mod:`auto_ontology.dal.schema` and created by a migration, like
every other Auto Ontology table. It used to create itself at service startup instead,
which is worth remembering only because this module must not go back to it: a
`public` table the schema does not declare reads as drift to Alembic, and
autogenerate proposes ``drop_table`` for it (see ``include_object`` in
``alembic/env.py``). ``test_the_module_does_not_create_its_own_table`` is that
rule, written down.
"""

from __future__ import annotations

import inspect
from datetime import UTC, datetime
from typing import Any

import pytest

pytest.importorskip("sqlalchemy")

from sqlalchemy import CheckConstraint, create_engine, event, text  # noqa: E402
from sqlalchemy.exc import OperationalError  # noqa: E402

from auto_ontology.dal import schema as s  # noqa: E402
from auto_ontology.dal import session  # noqa: E402
from auto_ontology.ingestion_service import history  # noqa: E402


def test_the_module_does_not_create_its_own_table() -> None:
    """Creating it here would put it back outside the schema's source of truth."""
    assert "CREATE TABLE" not in inspect.getsource(history).upper()


def test_status_values_come_from_the_check_constraint() -> None:
    """One definition, imported — not two that agree today.

    A write of a value the constraint doesn't permit fails at runtime, so these
    being the same object is what keeps the writer honest.
    """
    assert history.RUN_SUCCEEDED is s.RUN_SUCCEEDED
    assert history.RUN_FAILED is s.RUN_FAILED
    assert history._VALID_OUTCOMES == {s.RUN_SUCCEEDED, s.RUN_FAILED}


def test_the_check_constraint_permits_exactly_those_values() -> None:
    """The constraint is written as SQL text, so it can drift from the values."""
    # Selected by type, not by name: the schema's naming convention rewrites
    # "status_value" into "ck_semantic_compilation_history_status_value".
    constraint = next(
        c
        for c in s.semantic_compilation_history.constraints
        if isinstance(c, CheckConstraint)
    )
    condition = str(constraint.sqltext)
    for value in (s.RUN_SUCCEEDED, s.RUN_FAILED):
        assert f"'{value}'" in condition
    # NULL is the third permitted state — an unfinished pass — and dropping it
    # from the constraint would make `record_run_start` fail on insert.
    assert "IS NULL" in condition.upper()


def test_status_reads_reuse_the_dal_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    try:
        url = session.sqlalchemy_url()
    except KeyError:
        pytest.skip("Postgres credentials not configured")
    engine = create_engine(
        url,
        pool_size=1,
        max_overflow=0,
        connect_args={"connect_timeout": 3, "options": "-c timezone=UTC"},
    )
    physical_connections = 0

    @event.listens_for(engine, "connect")
    def count_connection(_dbapi_connection: Any, _connection_record: Any) -> None:
        nonlocal physical_connections
        physical_connections += 1

    insert = text("""
        INSERT INTO semantic_compilation_history (id, started_at, finished_at, status)
        VALUES (:id, :started_at, :finished_at, :status)
    """)
    started = datetime(2026, 1, 1, tzinfo=UTC)
    earlier = datetime(2026, 1, 2, tzinfo=UTC)
    latest = datetime(2026, 1, 3, tzinfo=UTC)
    monkeypatch.setattr(session, "_engine", engine)
    try:
        try:
            with engine.begin() as conn:
                conn.execute(
                    text("""
                        CREATE TEMP TABLE semantic_compilation_history (
                            LIKE public.semantic_compilation_history INCLUDING CONSTRAINTS
                        )
                    """)
                )
                conn.execute(
                    insert,
                    {
                        "id": 1,
                        "started_at": started,
                        "finished_at": None,
                        "status": None,
                    },
                )
        except OperationalError as exc:
            pytest.skip(f"Postgres unavailable: {exc}")

        assert history.get_last_successful_run() is None
        assert history.get_last_failure_if_most_recent() is None

        with engine.begin() as conn:
            conn.execute(
                insert,
                {
                    "id": 2,
                    "started_at": started,
                    "finished_at": earlier,
                    "status": history.RUN_FAILED,
                },
            )
        assert history.get_last_failure_if_most_recent() == earlier.isoformat()

        with engine.begin() as conn:
            conn.execute(
                insert,
                {
                    "id": 3,
                    "started_at": started,
                    "finished_at": latest,
                    "status": history.RUN_SUCCEEDED,
                },
            )
        assert history.get_last_successful_run() == latest.isoformat()
        assert history.get_last_failure_if_most_recent() is None
        assert physical_connections == 1
    finally:
        engine.dispose()


def test_status_reads_tolerate_pool_failure(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def unreachable_engine() -> None:
        raise TimeoutError("pool checkout failed")

    monkeypatch.setattr(history, "get_engine", unreachable_engine)
    assert history.get_last_successful_run() is None
    assert history.get_last_failure_if_most_recent() is None
    assert "Failed to read last successful semantic compilation run" in caplog.text
    assert "Failed to read last failed semantic compilation run" in caplog.text
