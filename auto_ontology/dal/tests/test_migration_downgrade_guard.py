# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Downgrading the semantic FK review revision must not silently drop reviews."""

from __future__ import annotations

import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[3]


def test_review_downgrade_refuses_without_acknowledging_data_loss() -> None:
    """Downgrading the review revision must not silently drop reviews.

    Runs against a scratch database so the shared fixture database is never
    downgraded under other tests. The downgrade loses reviewed method and
    attribution plus pending embedding-repair markers, so it refuses until
    the operator passes ``-x acknowledge_data_loss=1``; with the flag the
    edge and its evidence survive, and re-upgrading restores the columns.
    """
    import os
    import subprocess
    import sys
    import uuid

    if not os.environ.get("POSTGRES_USER") or not os.environ.get("POSTGRES_PASSWORD"):
        pytest.skip("POSTGRES_* not set")
    if os.environ.get("POSTGRES_HOST", "localhost").startswith("/"):
        # The alembic subprocess builds its URL from POSTGRES_* and cannot
        # express a Unix-socket host.
        pytest.skip("POSTGRES_HOST is a Unix socket")

    from sqlalchemy import create_engine, text
    from sqlalchemy.engine import make_url
    from sqlalchemy.exc import IntegrityError

    from auto_ontology.dal.session import sqlalchemy_url

    # Credentials come from the settings layer via session.sqlalchemy_url(),
    # the same URL the alembic subprocess builds. The engines stay local to
    # this test rather than session.py's pooled fixture engine: the scratch
    # engine targets a separate database, and the AUTOCOMMIT admin engine
    # that creates/drops it is test-owned, so the test never borrows or
    # disposes the process-global pool. Both keep the pooled engine's
    # connection safeguards (bounded connect, search_path pinned to public).
    connect_args = {"connect_timeout": 3, "options": "-c search_path=public"}
    scratch = f"ao_mig_guard_{uuid.uuid4().hex[:12]}"
    admin = create_engine(
        sqlalchemy_url(),
        isolation_level="AUTOCOMMIT",
        connect_args=connect_args,
    )
    env = {**os.environ, "POSTGRES_DATABASE": scratch}

    def alembic(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "alembic", *args],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=600,
        )

    from sqlalchemy.exc import ProgrammingError

    try:
        with admin.connect() as conn:
            conn.execute(text(f'CREATE DATABASE "{scratch}"'))
    except ProgrammingError as exc:
        admin.dispose()
        pytest.skip(f"cannot create scratch database: {exc.orig}")
    try:
        upgraded = alembic("upgrade", "head")
        assert upgraded.returncode == 0, upgraded.stdout + upgraded.stderr

        engine = create_engine(
            make_url(sqlalchemy_url()).set(database=scratch),
            connect_args=connect_args,
        )
        with engine.begin() as conn:
            conn.execute(
                text("INSERT INTO catalog_database (id, name) VALUES ('db', 'db')")
            )
            conn.execute(
                text(
                    "INSERT INTO catalog_schema (id, database_id, name) "
                    "VALUES ('sch', 'db', 'sch')"
                )
            )
            conn.execute(
                text(
                    "INSERT INTO catalog_table (id, schema_id, name) "
                    "VALUES ('tbl', 'sch', 'tbl')"
                )
            )
            conn.execute(
                text(
                    "INSERT INTO catalog_column (id, table_id, name) "
                    "VALUES ('col', 'tbl', 'col')"
                )
            )
            conn.execute(
                text(
                    "INSERT INTO column_attribute "
                    "(id, name, source_column, term_name, table_id, "
                    "embedding_repair_pending) "
                    "VALUES ('attr', 'attr', 'col', 'term', 'tbl', true)"
                )
            )
            conn.execute(
                text(
                    "INSERT INTO column__semantic_fk "
                    "(column_id, attribute_id, method, containment, reviewed_by) "
                    "VALUES ('col', 'attr', 'reviewed', 0.5, 'reviewer')"
                )
            )

        refused = alembic("downgrade", "16e650fb237e")
        assert refused.returncode != 0, refused.stdout + refused.stderr
        assert "acknowledge_data_loss" in refused.stdout + refused.stderr

        with engine.connect() as conn:
            row = conn.execute(
                text(
                    "SELECT method, reviewed_by FROM column__semantic_fk "
                    "WHERE column_id = 'col'"
                )
            ).one()
            assert row == ("reviewed", "reviewer")

        downgraded = alembic(
            "-x", "acknowledge_data_loss=1", "downgrade", "16e650fb237e"
        )
        assert downgraded.returncode == 0, downgraded.stdout + downgraded.stderr

        with engine.connect() as conn:
            row = conn.execute(
                text(
                    "SELECT method, containment FROM column__semantic_fk "
                    "WHERE column_id = 'col'"
                )
            ).one()
            assert row == (None, 0.5)
            columns = {
                r[0]
                for r in conn.execute(
                    text(
                        "SELECT column_name FROM information_schema.columns "
                        "WHERE table_name IN "
                        "('column__semantic_fk', 'column_attribute')"
                    )
                )
            }
            assert "reviewed_by" not in columns
            assert "embedding_repair_pending" not in columns

        with pytest.raises(IntegrityError):
            with engine.begin() as conn:
                conn.execute(
                    text(
                        "UPDATE column__semantic_fk SET method = 'reviewed' "
                        "WHERE column_id = 'col'"
                    )
                )

        reupgraded = alembic("upgrade", "head")
        assert reupgraded.returncode == 0, reupgraded.stdout + reupgraded.stderr
        with engine.begin() as conn:
            conn.execute(
                text(
                    "UPDATE column__semantic_fk SET method = 'reviewed' "
                    "WHERE column_id = 'col'"
                )
            )
        engine.dispose()
    finally:
        with admin.connect() as conn:
            conn.execute(text(f'DROP DATABASE IF EXISTS "{scratch}" WITH (FORCE)'))
        admin.dispose()
