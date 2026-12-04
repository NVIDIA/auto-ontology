# SPDX-FileCopyrightText: Copyright (c) 2026, andersonlin
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Track the saved and ingested revisions of managed file connections."""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa

revision: str = "b72f46a18d30"
down_revision: str | Sequence[str] | None = "93ba8e1ed7a0"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("catalog_database", sa.Column("file_revision", sa.Text()))
    op.add_column("catalog_database", sa.Column("ingested_file_revision", sa.Text()))


def downgrade() -> None:
    # The old registry cannot load the other catalog connections if it
    # encounters a managed file type. Hold the lock through both column drops.
    op.execute("LOCK TABLE catalog_database IN ACCESS EXCLUSIVE MODE")
    op.execute("""
        DO $$
        BEGIN
            IF EXISTS (
                SELECT 1 FROM catalog_database
                WHERE file_revision IS NOT NULL OR lower(trim((
                    CASE WHEN jsonb_typeof(connection) = 'string'
                         THEN nullif(trim(connection #>> '{}'), '')::jsonb
                         ELSE connection END
                )->>'type')) IN ('sqlite', 'duckdb')
            ) THEN
                RAISE EXCEPTION 'Remove managed DuckDB and SQLite connections before downgrading. '
                    'Choose to keep the uploaded snapshots to reuse them after upgrading.';
            END IF;
        END
        $$;
    """)
    op.drop_column("catalog_database", "ingested_file_revision")
    op.drop_column("catalog_database", "file_revision")
