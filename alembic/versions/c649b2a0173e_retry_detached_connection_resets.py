# SPDX-FileCopyrightText: Copyright (c) 2026, andersonlin
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Remember Settings removals until the catalog and vectors have been cleared."""

from alembic import op
import sqlalchemy as sa

revision = "c649b2a0173e"
down_revision = "b72f46a18d30"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "catalog_database",
        sa.Column(
            "connection_reset_pending",
            sa.Boolean(),
            nullable=False,
            server_default=sa.false(),
        ),
    )


def downgrade() -> None:
    op.execute("LOCK TABLE catalog_database IN ACCESS EXCLUSIVE MODE")
    op.execute("""
        DO $$
        BEGIN
            IF EXISTS (SELECT 1 FROM catalog_database WHERE connection_reset_pending) THEN
                RAISE EXCEPTION 'Finish pending connection cleanup before downgrading. '
                    'The ingestion scheduler retries removals on startup and on each pass.';
            END IF;
        END
        $$;
    """)
    op.drop_column("catalog_database", "connection_reset_pending")
