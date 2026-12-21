# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep catalog engine identity separate from its SQL dialect."""

from alembic import op
import sqlalchemy as sa

revision = "183e7af496e2"
down_revision = "9551aa9edbb4"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "catalog_database", sa.Column("connector_type", sa.Text(), nullable=True)
    )


def downgrade() -> None:
    op.drop_column("catalog_database", "connector_type")
