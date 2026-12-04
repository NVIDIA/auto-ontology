# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""add catalog_schema created

Revision ID: a7c1e93b4d28
Revises: 8d94b61ac2f0
Create Date: 2026-12-02 12:00:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "a7c1e93b4d28"
down_revision: Union[str, Sequence[str], None] = "8d94b61ac2f0"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema.

    ``created`` is added without a default and only then given ``now()``, so
    schemas that already exist stay null: when they were added is not known,
    and the migration time would be a wrong answer.
    """
    op.add_column(
        "catalog_schema",
        sa.Column("created", sa.DateTime(timezone=True), nullable=True),
    )
    op.alter_column("catalog_schema", "created", server_default=sa.func.now())


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column("catalog_schema", "created")
