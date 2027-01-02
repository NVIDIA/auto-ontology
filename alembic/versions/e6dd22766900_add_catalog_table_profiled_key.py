# SPDX-FileCopyrightText: Copyright (c) 2026, Kiko0301.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Add catalog table profiled key

Revision ID: e6dd22766900
Revises: d81f3c6a2b47
Create Date: 2026-12-26 14:02:14.575461

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "e6dd22766900"
down_revision: Union[str, Sequence[str], None] = "d81f3c6a2b47"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column(
        "catalog_table", sa.Column("profiled_key", sa.ARRAY(sa.Text()), nullable=True)
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column("catalog_table", "profiled_key")
