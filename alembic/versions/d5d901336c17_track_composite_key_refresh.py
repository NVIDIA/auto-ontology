# SPDX-FileCopyrightText: Copyright (c) 2026, Kiko0301.
# SPDX-License-Identifier: Apache-2.0

"""Track the latest composite key refresh per table

Revision ID: d5d901336c17
Revises: 0c18de206109
Create Date: 2026-12-29 11:53:33.126618

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "d5d901336c17"
down_revision: Union[str, Sequence[str], None] = "0c18de206109"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column(
        "catalog_table", sa.Column("profiled_key_refresh_id", sa.Text(), nullable=True)
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column("catalog_table", "profiled_key_refresh_id")
