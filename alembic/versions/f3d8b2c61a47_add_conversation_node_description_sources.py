# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""add conversation_node.description_sources

Which turns each piece of a node's description was written from, so a
retrieval cut off at a date can keep the pieces said before it. Nullable: the
rows already there have no record of it until their graph is rebuilt.

Revision ID: f3d8b2c61a47
Revises: b5ca55d25e55
Create Date: 2026-12-08 12:00:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


# revision identifiers, used by Alembic.
revision: str = "f3d8b2c61a47"
down_revision: Union[str, Sequence[str], None] = "b5ca55d25e55"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column(
        "conversation_node",
        sa.Column(
            "description_sources",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=True,
        ),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column("conversation_node", "description_sources")
