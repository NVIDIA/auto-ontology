# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""record where a conversation upload came from and the source version it holds

Revision ID: 9551aa9edbb4
Revises: 16e650fb237e
Create Date: 2026-12-17 05:16:32.982301

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "9551aa9edbb4"
down_revision: Union[str, Sequence[str], None] = "16e650fb237e"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column(
        "conversation_upload",
        sa.Column(
            "origin", sa.Text(), server_default=sa.text("'upload'"), nullable=False
        ),
    )
    op.create_check_constraint(
        op.f("ck_conversation_upload_origin_value"),
        "conversation_upload",
        "origin IN ('upload', 'app')",
    )
    op.add_column(
        "conversation_upload",
        sa.Column("source_version", sa.DateTime(timezone=True), nullable=True),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column("conversation_upload", "source_version")
    op.drop_constraint(
        op.f("ck_conversation_upload_origin_value"),
        "conversation_upload",
        type_="check",
    )
    op.drop_column("conversation_upload", "origin")
