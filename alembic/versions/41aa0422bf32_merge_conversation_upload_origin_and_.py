# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""merge conversation upload origin and digest

Revision ID: 41aa0422bf32
Revises: 562c6f1781fa, b3d1e5f7a902
Create Date: 2026-12-16 14:16:58.624453

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '41aa0422bf32'
down_revision: Union[str, Sequence[str], None] = ('562c6f1781fa', 'b3d1e5f7a902')
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    pass


def downgrade() -> None:
    """Downgrade schema."""
    pass
