# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""merge app chat memory and partition columns

Revision ID: 10cd71004af4
Revises: 41aa0422bf32, 16e650fb237e
Create Date: 2026-12-16 15:10:58.314056

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '10cd71004af4'
down_revision: Union[str, Sequence[str], None] = ('41aa0422bf32', '16e650fb237e')
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    pass


def downgrade() -> None:
    """Downgrade schema."""
    pass
