# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""merge analysis audit columns with main

Revision ID: 0818ec4cd0e9
Revises: a7c2e91d4b58, a9e4c7d2b815
Create Date: 2026-12-13 12:02:57.065269

"""

from typing import Sequence, Union


# revision identifiers, used by Alembic.
revision: str = "0818ec4cd0e9"
down_revision: Union[str, Sequence[str], None] = ("a7c2e91d4b58", "a9e4c7d2b815")
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    pass


def downgrade() -> None:
    """Downgrade schema."""
    pass
