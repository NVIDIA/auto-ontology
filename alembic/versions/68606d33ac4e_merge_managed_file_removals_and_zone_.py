# SPDX-FileCopyrightText: Copyright (c) 2026, andersonlin
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""merge managed file removals and zone membership

Revision ID: 68606d33ac4e
Revises: d50e546cf84f, 41affc225f46
Create Date: 2026-12-07 06:27:10.366186

"""

from typing import Sequence, Union


# revision identifiers, used by Alembic.
revision: str = "68606d33ac4e"
down_revision: Union[str, Sequence[str], None] = ("d50e546cf84f", "41affc225f46")
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""


def downgrade() -> None:
    """Downgrade schema."""
