# SPDX-FileCopyrightText: Copyright (c) 2026, andersonlin
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""merge managed file revisions and column attribute reviews

Revision ID: 15b2b918a3f6
Revises: 4a2b1a96097b, 311a13241714
Create Date: 2026-12-09 05:13:37.060574

"""

from typing import Sequence, Union


# revision identifiers, used by Alembic.
revision: str = "15b2b918a3f6"
down_revision: Union[str, Sequence[str], None] = ("4a2b1a96097b", "311a13241714")
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""


def downgrade() -> None:
    """Downgrade schema."""
