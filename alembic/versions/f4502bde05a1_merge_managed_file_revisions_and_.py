# SPDX-FileCopyrightText: Copyright (c) 2026, andersonlin
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""merge managed file revisions and semantic FK evidence

Revision ID: f4502bde05a1
Revises: 1fa99ad973c4, 56fca9b01e20
Create Date: 2026-12-08 04:03:09.363341

"""

from typing import Sequence, Union


# revision identifiers, used by Alembic.
revision: str = "f4502bde05a1"
down_revision: Union[str, Sequence[str], None] = ("1fa99ad973c4", "56fca9b01e20")
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""


def downgrade() -> None:
    """Downgrade schema."""
