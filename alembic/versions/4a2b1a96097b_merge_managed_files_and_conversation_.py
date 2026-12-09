# SPDX-FileCopyrightText: Copyright (c) 2026, andersonlin
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""merge managed files and conversation uploads

Revision ID: 4a2b1a96097b
Revises: f4502bde05a1, b5ca55d25e55
Create Date: 2026-12-09 04:02:04.171325

"""

from typing import Sequence, Union


# revision identifiers, used by Alembic.
revision: str = "4a2b1a96097b"
down_revision: Union[str, Sequence[str], None] = ("f4502bde05a1", "b5ca55d25e55")
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""


def downgrade() -> None:
    """Downgrade schema."""
