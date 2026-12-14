# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""merge main with analysis audit columns

Revision ID: d6f62f4256e5
Revises: 0818ec4cd0e9, 11f763710fd3
Create Date: 2026-12-14 11:15:13.272168

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "d6f62f4256e5"
down_revision: Union[str, Sequence[str], None] = ("0818ec4cd0e9", "11f763710fd3")
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    pass


def downgrade() -> None:
    """Downgrade schema."""
    pass
