# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""merge catalog_schema_created and catalog_column_is_not_useful

Revision ID: 93ba8e1ed7a0
Revises: 5b1e8c3d9a47, a7c1e93b4d28
Create Date: 2026-12-03 13:40:21.746500

"""

from typing import Sequence, Union


# revision identifiers, used by Alembic.
revision: str = "93ba8e1ed7a0"
down_revision: Union[str, Sequence[str], None] = ("5b1e8c3d9a47", "a7c1e93b4d28")
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""


def downgrade() -> None:
    """Downgrade schema."""
