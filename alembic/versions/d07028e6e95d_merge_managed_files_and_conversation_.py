# SPDX-FileCopyrightText: Copyright (c) 2026, andersonlin
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""merge managed files and conversation description sources

Revision ID: d07028e6e95d
Revises: 15b2b918a3f6, a9e4c7d2b815
Create Date: 2026-12-09 08:59:59.660618

"""

# revision identifiers, used by Alembic.
revision: str = "d07028e6e95d"
down_revision: tuple[str, str] = ("15b2b918a3f6", "a9e4c7d2b815")
branch_labels: str | tuple[str, ...] | None = None
depends_on: str | tuple[str, ...] | None = None


def upgrade() -> None:
    """Upgrade schema."""


def downgrade() -> None:
    """Downgrade schema."""
