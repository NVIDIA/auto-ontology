# SPDX-FileCopyrightText: Copyright (c) 2026, andersonlin
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""merge managed files and reviewed SQL bindings

Revision ID: 1fa99ad973c4
Revises: 68606d33ac4e, 29ae19060929
Create Date: 2026-12-07 08:13:26.917546

"""

from typing import Sequence, Union


# revision identifiers, used by Alembic.
revision: str = "1fa99ad973c4"
down_revision: Union[str, Sequence[str], None] = ("68606d33ac4e", "29ae19060929")
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""


def downgrade() -> None:
    """Downgrade schema."""
