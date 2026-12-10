# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge conversation upload build claim and description sources heads

Revision ID: 505ce7e7c645
Revises: 11f763710fd3, a9e4c7d2b815
Create Date: 2026-12-10 10:46:26.979029

"""

revision: str = "505ce7e7c645"
down_revision: tuple[str, str] = ("11f763710fd3", "a9e4c7d2b815")
branch_labels: str | tuple[str, ...] | None = None
depends_on: str | tuple[str, ...] | None = None


def upgrade() -> None:
    """Join the two heads without changing the schema."""


def downgrade() -> None:
    """Restore the separate heads without changing the schema."""
