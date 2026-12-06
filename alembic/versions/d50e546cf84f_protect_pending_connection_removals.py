# SPDX-FileCopyrightText: Copyright (c) 2026, andersonlin
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prevent legacy upserts from overwriting a detached connection awaiting cleanup."""

from alembic import op

revision = "d50e546cf84f"
down_revision = "c649b2a0173e"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # A legacy INSERT ... ON CONFLICT updates only connection. A trigger on
    # that column also catches a Vault upsert writing JSON null over JSON null.
    op.execute("""
        CREATE FUNCTION protect_detached_connection() RETURNS trigger
        LANGUAGE plpgsql AS $$
        BEGIN
            IF OLD.connection = '{"_pending_vault_delete": true}'::jsonb
               AND NEW.connection = '{"_vault_delete_confirmed": true}'::jsonb THEN
                RETURN NEW;
            END IF;
            RAISE EXCEPTION 'Cannot replace a pending connection removal. Finish cleanup before reusing the name.'
                USING ERRCODE = '23514';
        END
        $$;
    """)
    op.execute("""
        CREATE TRIGGER protect_detached_connection
        BEFORE UPDATE OF connection ON catalog_database
        FOR EACH ROW WHEN (OLD.connection_reset_pending AND NEW.connection_reset_pending)
        EXECUTE FUNCTION protect_detached_connection()
    """)


def downgrade() -> None:
    op.execute("DROP TRIGGER protect_detached_connection ON catalog_database")
    op.execute("DROP FUNCTION protect_detached_connection()")
    # The previous worker represents an acknowledged Vault deletion as null.
    op.execute("""
        UPDATE catalog_database SET connection = NULL
        WHERE connection_reset_pending AND connection = '{"_vault_delete_confirmed": true}'::jsonb
    """)
