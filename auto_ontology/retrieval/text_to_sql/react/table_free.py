# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hold back a table-free final SQL when the agent has already explored data.

After running exploratory queries an agent can submit `SELECT NULL` or
`SELECT 42` — a literal with no `FROM` clause — as the final SQL for a
data-dependent question.  The answer is fabricated rather than read from a
source table.  This module gives `submit` the same once-only nudge that
:mod:.empty_result gives a 0-row result: when the submitted statement
references no table and the agent has run at least one exploratory query, the
submission is sent back with a reason.  The same SQL is accepted on
resubmission, and on the episode's last answer attempt the check is skipped
because the model would get no turn to use the reason.

A data-independent question (`SELECT 1 + 1`) is not distinguished from a
data-dependent one here: the trigger is that the agent *explored data* and
then abandoned it.  A table-free SQL submitted without any prior `run_sql`
is accepted, because nothing was probed to abandon.
"""

from __future__ import annotations

from sqlglot import exp

from auto_ontology.retrieval.text_to_sql.react import config
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext


def is_table_free(statement: exp.Expression | None) -> bool:
    """Whether *statement* reads no table (no `FROM` clause referencing one)."""
    if statement is None:
        return False
    return not any(statement.find_all(exp.Table))


def table_free_rejection(
    ctx: ToolContext,
    statement: exp.Expression | None,
    resubmit: str = "submit this version",
) -> str | None:
    """Why a table-free SQL after data exploration is not accepted yet, or `None`.

    `None` when the check is disabled, the statement reads a table, the agent
    ran no exploratory queries, it is the last answer attempt, or the same SQL
    was already held back once.
    """
    if not config.table_free_check_enabled() or ctx.last_answer_attempt:
        return None
    if ctx.sql_runs == 0 or not is_table_free(statement):
        return None
    sql = statement.sql()
    if sql in ctx.table_free_checked:
        return None
    ctx.table_free_checked.add(sql)
    return (
        "Not accepted yet. This query reads no table — it is a literal or "
        f"expression with no FROM clause. You explored the data earlier, so "
        f"answer from it: write a query that reads a table. If this is truly "
        f"a data-independent answer, {resubmit} again."
    )
