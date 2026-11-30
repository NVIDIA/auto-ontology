# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Instructions the model loads on demand with ``load_skill``.

The system prompt lists each enabled skill by name and the situation it is
for; the model reads one only when its question is in that situation, so a
question that does not need it pays nothing for it.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Skill:
    name: str
    #: One line in the system prompt saying when to load it.
    when: str
    body: str


INTERPRETATIONS = Skill(
    name="interpretations",
    when=(
        "the question can be read more than one way and the readings would "
        "return different answers, such as which date places a row in a "
        "period, which rows count, or what one unit of a count is"
    ),
    body="""\
INTERPRETATIONS BEFORE SQL
Before writing the final query, reason through the readings of the question:
- Write out each plausible reading in one short line. Look at the choices the \
wording leaves open, such as which date places a row in a period, which rows \
count, and what one unit of a count is.
- For each reading, ask what the person asking most likely means: what the \
question's words point to, what the evidence says, and what the tables and \
columns were built to record.
- Where it helps, check the data with run_sql: see whether the readings give \
different results, and whether one of them leaves gaps or makes no sense for \
this data.
- Choose the reading your reasoning best supports. If two remain equally \
likely, choose the one closest to the question's literal wording.
Then write the query for that reading. In the submit assumptions, give the \
reading you chose, the one you rejected, and why.""",
)

SKILLS: dict[str, Skill] = {skill.name: skill for skill in (INTERPRETATIONS,)}


def load(name: str, enabled: tuple[str, ...]) -> str:
    """The skill's instructions, or why it cannot be loaded."""
    if name in enabled:
        return SKILLS[name].body
    return f"No skill named {name!r}. Available: {', '.join(enabled)}."
