# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Instructions the model loads on demand with ``load_skill``.

The system prompt lists each enabled skill by name and the situation it is
for; the model reads one only when its question is in that situation, so a
question that does not need it pays nothing for it.

Each skill is a ``<name>.md`` file in this package: the license header as an
HTML comment, a ``when: ...`` line, a blank line, then the instructions the
model reads. The model never sees the header.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import files

_WHEN = "when: "


@dataclass(frozen=True)
class Skill:
    name: str
    #: One line in the system prompt saying when to load it.
    when: str
    body: str


def parse(name: str, text: str) -> Skill:
    """The skill in *text*; ``ValueError`` when it is not laid out as above."""
    text = text.lstrip()
    if text.startswith("<!--"):
        _, closed, text = text.partition("-->")
        if not closed:
            raise ValueError(f"skill {name!r}: the header comment is not closed")
        text = text.lstrip()
    header, blank, body = text.partition("\n\n")
    if not header.startswith(_WHEN) or "\n" in header or not blank:
        raise ValueError(
            f"skill {name!r}: expected a {_WHEN!r} line, a blank line, then the body"
        )
    when, body = header.removeprefix(_WHEN).strip(), body.strip()
    if not when or not body:
        raise ValueError(f"skill {name!r}: the when line and the body need text")
    return Skill(name=name, when=when, body=body)


def _read_skills() -> dict[str, Skill]:
    found = sorted(
        (entry.name.removesuffix(".md"), entry)
        for entry in files(__name__).iterdir()
        if entry.name.endswith(".md")
    )
    return {
        name: parse(name, entry.read_text(encoding="utf-8")) for name, entry in found
    }


SKILLS: dict[str, Skill] = _read_skills()


def load(name: str, enabled: tuple[str, ...]) -> str:
    """The skill's instructions, or why it cannot be loaded."""
    if name in enabled:
        return SKILLS[name].body
    return f"No skill named {name!r}. Available: {', '.join(enabled)}."
