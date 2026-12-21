# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The external knowledge a benchmark session bought, searchable by the agent.

BIRD-Interact hands its agent a knowledge base per task -- named business
definitions such as "Preservation Risk Index" with their formulas -- that the
catalog does not hold. The caller has already paid for it, so looking an entry
up costs nothing; what it costs is context. Rather than paste every entry into
the prompt, the agent searches it like the catalog: ``retrieve`` with
``purpose="knowledge"`` and the term it is unsure of.

The search is lexical, with no model or database inside, so the same query
returns the same entries. An entry whose name the query contains ranks first,
then entries by the share of the query's words they contain, a word in the name
counting most.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

_WORD = re.compile(r"[a-z0-9]+")
_STOP_WORDS = frozenset(
    "a an and are as at be by for from how in is it of on or the to what which who "
    "with show list find give me all each per".split()
)
_DEFAULT_LIMIT = 5
_MAX_CHARS = 8000
_NAME_WEIGHT = 3.0

# Unicode hyphen/dash variants that LLMs commonly emit instead of ASCII '-'
_UNICODE_HYPHENS = str.maketrans(
    {
        "‐": "-",  # hyphen
        "‑": "-",  # non-breaking hyphen
        "‒": "-",  # figure dash
        "–": "-",  # en dash
        "—": "-",  # em dash
        "―": "-",  # horizontal bar
    }
)


def _norm_key(s: str) -> str:
    """Lowercase + collapse unicode hyphens to ASCII for reliable key matching."""
    return unicodedata.normalize("NFC", s).translate(_UNICODE_HYPHENS).lower()


def _parse_kb_entries(formatted_kb: str) -> dict[str, str]:
    """Parse formatted KB string into {normalized_entry_name: full_entry_text}."""
    entries: dict[str, str] = {}
    current_name: str | None = None
    current_lines: list[str] = []
    for line in formatted_kb.splitlines():
        if line.startswith("- "):
            if current_name is not None:
                entries[_norm_key(current_name)] = "\n".join(current_lines)
            current_name = line[2:].strip()
            current_lines = [line]
        elif current_name is not None:
            current_lines.append(line)
    if current_name is not None:
        entries[_norm_key(current_name)] = "\n".join(current_lines)
    return entries


def _words(text: str) -> set[str]:
    folded = unicodedata.normalize("NFKD", text).lower()
    return {w for w in _WORD.findall(folded) if w not in _STOP_WORDS and len(w) > 1}


def _phrase(text: str) -> str:
    """*text* as space-separated words with a space at each end.

    So a name is found in a query only as whole words: "AI" in "AI Score" but
    not in "maintain".
    """
    folded = unicodedata.normalize("NFKD", text).lower()
    return f" {' '.join(_WORD.findall(folded))} "


@dataclass(frozen=True)
class KnowledgeEntry:
    """One named entry of the knowledge base, as the caller formatted it."""

    name: str
    text: str
    children: tuple[str, ...] = ()

    def render(self) -> str:
        if not self.children:
            return self.text
        builds_on = "\n".join(
            "    " + line for child in self.children for line in child.splitlines()
        )
        return f"{self.text}\n  Builds on:\n{builds_on}"


class SessionKnowledge:
    """A task's knowledge base, searched by ``retrieve(purpose="knowledge")``."""

    def __init__(self, entries: list[KnowledgeEntry]) -> None:
        self._entries = entries
        self._name_words = [_words(e.name) for e in entries]
        self._text_words = [_words(e.text) for e in entries]

    @classmethod
    def from_formatted(
        cls, formatted_kb: str, children_map: dict[str, list[str]] | None = None
    ) -> "SessionKnowledge":
        """From the ``- name`` / ``Description:`` / ``Definition:`` text sessions take.

        *children_map* maps an entry's name to the formatted entries it builds
        on; they are shown under it, since a formula that names another entry
        cannot be written without that entry's own definition.
        """
        children = {_norm_key(k): tuple(v) for k, v in (children_map or {}).items()}
        entries = []
        for key, text in _parse_kb_entries(formatted_kb or "").items():
            name = text.splitlines()[0][2:].strip()
            entries.append(KnowledgeEntry(name, text, children.get(key, ())))
        return cls(entries)

    def __len__(self) -> int:
        return len(self._entries)

    def search(self, query: str, limit: int = _DEFAULT_LIMIT) -> list[KnowledgeEntry]:
        """The entries *query* names or shares the most words with, best first."""
        query_key = _phrase(query or "")
        query_words = _words(query or "")
        scored: list[tuple[float, int]] = []
        for index, entry in enumerate(self._entries):
            name_key = _phrase(entry.name)
            score = 0.0
            if name_key.strip() and name_key in query_key:
                score += 100.0
            if query_words:
                in_name = len(query_words & self._name_words[index])
                in_text = len(query_words & self._text_words[index])
                score += (_NAME_WEIGHT * in_name + in_text) / len(query_words)
            if score > 0:
                scored.append((score, index))
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        return [self._entries[index] for _, index in scored[:limit]]

    def lookup(self, query: str) -> str:
        """What ``retrieve(purpose="knowledge")`` shows for *query*.

        An empty query lists every entry's name, so the agent can see what the
        knowledge base covers before it searches.
        """
        query = (query or "").strip()
        if not self._entries:
            return "The knowledge base is empty."
        if not query:
            header = f"{len(self._entries)} knowledge entries:"
            names = _fit([f"- {e.name}" for e in self._entries], "\n", len(header) + 1)
            return "\n".join([header, *names])
        hits = self.search(query)
        if not hits:
            return (
                f"No knowledge entry matches {query!r}. Try other words, or an "
                "empty query to list every entry."
            )
        return "\n\n".join(_fit([entry.render() for entry in hits], "\n\n"))


def _fit(blocks: list[str], separator: str, used: int = 0) -> list[str]:
    """The leading *blocks* that fit in ``_MAX_CHARS`` once joined by *separator*.

    The first block is cut to fit rather than dropped, so a single oversized
    entry still shows its start.
    """
    fitted: list[str] = []
    for block in blocks:
        cost = len(block) + (len(separator) if fitted else 0)
        if used + cost > _MAX_CHARS:
            if not fitted:
                fitted.append(block[: max(_MAX_CHARS - used, 0)])
            break
        fitted.append(block)
        used += cost
    return fitted
