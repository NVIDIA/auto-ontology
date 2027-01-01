# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Answer with the query most independent episodes agree on.

Each episode starts from nothing and sees none of the others. Agreement is
judged on the rows the queries returned, never against a reference answer: this
code has none. Used only under :func:`config.tiger_mode_enabled`.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
from auto_ontology.retrieval.text_to_sql.react.loop import EpisodeResult, Submission

logger = logging.getLogger(__name__)

Episode = tuple[EpisodeResult, ToolContext]


@dataclass(frozen=True)
class Vote:
    """Which episode answered, how many agreed with it, and how many ran.

    ``support`` is 0 when no majority agreed and the first usable answer stood.
    """

    chosen: int
    support: int
    attempts: int


def _value(value: Any) -> Any:
    if isinstance(value, float):
        # Sums added in another order differ in the last digits.
        return round(value, 6)
    return value if value.__hash__ else json.dumps(value, sort_keys=True)


def rows_key(submission: Submission | None) -> frozenset[tuple[Any, ...]] | None:
    """The rows *submission* returned, in a form two queries can be compared by.

    Column order counts; column names, row order and repeated rows do not.
    ``None`` when there is nothing to agree on: no query, one that did not run
    or was cut short, or one that returned no rows.
    """
    response = submission.db_response if submission and submission.sql else None
    if response is None or response.error or response.sliced or not response.result:
        return None
    try:
        rows = json.loads(response.result[0])
    except (TypeError, ValueError):
        return None
    return frozenset(tuple(_value(v) for v in row.values()) for row in rows) or None


def run_with_voting(
    run_one: Callable[[], Episode], attempts: int
) -> tuple[Episode, Vote]:
    """Run up to *attempts* episodes and return the one a strict majority backs.

    Stops as soon as a majority agrees, since later episodes could not change the
    choice. Without one, the first episode that wrote a query answers. An answer
    in words has no rows to compare, so a first episode that gives one stands.
    """
    episodes: list[Episode] = []
    keys: list[frozenset[tuple[Any, ...]] | None] = []
    needed = attempts // 2 + 1
    for attempt in range(attempts):
        try:
            episode = run_one()
        except Exception:
            if not episodes:
                raise
            logger.warning("Voting episode %d raised; skipped", attempt, exc_info=True)
            continue
        submission = episode[0].submission
        if not episodes and submission is not None and not submission.sql:
            return episode, Vote(0, 0, 1)
        episodes.append(episode)
        key = rows_key(submission)
        keys.append(key)
        if key is not None and (support := keys.count(key)) >= needed:
            return _chosen(episodes, keys.index(key), support)
    first = next(
        (i for i, (r, _) in enumerate(episodes) if r.submission and r.submission.sql), 0
    )
    return _chosen(episodes, first, 0)


def _chosen(episodes: list[Episode], index: int, support: int) -> tuple[Episode, Vote]:
    vote = Vote(index, support, len(episodes))
    logger.info(
        "sql_vote chosen=%d support=%d attempts=%d", index, support, len(episodes)
    )
    return episodes[index], vote
