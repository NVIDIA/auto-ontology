# SPDX-FileCopyrightText: Copyright (c) 2026 deepinsight coder
# SPDX-License-Identifier: Apache-2.0

"""The time one question has left, for code that is about to spend some of it.

The chat worker calls :func:`start` once per question. Whatever starts a model
call, a retry wait or a customer-database statement asks here first, so nothing
new begins once time is up. Without a deadline every function here is a no-op.

This is the soft half. The server also kills the worker at the deadline (see
``server/chat/router.py``), but killing a client does not stop a statement its
database is already running, so each statement has to carry its own cap.

The deadline is a ``ContextVar``: a thread does not see it unless it copies its
parent's context or sets it again with :func:`start_at`. The worker runs every
model call and statement of a question on one thread.
"""

from __future__ import annotations

import time
from contextvars import ContextVar
from typing import Any

# ``code`` of the error event a client receives when its question runs out of time.
DEADLINE_EXCEEDED = "deadline_exceeded"

_deadline: ContextVar[float | None] = ContextVar("question_deadline", default=None)


class DeadlineExceeded(BaseException):
    """The question ran out of time.

    Not an ``Exception``, for the reason ``asyncio.CancelledError`` is not: the
    agent turns a failing tool, model or step into something it can carry on
    from, and there is no time left to carry on in.
    """


def start(seconds: float | None) -> None:
    """Give this context *seconds* from now, or no deadline when ``None``."""
    start_at(None if seconds is None else time.monotonic() + seconds)


def start_at(moment: float | None) -> None:
    """Give this context until *moment*, a reading of ``time.monotonic()``."""
    _deadline.set(moment)


def remaining() -> float | None:
    """Seconds left, or ``None`` without a deadline. Never zero or less.

    Raises:
        DeadlineExceeded: no time is left.
    """
    deadline = _deadline.get()
    if deadline is None:
        return None
    left = deadline - time.monotonic()
    if left <= 0:
        raise DeadlineExceeded("The question's deadline has passed.")
    return left


def check() -> None:
    """Raise :class:`DeadlineExceeded` when no time is left."""
    remaining()


def fits(seconds: float) -> bool:
    """Whether a wait of *seconds* would end before the deadline."""
    left = remaining()
    return left is None or seconds < left


def statement_cap(connector: Any) -> dict[str, float]:
    """The ``timeout_s`` argument for a statement run straight on *connector*.

    For reads that do not go through ``execute_chat_sql``. Empty without a
    deadline, and for a connector that cannot cap a statement.
    """
    left = remaining()
    if left is None or not getattr(connector, "supports_statement_timeout", False):
        return {}
    return {"timeout_s": left}
