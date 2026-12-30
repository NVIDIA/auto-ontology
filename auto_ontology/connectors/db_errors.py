# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Classify driver errors by what the caller can actually do about them.

Drivers report "your SQL was wrong" and "the connection is gone" through the
same exception types, so telling them apart means reading the message. Two
callers need that distinction:

* a connector deciding whether to reopen its session and retry, and
* the text-to-SQL graph deciding whether rewriting the query could possibly
  help -- rewriting cannot fix a dead session, so looping on one only burns
  LLM calls before failing anyway.

Matching on message text is unpleasant but unavoidable here. HiveServer2 and
Thrift-based engines (Kyuubi, Databricks, Spark ThriftServer) all return a
retired session as a normal statement error carrying an ``Invalid
SessionHandle`` message, not as a distinct exception class or SQLSTATE.
"""

from __future__ import annotations

import re

# The server is up and answered, but it no longer knows the session the caller
# is using -- typically because an idle Spark engine was retired behind it.
# Reopening the session and re-running the statement resolves this.
_SESSION_LOST_MARKERS = (
    "invalid sessionhandle",
    "invalid session handle",
    "session does not exist",
    "session handle does not exist",
    "session is closed",
    "session has been closed",
    "session not found",
)

# Spark reports a statement it could not parse by echoing it after this
# delimiter, and Kyuubi passes that message through untouched.
_SQL_ECHO_DELIMITER = "== sql =="

# The statement never reached a working engine. Distinct from a lost session in
# that reopening is not necessarily enough, so these are surfaced rather than
# retried -- but they are still not something a different query would fix.
_CONNECTIVITY_MARKERS = (
    "connection refused",
    "connection reset",
    "connection aborted",
    "connection timed out",
    "broken pipe",
    "could not connect",
    "failed to connect",
    "no connector available",
    "ttransportexception",
    "socket is closed",
    "socket timed out",
    # psycopg_pool giving up waiting for a free connection.
    "couldn't get a connection",
    # psycopg's wording for a connection the server dropped.
    "server closed the connection",
    "consuming input failed",
    "the connection is closed",
    # Postgres ending a session itself: a restart, or an administrator.
    "terminating connection due to",
    "name or service not known",
    "temporary failure in name resolution",
    # Microsoft ODBC drivers (Fabric, SQL Server).
    "communication link failure",
    "login timeout expired",
)

# MySQL and MariaDB clients: 2002/2003, 2005, 2006 and 2013/2055. Matched only
# where a message begins, alone or after a prefix such as "2013 (HY000): ", and
# before any quote: the server quotes unknown identifiers, and one may contain
# these everyday words. pyodbc quotes the whole message, as in
# ('HY000', "[HY000] [MySQL][ODBC 8.0(w) Driver]Can't connect ..."), so there the
# first quote has to open exactly that.
_MYSQL_MESSAGE_START = (
    r"^(?:(?:[^'\"`]*[:)\]] ?)?"
    r"|[^'\"`]*\('\w{5}', ['\"]\[\w{5}\] \[mysql\]\[odbc [^\]]*\](?:\[[^\]]*\])? ?)"
)
_MYSQL_CONNECTIVITY = re.compile(
    _MYSQL_MESSAGE_START
    + r"(?:can't connect to (?:local )?(?:mysql |mariadb )?server\b"
    r"|unknown (?:mysql |mariadb )?server host\b"
    r"|(?:mysql |mariadb )?server has gone away\b"
    r"|lost connection to (?:mysql |mariadb )?server\b)"
)

# MySQL's 2013. A server or a proxy that drops one long query says this while it
# still accepts connections, so on its own it does not mean the source is down.
_LOST_DURING_QUERY = re.compile(
    _MYSQL_MESSAGE_START
    + r"lost connection to (?:mysql |mariadb )?server during query\b"
)

# MySQL: disk full, out of memory, sort memory or resources, temporary table full.
_MYSQL_RESOURCE_CODES = frozenset({1021, 1037, 1038, 1041, 1114})

# Engines whose driver carries no field for it: ClickHouse's error names, BigQuery,
# and Oracle's temporary segment, process and PGA memory.
_RESOURCE_MARKERS = (
    "(memory_limit_exceeded)",
    "(not_enough_space)",
    "resources exceeded during query execution",
    "ora-01652:",
    "ora-04030:",
    "ora-04036:",
)


# Literals in the statement are where a marker phrase realistically comes back
# at us: markers are multi-word English, so they reach an error message as
# something the caller quoted, not as an identifier.
_QUOTED_LITERAL = re.compile(r"""'([^']*)'|"([^"]*)"|`([^`]*)`""")

# Unlike the markers above, a name can contain these (``request_timeout_ms``).
# Matching only from a word's start keeps a very long word from costing a scan
# per character. The groups around the word are a quote, or the dots of a cut.
_TIMEOUT = re.compile(
    r"""(\.{3}|["'`]|)(?<![\w$])([\w$]*(timeout|timed out)[\w$]*)(\.{3}|["'`]|)"""
)
_QUOTES = frozenset("\"'`")

# A server's own error code, such as ``[STATEMENT_TIMEOUT]`` or ClickHouse's
# ``(TIMEOUT_EXCEEDED)``: upper case and bracketed, unlike an echoed name.
_TIMEOUT_CODE = re.compile(r"[\[(][A-Z0-9_]*TIME(?:D_?)?OUT[A-Z0-9_]*[\])]")

# The value a conversion failed on, which may be a whole phrase: ``the varchar
# value 'gateway timeout'``. Not everything in quotes: pyodbc quotes its whole
# message, real timeouts included. The limits keep a long text from costing a scan
# to its end for every quote that is not closed.
_UNCONVERTED_VALUE = re.compile(
    r"""\b(?:value(?: out of range)?|string|literal|format|cast|"""
    r"""syntax for [\w ]{1,40})[: ]+"""
    r"""(["'`]).{0,1000}?\1(?!\w)"""
)


def _collapse(text: str) -> str:
    """Lowercase *text* and reduce every run of whitespace to one space.

    Engines re-indent the statement they echo. Comparing collapsed forms means
    a re-wrapped echo still matches the statement we sent.
    """
    return " ".join(text.lower().split())


def _echoed_fragments(statement: str) -> list[str]:
    """Parts of *statement* that could be misread as a diagnosis, longest first.

    The whole statement covers a verbatim echo. Its quoted literals cover the
    case that actually breaks a verbatim match: Spark reports an analysis
    failure by rendering the *parsed plan* rather than the SQL, so
    ``WHERE msg = 'connection reset'`` comes back as
    ``'Filter (msg = connection reset)`` -- no delimiter, no quotes, nothing
    the original text matches.
    """
    fragments = [_collapse(statement)]
    for match in _QUOTED_LITERAL.finditer(statement):
        value = next(group for group in match.groups() if group is not None)
        if value.strip():
            fragments.append(_collapse(value))
    return sorted({f for f in fragments if f}, key=len, reverse=True)


def _diagnosis(error: BaseException | str, statement: str | None = None) -> str:
    """Reduce *error* to what the server said about itself, lowercased.

    The echoed statement is removed first. A marker that appears inside the SQL
    the caller sent is not a diagnosis: a filter on the literal ``'connection
    reset'`` says nothing about the connection, and reading it as one would
    abandon a query that a rewrite could have fixed. Pass *statement* whenever
    it is known -- and pass the text that was actually executed, since that is
    what the driver echoes.

    Fragments are replaced with a space rather than deleted so that removing
    one cannot splice its neighbours into a marker that was never there.
    """
    text = _collapse(error if isinstance(error, str) else str(error))
    text = text.split(_SQL_ECHO_DELIMITER, 1)[0]
    for fragment in _echoed_fragments(statement) if statement else ():
        text = text.replace(fragment, " ")
    return text


def is_session_lost(error: BaseException | str, statement: str | None = None) -> bool:
    """Whether *error* is the server rejecting a session we think is still open.

    Callers use this to reopen and retry once. It deliberately does not cover
    dead sockets: those raise recognisable transport exceptions and are caught
    by type instead.
    """
    text = _diagnosis(error, statement)
    return any(marker in text for marker in _SESSION_LOST_MARKERS)


def is_infrastructure_error(
    error: BaseException | str, statement: str | None = None
) -> bool:
    """Whether *error* is about reaching the database, not about the SQL.

    True for a lost session or a connection that could not be established.
    False for anything a different query might fix -- an unknown column, a bad
    join, a syntax error -- so a caller that retries on False keeps retrying
    exactly the cases where retrying has a point.
    """
    if isinstance(error, BaseException) and any(
        cls.__name__ == "PoolTimeout" for cls in type(error).__mro__
    ):
        return True
    text = _diagnosis(error, statement)
    return any(
        marker in text for marker in _SESSION_LOST_MARKERS + _CONNECTIVITY_MARKERS
    ) or bool(_MYSQL_CONNECTIVITY.search(text))


def is_lost_during_query(
    error: BaseException | str, statement: str | None = None
) -> bool:
    """Whether the connection was dropped while *statement* was running.

    Also an infrastructure error, but one a long query can cause by itself: a
    source that is really down refuses the next connection with another error.
    """
    return bool(_LOST_DURING_QUERY.search(_diagnosis(error, statement)))


def is_resource_exhausted(error: BaseException, statement: str | None = None) -> bool:
    """Whether the engine ran out of memory or disk while running *statement*.

    The SQL is valid and the source is up; the data was too much for it. Like a
    timeout, that says nothing about the answer. Not an infrastructure error:
    a cheaper query can still succeed.
    """
    if getattr(error, "error_type", None) == "INSUFFICIENT_RESOURCES":  # Trino
        return True
    if str(getattr(error, "sqlstate", None) or "").startswith("53"):  # Postgres
        return True
    names = {f"{cls.__module__}.{cls.__name__}" for cls in type(error).__mro__}
    if "mysql.connector.errors.Error" in names:
        return getattr(error, "errno", None) in _MYSQL_RESOURCE_CODES
    if any(name.endswith(".OutOfMemoryException") for name in names):  # DuckDB
        return True
    text = _diagnosis(error, statement)
    return any(marker in text for marker in _RESOURCE_MARKERS)


def is_timeout_error(error: BaseException | str, statement: str | None = None) -> bool:
    """Whether *error* says that something ran out of time.

    An echo of the whole *statement* is dropped first. A driver may also echo
    only its names, which may contain ``timeout``: a word that is one of them
    says nothing. The echo may be cut short, as Postgres does
    (``LINE 1: ... IN (SELECT "request_timeout_...``), so part of a name is one
    too, but only next to the cut: dots, or a quote without its pair.
    ``TIMEOUT_EXCEEDED`` elsewhere is a diagnosis even when a table is
    called ``timeout_exceeded_events``. So is a plain ``timeout`` without
    quotes, which is how servers report one, while a word in quotes is always
    a name or a value, and so is a phrase that could not be converted
    (``converting the varchar value 'gateway timeout'``). A bracketed upper-case
    code is the server's own even when the statement names the same word.
    """
    raw = str(error)
    if statement:
        raw = raw.replace(statement, " ")
    if _TIMEOUT_CODE.search(raw):
        return True
    sent = _collapse(statement or "")
    names = {word for _, word, _, _ in _TIMEOUT.findall(sent)}
    # Not ``_diagnosis(error, statement)``: that drops each quoted name as well,
    # so a column called "timeout" would empty "due to statement timeout".
    text = _diagnosis(error)
    if sent:
        text = text.replace(sent, " ")
    text = _UNCONVERTED_VALUE.sub(" ", text)

    def is_echo(before: str, word: str, marker: str, after: str) -> bool:
        quoted = (before in _QUOTES, after in _QUOTES)
        if all(quoted):
            return True
        if word == marker and not any(quoted):
            return False
        return word in names or (
            bool(before or after) and any(word in name for name in names)
        )

    return any(not is_echo(*match) for match in _TIMEOUT.findall(text))


__all__ = [
    "is_infrastructure_error",
    "is_lost_during_query",
    "is_resource_exhausted",
    "is_session_lost",
    "is_timeout_error",
]
