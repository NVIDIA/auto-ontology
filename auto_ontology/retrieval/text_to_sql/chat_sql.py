# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the SQL a chat turn issues: logged, and capped in time.

Both behaviours deliberately live here rather than in the connectors. A
connector's ``execute`` is the chokepoint for *all* SQL — ingestion
introspection and column profiling included — where neither behaviour is
wanted: logging there buries a question's few statements under hundreds of
housekeeping queries, and a short timeout would break metadata scans over a
large ``information_schema``, which legitimately take minutes.

Only agent-issued SQL reaches the calls here.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from typing import Any

import pandas as pd
import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError
from sqlglot.tokens import TokenType

from auto_ontology.infra.feature_flags import get_sql_query_timeout_seconds

logger = logging.getLogger(__name__)

# Generated SQL is normally short, but a pathological statement shouldn't flood
# the log; keep enough to be recognisable and say how much was cut.
_MAX_LOGGED_SQL_CHARS = 4000


class ReadOnlyViolation(ValueError):
    """Agent SQL was refused because it is not a single read-only query."""


_ROOTS: tuple[type[exp.Expression], ...] = tuple(
    getattr(exp, name)
    for name in ("Select", "SetOperation", "Union", "Subquery", "Paren", "With")
    if hasattr(exp, name)
)
_WRITE_NODES: tuple[type[exp.Expression], ...] = tuple(
    getattr(exp, name)
    for name in (
        "Insert",
        "Update",
        "Delete",
        "Merge",
        "Create",
        "Drop",
        "Alter",
        "AlterTable",
        "TruncateTable",
        "Command",
        "Copy",
        "Into",
        "Lock",
        "NextValueFor",
        "Grant",
        "Revoke",
        "Set",
        "Use",
        "Pragma",
        "Attach",
        "Detach",
        "LoadData",
        "Transaction",
        "Commit",
        "Rollback",
    )
    if hasattr(exp, name)
)


# Comments and quoted text, blanked before the fallback's keyword checks so a
# ``;`` or ``delete`` inside a literal neither hides nor fakes a statement.
_COMMENTS_AND_LITERALS = re.compile(
    r"--[^\n]*|/\*.*?\*/|'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"", re.DOTALL
)
_FALLBACK_WRITE_WORDS = re.compile(
    r"\b(insert|update|delete|merge|into|drop|alter|create|replace|truncate|grant"
    r"|revoke|call|exec|execute|copy|attach|detach|pragma|set|use|lock|commit"
    r"|rollback|begin)\b",
    re.IGNORECASE,
)


# Only MySQL-family servers execute the body of a ``/*! ... */`` comment, and
# sqlglot drops it, so the parsed tree never shows what the server will run.
# Scanning for the marker "outside quotes" needs each engine's comment and
# quoting rules, which is how it got bypassed; refusing the marker anywhere in
# these dialects (and when the dialect is unknown) needs none of them.
_EXECUTABLE_COMMENT_DIALECTS = frozenset(
    {"mysql", "starrocks", "doris", "singlestore", "tidb", "mariadb"}
)


# Keywords that start a write statement. sqlglot can fold a ``;``-less batch
# (T-SQL ``SELECT 1 DELETE FROM t``) into one SELECT, so the token stream is
# checked as well as the tree. As a function (``INSERT(...)``, ``REPLACE(...)``)
# they are harmless and allowed.
_WRITE_TOKENS = frozenset(
    getattr(TokenType, name)
    for name in (
        "DELETE",
        "INSERT",
        "UPDATE",
        "DROP",
        "ALTER",
        "CREATE",
        "MERGE",
        "TRUNCATE",
        "GRANT",
        "EXECUTE",
    )
    if hasattr(TokenType, name)
)

# T-SQL statement starters that sqlglot either parses as an implicit column
# alias (``SELECT 1 COMMIT`` / ``SELECT 1 REVERT``) or fails to parse before
# the generic fallback (``SELECT 1 KILL 55``).
_TSQL_STATEMENT_TOKEN_TYPES = frozenset(
    getattr(TokenType, name)
    for name in (
        "COMMIT",
        "ROLLBACK",
        "KILL",
        "REVOKE",
        "SET",
        "USE",
        "BEGIN",
        "DECLARE",
    )
    if hasattr(TokenType, name)
)
_TSQL_STATEMENT_KEYWORDS = frozenset(
    {
        "BACKUP",
        "BULK",
        "CHECKPOINT",
        "DBCC",
        "DENY",
        "RAISERROR",
        "RECONFIGURE",
        "RESTORE",
        "REVERT",
        "SETUSER",
        "SHUTDOWN",
        "UPDATETEXT",
        "WAITFOR",
        "WRITETEXT",
    }
)


def _is_tsql_currency_prefix(text: str) -> bool:
    """True for T-SQL money prefixes like ``$``, ``$1``, ``£``, ``€0``."""
    return (
        bool(text)
        and unicodedata.category(text[0]) == "Sc"
        and (len(text) == 1 or (text[1:].isascii() and text[1:].isdigit()))
    )


def _has_tsql_control_char(sql: str) -> bool:
    """True when *sql* holds a control character other than tab or newline.

    SQL Server treats ASCII control bytes (such as ``\\x01``) as whitespace,
    whereas sqlglot glues them onto the following keyword as an identifier
    (e.g. ``SELECT 1\\x01DELETE FROM t`` -> ``VAR('\\x01DELETE')``).
    """
    return any(
        unicodedata.category(ch) == "Cc" and ch not in ("\t", "\n", "\r") for ch in sql
    )


def _find_write_token(sql: str, dialect: str | None) -> str | None:
    """Return the first write keyword in *sql*'s token stream, if any."""
    tokens = sqlglot.tokenize(sql, read=dialect or None)
    option_depth = 0
    awaiting_option_paren = False
    for index, token in enumerate(tokens):
        previous = tokens[index - 1] if index > 0 else None
        following = tokens[index + 1] if index + 1 < len(tokens) else None
        if dialect == "tsql":
            if awaiting_option_paren:
                awaiting_option_paren = False
                if token.token_type == TokenType.L_PAREN:
                    option_depth = 1
            elif option_depth > 0:
                if token.token_type == TokenType.L_PAREN:
                    option_depth += 1
                elif token.token_type == TokenType.R_PAREN:
                    option_depth -= 1
            elif (
                token.token_type == TokenType.OPTION
                and following is not None
                and following.token_type == TokenType.L_PAREN
            ):
                awaiting_option_paren = True

            # sqlglot tokenizes T-SQL money literals as VAR('<currency><digits>')
            # followed by DOT. Allow genuine fractional money literals such as
            # ``$.5`` / ``$1.50`` / ``£.5``, and reject any other ``<currency>.``
            # sequence (e.g. ``$1. DELETE ...``, ``£. EXEC(...)``) where the DOT
            # would otherwise exempt the following statement keyword.
            if (
                token.token_type == TokenType.VAR
                and _is_tsql_currency_prefix(token.text)
                and following is not None
                and following.token_type == TokenType.DOT
            ):
                after_dot = tokens[index + 2] if index + 2 < len(tokens) else None
                if not (
                    following.start == token.end + 1
                    and after_dot is not None
                    and after_dot.token_type == TokenType.NUMBER
                    and after_dot.start == following.end + 1
                ):
                    return f"{token.text}."
            if (
                token.token_type == TokenType.USE
                and option_depth > 0
                and previous is not None
                and previous.token_type in (TokenType.L_PAREN, TokenType.COMMA)
                and following is not None
                and following.token_type == TokenType.VAR
                and following.text.upper() in {"PLAN", "HINT"}
            ):
                continue
            if (
                token.token_type in _TSQL_STATEMENT_TOKEN_TYPES
                or (
                    token.token_type == TokenType.VAR
                    and token.text.upper() in _TSQL_STATEMENT_KEYWORDS
                )
            ) and (
                previous is None
                or previous.token_type
                not in (TokenType.ALIAS, TokenType.DOT, TokenType.PARAMETER)
            ):
                return token.text.upper()
        if token.token_type not in _WRITE_TOKENS:
            continue
        # ``AS update`` / ``t.update`` name something; ``INSERT(...)`` is a call.
        if previous is not None and previous.token_type in (
            TokenType.ALIAS,
            TokenType.DOT,
        ):
            continue
        # ``INSERT(...)`` is a call; ``OPTION (MERGE UNION | JOIN)`` is a hint.
        if following is not None and following.token_type in (
            TokenType.L_PAREN,
            TokenType.UNION,
            TokenType.JOIN,
        ):
            continue
        return token.text.upper()
    return None


def check_read_tokens(sql: str, dialect: str | None) -> None:
    """Reject write tokens even when the parser folds them into a SELECT."""
    if dialect == "tsql" and _has_tsql_control_char(sql):
        raise ReadOnlyViolation(
            "T-SQL queries cannot contain control characters other than tab or newline."
        )
    try:
        keyword = _find_write_token(sql, dialect)
    except SqlglotError:
        if dialect == "tsql":
            raise ReadOnlyViolation("Cannot verify T-SQL tokens.") from None
        keyword = None
    if keyword is not None:
        raise ReadOnlyViolation(
            f"Read-only SELECT statements only; found {keyword} keyword."
        )


def assert_read_only_sql(sql: str, dialect: str | None = None) -> None:
    """Raise :class:`ReadOnlyViolation` unless *sql* is one read-only query.

    Deterministic and independent of the LLM: exactly one statement, rooted at
    a ``SELECT``/set operation, with no write, DDL or session node anywhere in
    the tree (so DML inside a CTE and ``SELECT ... INTO`` are caught too).

    SQL sqlglot cannot parse (some Oracle syntax, for one) falls back to a
    conservative text check -- one statement starting with ``SELECT``/``WITH``
    and containing no write keyword outside comments and literals -- and the connector's own read-only mode remains the backstop. It cannot
    see what a called function does, so the database account should be
    read-only as well.
    """
    if not sql or not sql.strip().strip(";").strip():
        raise ReadOnlyViolation("Empty SQL statement.")
    if dialect == "tsql" and _has_tsql_control_char(sql):
        raise ReadOnlyViolation(
            "T-SQL queries cannot contain control characters other than tab or newline."
        )
    if ("/*!" in sql or "/*M!" in sql) and (
        dialect is None or dialect in _EXECUTABLE_COMMENT_DIALECTS
    ):
        raise ReadOnlyViolation(
            "MySQL/MariaDB executable comments (/*! ... */) are refused."
        )
    try:
        trees = [t for t in sqlglot.parse(sql, read=dialect or None) if t is not None]
    except SqlglotError:
        if dialect == "tsql":
            check_read_tokens(sql, dialect)
        stripped = _COMMENTS_AND_LITERALS.sub(" ", sql).strip().rstrip(";").strip()
        if (
            ";" in stripped
            or not stripped.lstrip("( \n\t").lower().startswith(("select", "with"))
            or _FALLBACK_WRITE_WORDS.search(stripped)
        ):
            raise ReadOnlyViolation(
                "Only a single read-only SELECT statement is allowed."
            ) from None
        return
    if len(trees) != 1:
        raise ReadOnlyViolation("Only a single SQL statement is allowed.")
    tree = trees[0]
    if not isinstance(tree, _ROOTS):
        raise ReadOnlyViolation(
            f"Only read-only SELECT statements are allowed, got {type(tree).__name__}."
        )
    check_read_tokens(sql, dialect)
    bad = tree.find(*_WRITE_NODES)
    if bad is not None:
        raise ReadOnlyViolation(
            f"Read-only SELECT statements only; found {type(bad).__name__}."
        )


def truncate_sql(sql: str) -> str:
    """Return *sql* capped at a length that is safe to log."""
    if len(sql) <= _MAX_LOGGED_SQL_CHARS:
        return sql
    omitted = len(sql) - _MAX_LOGGED_SQL_CHARS
    return f"{sql[:_MAX_LOGGED_SQL_CHARS]}… [{omitted} more chars]"


def log_chat_sql(connector: Any, sql: str, *, kind: str = "chat SQL") -> None:
    """Log one agent-issued statement at INFO, with the credential in use.

    ``auth_mode`` is only exposed by connectors that can run as the calling user
    (currently Databricks); for the rest the credential is fixed and the clause
    is left off rather than stating something misleading.
    """
    database = getattr(connector, "database_name", None) or "unknown"
    auth_mode = getattr(connector, "auth_mode", None)

    if auth_mode:
        logger.info(
            "[%s] Executing %s as %s:\n%s", database, kind, auth_mode, truncate_sql(sql)
        )
    else:
        logger.info("[%s] Executing %s:\n%s", database, kind, truncate_sql(sql))


def execute_chat_sql(
    connector: Any,
    sql: str,
    *,
    kind: str = "chat SQL",
    timeout_s: float | None = None,
) -> pd.DataFrame:
    """Log and run one agent-issued statement, capped in time.

    A user is waiting on the answer and the pipeline allows one stream at a
    time, so a runaway query would pin the slot. The cap is *timeout_s*, or
    when that is ``None`` the SQL Query Timeout from Settings > Management
    (30s unless an admin changed it, and always 30s without the frontend).
    Connecting and warehouse scheduling may sit outside it, so expect roughly
    the cap plus a couple of seconds of wall clock.

    Every built-in connector honours the cap -- server side where the engine
    has a statement timeout, client side for DuckDB, SQLite and HeavyDB. One
    that doesn't advertise ``supports_statement_timeout`` is called unchanged,
    so the cap never breaks a connector with no way to honour it.

    The statement must first pass :func:`assert_read_only_sql` on every
    connector, and also runs read-only on connectors advertising
    ``supports_read_only``: the SQL is model-written, and no parse-level check
    can see what a function it calls does.
    """
    dialect = getattr(connector, "dialect", None)
    try:
        assert_read_only_sql(sql, dialect if isinstance(dialect, str) else None)
    except ReadOnlyViolation as exc:
        logger.warning(
            "[%s] Refused %s (%s):\n%s",
            getattr(connector, "database_name", None) or "unknown",
            kind,
            exc,
            truncate_sql(sql),
        )
        raise
    log_chat_sql(connector, sql, kind=kind)

    kwargs: dict[str, Any] = {}
    if getattr(connector, "supports_read_only", False) is True:
        kwargs["read_only"] = True
    if getattr(connector, "supports_statement_timeout", False):
        kwargs["timeout_s"] = (
            get_sql_query_timeout_seconds() if timeout_s is None else timeout_s
        )
    return connector.execute(sql, **kwargs)
