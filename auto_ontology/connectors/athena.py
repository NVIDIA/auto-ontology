# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Amazon Athena connector implementing Auto Ontology's SQLDatabase ABC.

Athena is AWS's serverless query service over data in S3. Engine version 3 is
Trino, so the SQL surface, the three-level names and ``information_schema`` all
match :mod:`auto_ontology.connectors.trino`. What differs is everything around
the SQL, and those differences shape this connector:

* **An asynchronous API, not a session.** A statement is started, polled and
  then read back page by page (``StartQueryExecution``, ``GetQueryExecution``,
  ``GetQueryResults``). There is no connection to hold open, and the
  ``timeout_s`` cap is enforced here: at the deadline the connector calls
  ``StopQueryExecution`` so the query stops billing, then raises
  :class:`~auto_ontology.connectors.base.StatementTimeout`. The cap covers
  reading the result too, and a result is read only up to ``max_rows``.
* **AWS credentials, not a password.** A ``CONNECTION_STRINGS`` URL normally
  carries none and the AWS default credential chain supplies them (an IAM role
  through IRSA, an ECS task role, an instance profile, environment variables).
  ``profile=`` selects a named profile; an access key pair in the URL is for a
  connection saved through the API, which must not borrow the pod's identity.
* **Metered scans.** Athena bills by bytes scanned and has no per-statement
  cap. The cap is a workgroup setting, so run this connector in a dedicated
  workgroup with a per-query data usage limit. The bounded profiling sample is
  cheap; the queries after it read whole columns, which is what the Distinct
  Column Sample Values and Validate Semantic Foreign Keys Relations settings
  turn off.
* **Query history from the API, opt-in.** Unlike Trino, Athena keeps each
  workgroup's recent executions, so :meth:`AthenaDatabase.get_queries` can
  return real history. A workgroup is shared, so that history is other users'
  SQL: it is read only with ``include_query_history=true``. Statements this
  connector issues are prefixed with a marker comment and left out, so
  profiling probes never come back as "saved SQL".
* **No constraints.** The Glue Data Catalog declares neither primary nor
  foreign keys; :meth:`AthenaDatabase.get_pks` and
  :meth:`AthenaDatabase.get_fks` return correctly shaped empty frames.

A connection binds one data catalog (``AwsDataCatalog`` unless the URL names
another), which becomes :attr:`AthenaDatabase.database_name`. Glue databases are
the schemas.

Example
-------
::

    CONNECTION_STRINGS=athena://us-east-1/AwsDataCatalog?workgroup=ontology&schema=sales
    CONNECTION_STRINGS=athena://eu-west-1?output_location=s3://my-bucket/athena/&profile=analytics
"""

from __future__ import annotations

import logging
import math
import numbers
import re
import threading
import time
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from datetime import time as time_of_day
from decimal import Decimal, InvalidOperation
from enum import Enum
from typing import Any, Callable, Mapping, NamedTuple, Optional
from urllib.parse import ParseResult, parse_qs, unquote, urlparse

import numpy as np
import pandas as pd
import sqlglot
from sqlglot import exp

from auto_ontology.catalog.constants import TableTypes
from auto_ontology.connectors.base import SQLDatabase, StatementTimeout

logger = logging.getLogger(__name__)

DEFAULT_CATALOG = "AwsDataCatalog"
# The database a statement runs in when its context names none.
DEFAULT_DATABASE = "default"
DEFAULT_WORKGROUP = "primary"

# Every catalog's own metadata schema, never worth ingesting.
_SYSTEM_SCHEMA = "information_schema"

# First line of every statement this connector starts. Athena has no job labels,
# so the query text is the only place to say who issued it; get_queries() reads
# it back to keep the connector's own probes out of the history it reports.
_QUERY_MARKER = "-- auto-ontology"

_TERMINAL_STATES = frozenset({"SUCCEEDED", "FAILED", "CANCELLED"})

# Polling starts fast, because most metadata and sample queries finish within a
# second, and backs off to one call every two seconds, so a long scan costs
# about thirty calls a minute.
_POLL_INITIAL_S = 0.2
_POLL_MAX_S = 2.0
_POLL_BACKOFF = 1.5

# Every Athena call is a small control-plane request, so a silent socket is a
# stalled one. botocore's defaults (60 seconds, per attempt) would let a single
# status poll outlast a short statement timeout many times over.
_CONNECT_TIMEOUT_S = 5
_READ_TIMEOUT_S = 20

_RESULT_PAGE_SIZE = 1000

# A query with no LIMIT returns its whole result, a thousand rows a page. The
# cap bounds how much of one is read into a single DataFrame. Unlike
# ClickHouse's it is applied here, while reading: Athena has no setting for it,
# and the query has already run and been billed by the time its rows are read.
DEFAULT_MAX_ROWS = 50_000

_HISTORY_BATCH_SIZE = 50
_QUERY_HISTORY_LIMIT = 10_000
# Executions looked at, per workgroup, before giving up on a very busy one;
# each batch of 50 is two API calls, one to list it and one to read it.
_QUERY_HISTORY_SCAN_LIMIT = 50_000

# Maximum precision of a ``DECIMAL``.
_DECIMAL_DIGITS = 38

# Hosts an ``endpoint_url`` may name over plain HTTP.
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})

_REGION = re.compile(r"^[a-z]{2,}(-[a-z0-9]+)+$")
_ENDPOINT_HOST = re.compile(r"^athena(-fips)?\.([a-z0-9-]+)\.")

# The engine's error names, which lead the failure reason, for a relation the
# catalog does not have. Any other failure of the same statement is a real one.
_RELATION_UNAVAILABLE = ("NOT_SUPPORTED", "TABLE_NOT_FOUND", "SCHEMA_NOT_FOUND")

# Why Athena ended a valid query that needed too much: the workgroup's
# per-query data limit (state CANCELLED), or the engine out of resources (state
# FAILED). ``db_errors.is_resource_exhausted`` reads the ``error_type`` set for
# them, which is Trino's name for the same thing, so that such a query is not
# taken for wrong SQL and run again, billing another scan.
#
# The wording comes from AWS's documentation and was not reproduced on a live
# workgroup. "Troubleshoot workgroup errors" has "query state CANCELED. Bytes
# scanned limit was exceeded."; "Athena error catalog" has "Query exhausted
# resources at this scale factor" for each ``AthenaError.ErrorType`` from 0 to 8,
# and no type for the data limit. If AWS words a reason differently, the error
# is treated like any other failed query.
_DATA_LIMIT_REASON = "bytes scanned limit was exceeded"
_EXHAUSTED_REASON = "query exhausted resources at this scale factor"
_EXHAUSTED_ERROR_TYPES = range(9)
_INSUFFICIENT_RESOURCES = "INSUFFICIENT_RESOURCES"

# Athena's own timeout. "Athena error catalog" has "Query timed out" for error
# types 206 and 210; "Query timeout" is the other wording accepted.
_TIMEOUT_REASONS = ("query timeout", "query timed out")
_TIMEOUT_ERROR_TYPES = frozenset({206, 210})

# AWS error codes that reject the credentials themselves, so no other query can
# succeed. Permission errors (``AccessDeniedException``) are left out: they can
# concern one table or bucket.
_CREDENTIALS_EXPIRED = "the AWS credentials have expired"
_CREDENTIALS_UNKNOWN = (
    "the AWS access key or session token was not recognised (wrong, deleted or "
    "deactivated)"
)
_SIGNATURE_REJECTED = (
    "the request signature was rejected (wrong AWS secret access key, or this "
    "machine's clock is off)"
)
_SIGNATURE_MALFORMED = (
    "the request signature was not readable (check the AWS access key ID)"
)
_CREDENTIAL_ERRORS = {
    "ExpiredTokenException": _CREDENTIALS_EXPIRED,
    "ExpiredToken": _CREDENTIALS_EXPIRED,
    "UnrecognizedClientException": _CREDENTIALS_UNKNOWN,
    "InvalidClientTokenId": _CREDENTIALS_UNKNOWN,
    "InvalidSignatureException": _SIGNATURE_REJECTED,
    "SignatureDoesNotMatch": _SIGNATURE_REJECTED,
    # AWS can quote the Authorization header in the text of these.
    "IncompleteSignatureException": _SIGNATURE_MALFORMED,
    "IncompleteSignature": _SIGNATURE_MALFORMED,
}

# botocore's errors for having no usable credentials to send. Matched by name,
# because older botocore releases lack ``LoginError``. An error with no entry of
# its own takes that of its nearest base class.
_CREDENTIALS_NOT_RETRIEVED = "the AWS credentials could not be retrieved"
_SIGN_IN_EXPIRED = "the AWS sign-in session is missing or has expired; sign in again"
_SIGN_IN_UNUSABLE = "the AWS sign-in session could not be used"
_NO_CREDENTIALS_ERRORS = {
    "NoCredentialsError": "no AWS credentials were found",
    "PartialCredentialsError": "the AWS credentials are incomplete",
    "CredentialRetrievalError": _CREDENTIALS_NOT_RETRIEVED,
    "MetadataRetrievalError": _CREDENTIALS_NOT_RETRIEVED,
    "TokenRetrievalError": _SIGN_IN_EXPIRED,
    "SSOTokenLoadError": _SIGN_IN_EXPIRED,
    "UnauthorizedSSOTokenError": _SIGN_IN_EXPIRED,
    "SSOError": _SIGN_IN_UNUSABLE,
    "LoginRefreshRequired": _SIGN_IN_EXPIRED,
    "LoginInsufficientPermissions": (
        "the AWS sign-in session cannot be renewed; its identity probably lacks "
        "the signin:CreateOAuth2Token permission"
    ),
    "LoginError": _SIGN_IN_UNUSABLE,
    "RefreshWithMFAUnsupportedError": (
        "the AWS credentials have expired and need an MFA code to renew"
    ),
    "ProfileNotFound": "the AWS profile was not found",
}

# Neither can be part of a credential, and a line break in one makes the HTTP
# client refuse the header it is sent in, quoting the header in its error.
_NOT_IN_A_CREDENTIAL = re.compile(r"[\s\x00-\x1f\x7f-\x9f]")

# Whatever may come before a statement's first keyword: whitespace, comments
# and opening parentheses.
_STATEMENT_PREAMBLE = re.compile(r"(?:\s+|--[^\n]*|/\*.*?\*/|\()*", re.DOTALL)
_QUERY_KEYWORD = re.compile(r"(?:SELECT|WITH)\b", re.IGNORECASE)

_TABLE_SCHEMA = ["table_schema", "table_name", "table_type"]

_COLUMN_SCHEMA = [
    "table_schema",
    "table_name",
    "column_name",
    "data_type",
    "is_nullable",
    "ordinal_position",
]

_VIEW_SCHEMA = ["table_schema", "table_name", "view_definition"]

_QUERY_SCHEMA = ["end_time", "query_text"]

_PK_SCHEMA = ["table_schema", "table_name", "column_name", "ordinal_position"]

_FK_SCHEMA = [
    "table_schema",
    "table_name",
    "column_name",
    "referenced_schema",
    "referenced_table",
    "referenced_column",
]

# Indirection so tests can poll without waiting.
_sleep: Callable[[float], None] = time.sleep


class AthenaQueryError(RuntimeError):
    """Athena finished a statement in ``FAILED`` or ``CANCELLED``.

    The message is Athena's own, so the text-to-SQL loop can read what was wrong
    with the SQL. ``error_category`` is Athena's classification where it gives
    one: 1 is a system error, 2 a user error, 3 anything else. ``error_type``
    is ``"INSUFFICIENT_RESOURCES"`` when the query was valid but needed more
    data or memory than it was allowed, and ``None`` otherwise. ``reason`` is
    Athena's text on its own, without the prefix the message adds.
    """

    def __init__(
        self,
        message: str,
        *,
        query_execution_id: str,
        state: str,
        error_category: int | None = None,
        error_type: str | None = None,
        reason: str = "",
    ) -> None:
        super().__init__(message)
        self.query_execution_id = query_execution_id
        self.state = state
        self.error_category = error_category
        self.error_type = error_type
        self.reason = reason


def _quoted_identifier(name: str) -> str:
    """Return an ANSI double-quoted identifier, as Athena's Trino engine expects."""
    return '"' + name.replace('"', '""') + '"'


def _qualified(*parts: str) -> str:
    """Return a double-quoted dotted reference, e.g. ``"awsdatacatalog"."db"."t"``."""
    return ".".join(_quoted_identifier(part) for part in parts)


def _quoted_literal(value: str) -> str:
    """Return a single-quoted SQL string literal."""
    return "'" + value.replace("'", "''") + "'"


def _first(query: dict[str, list[str]], *keys: str) -> str | None:
    """Return the first non-empty value among *keys*, or ``None``."""
    for key in keys:
        value = query.get(key, [None])[0]
        if value and value.strip():
            return value.strip()
    return None


def _positive_int(text: str | None, default: int, name: str) -> int:
    """Read an optional whole-number setting, which must be at least 1."""
    if text is None:
        return default
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise ValueError(f"Athena {name} must be a positive whole number, e.g. 1000")
    return value


def _region_of(host: str) -> str:
    """Return the region named by *host*, which is a region or a service endpoint.

    A FIPS host is rejected: only the region is kept, so the client would
    silently use the non-FIPS endpoint.

    The errors do not show the host: with an unencoded ``@`` or ``/`` in the
    secret access key, it is a piece of the secret.
    """
    endpoint = _ENDPOINT_HOST.match(host)
    region = endpoint.group(2) if endpoint else host
    if not _REGION.match(region):
        raise ValueError(
            f"Athena connection string needs an AWS region as its host, e.g. "
            f"athena://us-east-1/{DEFAULT_CATALOG}. Percent-encode any "
            f"credentials in it"
        )
    if endpoint and endpoint.group(1):
        raise ValueError(
            "Athena connection string names a FIPS endpoint as its host; give "
            "the region as the host and the FIPS endpoint as "
            "endpoint_url=https://..."
        )
    return region


def _parse_url(url: str, name: str) -> ParseResult:
    """``urlparse``, without its error text: that can quote the credentials."""
    try:
        return urlparse(url)
    except ValueError:
        raise ValueError(f"Athena {name} is not a valid URL") from None


def _parse_connection_string(connection_string: str) -> dict[str, Any]:
    """Parse an Athena URL into the settings this connector needs.

    The errors say what is expected and never repeat a value from the URL: they
    are logged and returned to the caller, and the value may hold a credential.

    Expected format::

        athena://[ACCESS_KEY_ID:SECRET_ACCESS_KEY@]REGION[/CATALOG]
            [?workgroup=...&output_location=s3://...&schema=...&profile=...
             &session_token=...&include_query_history=true
             &history_workgroup=...&endpoint_url=...&max_rows=...]

    The host is the region (``us-east-1``); a full service endpoint
    (``athena.us-east-1.amazonaws.com``) is accepted and reduced to it, unless
    it is a FIPS one. With no credentials in the URL the AWS default credential
    chain is used.
    """
    parsed = _parse_url(connection_string, "connection string")
    if parsed.scheme.split("+", 1)[0].lower() != "athena":
        raise ValueError("Not an Athena URL")
    if not parsed.hostname:
        raise ValueError(
            "Invalid Athena connection string (missing region), e.g. "
            f"athena://us-east-1/{DEFAULT_CATALOG}"
        )
    region = _region_of(parsed.hostname)

    access_key_id = unquote(parsed.username) if parsed.username else None
    secret_access_key = unquote(parsed.password) if parsed.password else None
    if bool(access_key_id) != bool(secret_access_key):
        raise ValueError(
            "Athena connection string needs both an access key ID and a secret "
            "access key, or neither (to use the AWS default credential chain)"
        )

    query = parse_qs(parsed.query)
    profile = _first(query, "profile")
    if profile and access_key_id:
        raise ValueError(
            "Athena connection string names both a profile and an access key; use one"
        )
    session_token = _first(query, "session_token")
    if session_token and not access_key_id:
        raise ValueError(
            "Athena session_token is only valid together with an access key pair"
        )
    for name, value in (
        ("access key ID", access_key_id),
        ("secret access key", secret_access_key),
        # As it came, before ``_first`` trims it: a + at its end is a space here.
        ("session_token", query.get("session_token", [None])[0]),
    ):
        if value and _NOT_IN_A_CREDENTIAL.search(value):
            raise ValueError(
                f"Athena {name} must not contain spaces, line breaks or control "
                f"characters. Percent-encode it in the URL: a plain + there can "
                f"be read as a space"
            )

    output_location = _first(query, "output_location", "s3_staging_dir")
    if output_location and not output_location.lower().startswith("s3://"):
        raise ValueError(
            "Athena output_location must be an s3:// URI, e.g. s3://bucket/prefix/"
        )

    endpoint_url = _first(query, "endpoint_url")
    if endpoint_url:
        # Over plain HTTP the SQL, the results and a session token's header
        # would cross the network in the clear. A loopback address is the
        # exception, for a local emulator.
        endpoint = _parse_url(endpoint_url, "endpoint_url")
        # ``urlparse`` and the HTTP client disagree on such URLs: for
        # ``http://other.example\@127.0.0.1`` urlparse reports 127.0.0.1, but
        # the client connects to ``other.example``.
        if "\\" in endpoint_url or "@" in endpoint.netloc:
            raise ValueError(
                "Athena endpoint_url must not contain a backslash, a user name "
                "or a password"
            )
        scheme = endpoint.scheme.lower()
        loopback = endpoint.hostname in _LOOPBACK_HOSTS
        if not endpoint.hostname or not (
            scheme == "https" or (scheme == "http" and loopback)
        ):
            raise ValueError(
                "Athena endpoint_url must be an https:// URL (http:// is "
                "accepted only for a loopback address)"
            )

    workgroup = _first(query, "workgroup", "work_group") or DEFAULT_WORKGROUP
    # Repeat the parameter to name several workgroups; commas do not separate
    # them.
    history_workgroups = [
        name.strip() for name in query.get("history_workgroup", []) if name.strip()
    ]

    return {
        "region": region,
        "catalog": unquote(parsed.path.lstrip("/")) or DEFAULT_CATALOG,
        "workgroup": workgroup,
        "output_location": output_location,
        "schema": _first(query, "schema"),
        "access_key_id": access_key_id,
        "secret_access_key": secret_access_key,
        "session_token": session_token,
        "profile": profile,
        "endpoint_url": endpoint_url,
        "include_query_history": (_first(query, "include_query_history") or "").lower()
        in ("1", "true", "yes"),
        "history_workgroups": history_workgroups or [workgroup],
        "max_rows": _positive_int(
            _first(query, "max_rows"), DEFAULT_MAX_ROWS, "max_rows"
        ),
    }


# ----------------------------------------------------------------------
# Values
# ----------------------------------------------------------------------


def _to_bool(text: str) -> bool:
    return text.strip().lower() == "true"


def _to_decimal(text: str) -> Decimal:
    return Decimal(text)


def _to_date(text: str) -> date:
    return date.fromisoformat(text)


def _to_timestamp(text: str) -> datetime:
    """Parse a ``timestamp`` cell without dropping fractional digits.

    ``datetime.fromisoformat`` silently drops digits after the sixth, so a
    value with 7 to 9 significant digits is parsed as a ``pd.Timestamp``.
    Trailing zeros are ignored. More than nine digits, or a 7 to 9 digit value
    outside the pandas range, raises ``ValueError`` and the caller keeps the
    original text.
    """
    digits = len(text.partition(".")[2].rstrip("0"))
    if digits <= 6:
        return datetime.fromisoformat(text)
    if digits > 9:
        raise ValueError(f"more fractional digits than a timestamp holds: {text}")
    return pd.Timestamp(text)


# GetQueryResults returns every value as text next to the column's type name.
# Types not listed (varchar, char, json, array, map, row, varbinary, time, and
# timestamp with time zone, whose zone suffix the standard library cannot read)
# stay as the text Athena sent.
_CONVERTERS: dict[str, Callable[[str], Any]] = {
    "boolean": _to_bool,
    "tinyint": int,
    "smallint": int,
    "integer": int,
    "int": int,
    "bigint": int,
    "float": float,
    "real": float,
    "double": float,
    "decimal": _to_decimal,
    "date": _to_date,
    "timestamp": _to_timestamp,
}


def _converter_for(type_name: str) -> Callable[[str], Any] | None:
    """Return the converter for a result column's type, or ``None`` to keep text.

    Any parameters are dropped first, so ``decimal(10,2)`` reads as ``decimal``
    whether Athena reports them in the name or in separate precision fields.
    The rest of the name is kept, so ``timestamp(3) with time zone`` is not
    mistaken for ``timestamp``.
    """
    return _CONVERTERS.get(re.sub(r"\(.*\)", "", type_name).strip().lower())


def _convert(text: str | None, converter: Callable[[str], Any] | None) -> Any:
    """Turn one result cell into a Python value; unreadable text is kept as is."""
    if text is None or converter is None:
        return text
    try:
        return converter(text)
    except (ValueError, InvalidOperation):
        return text


def _clock_precision(value: datetime | time_of_day) -> str:
    """Milliseconds, Athena's own precision, unless *value* holds finer ones."""
    return "microseconds" if value.microsecond % 1000 else "milliseconds"


def _timestamp_text(value: datetime) -> str:
    """Write a naive datetime the way a ``TIMESTAMP`` literal takes it.

    Milliseconds, Athena's own precision, unless the value holds finer ones:
    cut to milliseconds it would no longer equal the ``timestamp(6)`` value it
    was read from, and a comparison with it would match nothing. A pandas
    ``Timestamp`` with nanoseconds is written with all nine digits.
    """
    if isinstance(value, pd.Timestamp) and value.nanosecond:
        return value.isoformat(sep=" ", timespec="nanoseconds")
    return value.isoformat(sep=" ", timespec=_clock_precision(value))


def _literal(value: Any) -> str:
    """Render *value* as the SQL literal Athena takes for a ``?`` placeholder.

    ``ExecutionParameters`` are literals in text form, not typed values, so a
    string has to arrive already quoted. Numbers are recognised by what they
    are, not by their class, because a value read out of a DataFrame is a
    ``numpy`` scalar: ``np.int64(5)`` is not an ``int``, and sent as ``'5'`` it
    would be compared as text.

    Raises:
        ValueError: *value* is NaN or infinite, or has more digits than a
            ``DECIMAL`` can hold. A bare ``nan`` would be read as a column
            name. Or it is a time of day with a time zone.
        TypeError: *value* is of a type with no literal here, such as a list.
            Its Python text would be compared as a string and match nothing.
    """
    if isinstance(value, Enum):
        # Before ``str`` and ``int``, which a member may also be.
        return _literal(value.value)
    if isinstance(value, np.datetime64):
        # Convert first, so NaT and nanoseconds are handled below.
        value = pd.Timestamp(value)
    elif isinstance(value, np.timedelta64):
        # numpy counts it as an integer. Converted, a NaT is NULL and any other
        # is refused below.
        value = pd.Timedelta(value)
    if value is None or value is pd.NaT or value is pd.NA:
        return "NULL"
    if isinstance(value, (bool, np.bool_)):
        return "true" if value else "false"
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError(f"Athena has no literal for {value!r}")
        if not value:
            # Zero fits whatever its exponent says (``0E+50``).
            return "DECIMAL '0'"
        digits, exponent = value.as_tuple()[1:]
        if max(len(digits) + exponent, -exponent, len(digits)) > _DECIMAL_DIGITS:
            raise ValueError(f"Athena has no literal for {value!r}")
        # No exponent notation: the engine reads ``1E-7`` as a double. Whole
        # numbers get an explicit DECIMAL, otherwise they are read as integers
        # and fail once they are larger than BIGINT.
        text = format(value, "f")
        return text if exponent < 0 else f"DECIMAL {_quoted_literal(text)}"
    if isinstance(value, numbers.Integral):
        number = int(value)
        # -2**63 is left out: the engine parses it as -(2**63), and 2**63
        # does not fit in BIGINT.
        if abs(number) < 2**63:
            return str(number)
        if abs(number) >= 10**_DECIMAL_DIGITS:
            raise ValueError(f"Athena has no literal for {value!r}")
        return f"DECIMAL {_quoted_literal(str(number))}"
    if isinstance(value, numbers.Real):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"Athena has no literal for {value!r}")
        # Always with an exponent: the engine reads a plain ``1.0`` as a
        # DECIMAL, and ``1.0 / 3`` would be decimal arithmetic. ``repr`` has the
        # digits that read back as exactly this value.
        text = repr(number).upper()
        return text if "E" in text else f"{text}E0"
    if isinstance(value, datetime):
        if value.tzinfo is not None:
            # The instant is kept, written in UTC with the zone named: the
            # form Athena documents for TIMESTAMP WITH TIME ZONE. An ISO offset
            # run onto the seconds (``...05.000+00:00``) is not one it reads.
            moment = value.astimezone(timezone.utc).replace(tzinfo=None)
            return f"TIMESTAMP {_quoted_literal(f'{_timestamp_text(moment)} UTC')}"
        return f"TIMESTAMP {_quoted_literal(_timestamp_text(value))}"
    if isinstance(value, date):
        return f"DATE {_quoted_literal(value.isoformat())}"
    if isinstance(value, time_of_day):
        if value.tzinfo is not None:
            # A zone such as Europe/Paris has no offset without a date, and
            # Athena's TIME has no zone: dropping it would change the value.
            raise ValueError("Athena has no literal for a time with a time zone")
        text = value.isoformat(timespec=_clock_precision(value))
        return f"TIME {_quoted_literal(text)}"
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"X{_quoted_literal(bytes(value).hex().upper())}"
    if isinstance(value, uuid.UUID):
        return f"UUID {_quoted_literal(str(value))}"
    if isinstance(value, str):
        return _quoted_literal(str(value))
    # The type and not the value, which may be a whole column of data.
    raise TypeError(f"Athena has no literal for a {type(value).__name__}")


def _is_header(row: dict[str, Any], columns: list[str]) -> bool:
    """Whether *row* repeats the column names, as the first row of a SELECT does."""
    cells = [cell.get("VarCharValue") for cell in row.get("Data", [])]
    return cells == columns


def _issued_here(query_text: str) -> bool:
    return query_text.lstrip().startswith(_QUERY_MARKER)


def _reads_as_select(query_text: str) -> bool:
    """Whether a statement's first keyword makes it a query rather than a write."""
    preamble = _STATEMENT_PREAMBLE.match(query_text)
    start = preamble.end() if preamble else 0
    return _QUERY_KEYWORD.match(query_text, start) is not None


def _is_table_keyword(name: exp.Identifier) -> bool:
    """Whether *name* is really the keyword of the query ``TABLE orders``.

    sqlglot reads that as a table or a column named ``TABLE`` with the alias
    ``orders``. The word is reserved, so a real name is always quoted.
    """
    return name.name.upper() == "TABLE" and not name.args.get("quoted")


class _VisibleCtes(NamedTuple):
    """The CTEs of one ``WITH`` that part of a statement can refer to."""

    # Where each name is first defined, and how many definitions count.
    positions: dict[str, int]
    count: int
    # Those of the ``WITH`` around this one.
    outer: _VisibleCtes | None


def _names_a_cte(name: str, visible: _VisibleCtes | None) -> bool:
    while visible is not None:
        if visible.positions.get(name, visible.count) < visible.count:
            return True
        visible = visible.outer
    return False


def _tables_outside_ctes(statement: exp.Expression) -> list[exp.Table]:
    """Return the bare table names in *statement* that are not names of CTEs.

    A CTE is visible to the query its ``WITH`` belongs to. Inside a CTE's own
    body only the CTEs before it are, and itself when the ``WITH`` is recursive.
    sqlglot's scopes are not used for this: they skip some tables, such as those
    of nested joins in parentheses. Athena ignores the case of names, quoted or
    not.

    One pass from the top, without recursion: a long ``UNION ALL`` is a tree
    thousands of levels deep.
    """
    tables: list[exp.Table] = []
    pending: list[tuple[exp.Expression, _VisibleCtes | None]] = [(statement, None)]
    while pending:
        node, visible = pending.pop()
        # A table function is a table with no name.
        if isinstance(node, exp.Table) and node.name and not node.db:
            if not _names_a_cte(node.name.lower(), visible):
                tables.append(node)
        # ``IS JSON WITH UNIQUE KEYS`` also has a ``with_``, which is a flag.
        with_ = node.args.get("with_")
        if isinstance(with_, exp.With):
            positions: dict[str, int] = {}
            for index, cte in enumerate(with_.expressions):
                positions.setdefault(cte.alias.lower(), index)
            for index, cte in enumerate(with_.expressions):
                count = index + 1 if with_.recursive else index
                pending.append((cte, _VisibleCtes(positions, count, visible)))
            visible = _VisibleCtes(positions, len(with_.expressions), visible)
        pending.extend(
            (child, visible) for child in node.iter_expressions() if child is not with_
        )
    return tables


def _is_foreign(table: exp.Table, catalog: str) -> bool:
    """Whether *table* is outside *catalog*, or is one of its metadata views."""
    if table.db.casefold() == _SYSTEM_SCHEMA:
        return True
    return bool(table.catalog) and table.catalog.casefold() != catalog.casefold()


def _bare_tables(query_text: str, catalog: str) -> list[exp.Table] | None:
    """Return the tables *query_text* names without a database.

    Names of CTEs are not tables and are left out. ``None`` means the statement
    is not to be used. Either its tables cannot be worked out: sqlglot does not
    parse the text, or reads part of it as something other than a query, or the
    statement reads a table function, which may query another catalog. Or one
    of them is not in *catalog*: whoever reads the history looks at the schema
    and the table only, and would link it to this catalog's table of that name.
    Or one is in the catalog's ``information_schema``.
    """
    try:
        statement = sqlglot.parse_one(query_text, read="athena")
        if isinstance(statement, exp.Block):
            # A comment or a second semicolon after the closing one makes a
            # block of the query and of parts that are empty.
            parts = [
                part
                for part in statement.expressions
                if part is not None and not isinstance(part, exp.Semicolon)
            ]
            if len(parts) != 1:
                return None
            statement = parts[0]
        queries = [statement, *(cte.this for cte in statement.find_all(exp.CTE))]
        if not all(isinstance(query, (exp.Query, exp.Values)) for query in queries):
            return None
        if any(_is_table_keyword(name) for name in statement.find_all(exp.Identifier)):
            return None
        for table in statement.find_all(exp.Table):
            # A table function has a call where a table has its name.
            if not isinstance(table.this, exp.Identifier):
                return None
            if _is_foreign(table, catalog):
                return None
        return _tables_outside_ctes(statement)
    except Exception as error:
        # Any error, not only a syntax one: sqlglot recurses, so deep nesting is
        # a RecursionError, and one statement must not end the history walk.
        logger.debug(
            "Could not find the tables of a history statement: %s",
            type(error).__name__,
        )
        return None


def _with_database(
    query_text: str, tables: list[exp.Table], database: str
) -> str | None:
    """Prefix *tables*, the bare ones in *query_text*, with the database it ran in.

    The history hands over text alone, and the catalog matches a bare name to
    any ingested schema that has a table called that. The prefix is spliced in
    where each name stands, so the rest of the text is kept as typed. ``None``
    means a name was not found where sqlglot says it stands.
    """
    starts: set[int] = set()
    for table in tables:
        start = table.this.meta.get("start")
        if not isinstance(start, int) or not query_text.startswith(
            (table.name, _quoted_identifier(table.name)), start
        ):
            return None
        starts.add(start)
    edges = [0, *sorted(starts), len(query_text)]
    pieces = [query_text[start:end] for start, end in zip(edges, edges[1:])]
    return f"{_quoted_identifier(database)}.".join(pieces)


def _ran_out_of_resources(state: str, reason: str, error_type: int | None) -> bool:
    """Whether Athena ended a valid query for needing too much; see the constants."""
    text = reason.strip().lower()
    if state == "CANCELLED":
        # Anywhere in the reason: it is Athena's own text, which does not quote
        # the SQL, and some surfaces put a prefix before the phrase.
        return _DATA_LIMIT_REASON in text
    if state != "FAILED":
        return False
    if error_type is not None:
        return error_type in _EXHAUSTED_ERROR_TYPES
    # Only at the start: a failure can quote a value from the SQL further on.
    return text.startswith(_EXHAUSTED_REASON)


def _ran_out_of_time(reason: str, error_type: int | None) -> bool:
    """Whether Athena's own timeout ended a query, told as in the function above."""
    if error_type is not None:
        return error_type in _TIMEOUT_ERROR_TYPES
    return reason.strip().lower().startswith(_TIMEOUT_REASONS)


def _relation_unavailable(error: AthenaQueryError) -> bool:
    """Whether a statement failed because the catalog lacks what it read."""
    return error.state == "FAILED" and error.reason.upper().startswith(
        _RELATION_UNAVAILABLE
    )


@contextmanager
def _naming_connection_errors() -> Iterator[None]:
    """Re-raise connection and credential errors with a message ``db_errors`` knows.

    ``auto_ontology.connectors.db_errors`` classifies errors by message text,
    and botocore's messages for these do not match it. Without this, profiling
    keeps sampling an endpoint that is down or that rejects the credentials, or
    with no credentials to send.
    """
    from botocore.exceptions import (
        BotoCoreError,
        ClientError,
        ConnectionClosedError,
        ConnectTimeoutError,
        HTTPClientError,
        NoCredentialsError,
        PartialCredentialsError,
        ProxyConnectionError,
        ReadTimeoutError,
    )

    try:
        yield
    except (ConnectTimeoutError, ReadTimeoutError, ConnectionClosedError) as error:
        raise RuntimeError(f"Could not connect to Athena: {error}") from error
    except ClientError as error:
        code = error.response.get("Error", {}).get("Code", "")
        problem = _CREDENTIAL_ERRORS.get(code)
        if problem is None:
            raise
        # AWS's own text is left out: for a signature error it can quote the
        # signed request, session token included. ``from None`` keeps it out of
        # a logged traceback too.
        raise RuntimeError(f"Could not connect to Athena: {problem} [{code}]") from None
    except (HTTPClientError, ProxyConnectionError) as error:
        # Whatever else went wrong while sending. Its text is the HTTP client's,
        # which quotes a header it refuses, session token included, or it is the
        # proxy's URL, in which botocore can fail to mask the password.
        # ``EndpointConnectionError`` and ``SSLError`` are neither, and are
        # raised unchanged below: they name only the endpoint and the reason.
        raise RuntimeError(
            "Could not connect to Athena: the request could not be sent or its "
            f"answer not read [{type(error).__name__}]"
        ) from None
    except BotoCoreError as error:
        names = [kind.__name__ for kind in type(error).__mro__]
        problem = next(
            (_NO_CREDENTIALS_ERRORS[n] for n in names if n in _NO_CREDENTIALS_ERRORS),
            None,
        )
        if problem is None:
            raise
        message = f"Could not connect to Athena: {problem}"
        if isinstance(error, (NoCredentialsError, PartialCredentialsError)):
            # These name a provider and a setting, never a value.
            raise RuntimeError(f"{message} [{error}]") from error
        # The others can repeat what a credential process or an endpoint
        # returned, so only the kind of error is kept.
        raise RuntimeError(f"{message} [{names[0]}]") from None


class AthenaDatabase(SQLDatabase):
    """Concrete :class:`SQLDatabase` backed by Amazon Athena through ``boto3``.

    Parameters
    ----------
    connection_string:
        ``athena://[key:secret@]region[/catalog][?workgroup=...&schema=...]``
    schemas:
        Optional ingestion allowlist of Glue databases. Empty or ``None`` means
        every database in the catalog. A ``?schema=`` in the URL seeds the same
        allowlist, so a connection pinned to one database needs no separate
        filter. AWS recommends filtering ``information_schema`` queries on large
        catalogs, so set one when the catalog holds many databases.
    """

    supports_statement_timeout = True

    @classmethod
    def ingest_scope_terms(
        cls, connection: Mapping[str, Any], schemas: list[str]
    ) -> list[str]:
        """The region, which decides whose catalog a catalog name refers to.

        ``AwsDataCatalog`` is a different Glue catalog in every region, so an
        edit that moves a connection to another region points the same name at
        other data and has to re-ingest. New credentials do not: rotating a
        key is the ordinary edit, and which account a key belongs to cannot be
        told without calling AWS.
        """
        region = str(connection.get("region") or "").strip().lower()
        try:
            region = _region_of(region)
        except ValueError:
            pass
        return [f"region={region}"]

    @classmethod
    def match_saved_schema(cls, requested: str, available: Sequence[str]) -> list[str]:
        folded = requested.casefold()
        return [name for name in available if name.casefold() == folded]

    def __init__(
        self,
        connection_string: str,
        schemas: list[str] | None = None,
    ) -> None:
        self._settings = _parse_connection_string(connection_string)
        self._catalog = str(self._settings["catalog"])
        self._workgroup = str(self._settings["workgroup"])

        allowlist = [s for s in (schemas or []) if s and s.strip()]
        pinned = self._settings["schema"]
        if not allowlist and pinned:
            allowlist = [str(pinned)]
        # Compared case-insensitively: Glue stores database names in lower case,
        # so a user typing "Sales" must still match the database named "sales".
        self._schema_names: list[str] = sorted(
            {s.strip().casefold(): s.strip() for s in allowlist}.values()
        )
        self._schema_filter: set[str] | None = (
            {s.casefold() for s in self._schema_names} if self._schema_names else None
        )
        if self._schema_filter:
            logger.info(
                "Athena ingestion restricted to schemas: %s",
                sorted(self._schema_filter),
            )

        self._max_rows = int(self._settings["max_rows"])
        # ``execute`` stops reading at max_rows without an error.
        self.result_row_cap = self._max_rows

        self._lock = threading.Lock()
        self._athena: Any = None

    # ------------------------------------------------------------------
    # Transport
    # ------------------------------------------------------------------

    def _client(self) -> Any:
        """Return the shared Athena client, creating it on first use.

        ``boto3`` is imported lazily so importing this module stays cheap. A
        client is safe to share between threads, so one serves every caller.
        """
        with self._lock:
            if self._athena is None:
                import boto3
                from botocore.config import Config

                session_arguments: dict[str, Any] = {
                    "region_name": self._settings["region"]
                }
                if self._settings["access_key_id"]:
                    session_arguments.update(
                        aws_access_key_id=self._settings["access_key_id"],
                        aws_secret_access_key=self._settings["secret_access_key"],
                        aws_session_token=self._settings["session_token"],
                    )
                elif self._settings["profile"]:
                    session_arguments["profile_name"] = self._settings["profile"]
                session = boto3.session.Session(**session_arguments)
                endpoint_url = self._settings["endpoint_url"]
                config_arguments: dict[str, Any] = {}
                # Plain HTTP is only allowed for loopback. Turn off proxies
                # from the environment for it, otherwise the request and its
                # session token would go to the proxy in clear text.
                if endpoint_url and urlparse(endpoint_url).scheme == "http":
                    config_arguments["proxies"] = {}
                self._athena = session.client(
                    "athena",
                    endpoint_url=endpoint_url,
                    config=Config(
                        user_agent_extra="auto-ontology",
                        connect_timeout=_CONNECT_TIMEOUT_S,
                        read_timeout=_READ_TIMEOUT_S,
                        retries={"mode": "standard", "max_attempts": 5},
                        # Ignore AWS_ENDPOINT_URL and the config file's
                        # endpoint: they would bypass the checks on the URL's
                        # ``endpoint_url``.
                        ignore_configured_endpoint_urls=True,
                        **config_arguments,
                    ),
                )
                logger.info(
                    "Opened Athena client for %s in %s (workgroup %s)",
                    self._catalog,
                    self._settings["region"],
                    self._workgroup,
                )
            return self._athena

    # ------------------------------------------------------------------
    # Identity
    # ------------------------------------------------------------------

    @property
    def dialect(self) -> str:
        """Return this engine's sqlglot dialect name.

        Must be a member of ``sqlglot.dialects.DIALECTS`` — callers pass it
        straight to sqlglot without translation. See ``CONNECTOR_REGISTRY``.
        """
        return "athena"

    @property
    def database_name(self) -> str:
        return self._catalog

    def qualify(self, schema: Optional[str], table: str) -> str:
        """Prepend the bound catalog: Athena names are ``catalog.schema.table``.

        Raises:
            ValueError: *schema* is missing. A two-part name is read as
                ``schema.table``, so emitting ``catalog.table`` would put the
                catalog in the schema position and quietly resolve elsewhere.
        """
        if not schema:
            raise ValueError(
                f"Athena requires a schema to qualify {table!r} "
                f"in catalog {self._catalog!r}"
            )
        return _qualified(self._catalog, schema, table)

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def execute(
        self,
        sql: str,
        parameters: Optional[list] = None,
        *,
        timeout_s: float | None = None,
    ) -> pd.DataFrame:
        """Run *sql* and return the result as a DataFrame.

        With *timeout_s*, a statement still running at the deadline is stopped
        with ``StopQueryExecution`` and :class:`StatementTimeout` is raised.
        Stopping matters beyond freeing the caller: an abandoned Athena query
        keeps scanning, and keeps billing, until it finishes on its own. The
        same stop is sent if polling is interrupted for any other reason.

        The deadline also covers reading the result, and at most ``max_rows``
        rows of it are read (50,000 unless the URL sets ``max_rows=``). A
        longer result is cut there and a warning is logged.

        Raises:
            StatementTimeout: *timeout_s* passed while the statement ran or
                while its result was being read.
        """
        return self._query(sql, parameters, timeout_s=timeout_s, cap_rows=True)

    @_naming_connection_errors()
    def _query(
        self,
        sql: str,
        parameters: Optional[list] = None,
        *,
        timeout_s: float | None = None,
        cap_rows: bool,
    ) -> pd.DataFrame:
        """Run *sql*; with *cap_rows*, stop reading its result at ``max_rows``.

        Callers running a user's query want the cap. The introspection methods
        do not: their result is as large as the catalog, not the data, and a
        catalog with more columns than the cap would have ``get_columns`` cut
        short, so whole tables would be ingested without their columns behind
        nothing louder than a warning.
        """
        client = self._client()
        started = time.monotonic()
        query_execution_id = self._start(client, sql, parameters)
        try:
            execution = self._wait(client, query_execution_id, timeout_s, started)
        except BaseException:
            self._stop(client, query_execution_id)
            raise
        if execution["Status"]["State"] != "SUCCEEDED":
            raise self._failure(execution, query_execution_id, timeout_s, started)
        return self._results(
            client,
            query_execution_id,
            execution,
            timeout_s=timeout_s,
            started=started,
            max_rows=self._max_rows if cap_rows else None,
        )

    def _start(self, client: Any, sql: str, parameters: Optional[list]) -> str:
        context: dict[str, str] = {"Catalog": self._catalog}
        # Bind the pinned schema when there is exactly one, so an unqualified
        # table reference in generated SQL resolves the way the user expects.
        if len(self._schema_names) == 1:
            context["Database"] = self._schema_names[0]
        request: dict[str, Any] = {
            "QueryString": f"{_QUERY_MARKER}\n{sql}",
            "QueryExecutionContext": context,
            "WorkGroup": self._workgroup,
        }
        # Left out when unset: the workgroup then supplies its own location, and
        # a workgroup that enforces its configuration ignores this one anyway.
        if self._settings["output_location"]:
            request["ResultConfiguration"] = {
                "OutputLocation": self._settings["output_location"]
            }
        # Not ``if parameters``: a numpy array of them has no truth value.
        if parameters is not None and len(parameters):
            request["ExecutionParameters"] = [_literal(value) for value in parameters]
        return str(client.start_query_execution(**request)["QueryExecutionId"])

    def _wait(
        self,
        client: Any,
        query_execution_id: str,
        timeout_s: float | None,
        started: float,
    ) -> dict[str, Any]:
        """Poll until the statement reaches a terminal state and return it.

        The deadline is read before each status request, so a statement past
        its cap is stopped without first waiting on one more call, and again
        before each sleep, so a slow request is not followed by a wait. A
        request already in flight is bounded by the client's own timeouts, not
        by *timeout_s*.

        Raises:
            StatementTimeout: *timeout_s* passed first. The caller stops the query.
        """
        delay = _POLL_INITIAL_S
        while True:
            if timeout_s is not None and time.monotonic() - started >= timeout_s:
                raise StatementTimeout(timeout_s)
            execution = client.get_query_execution(QueryExecutionId=query_execution_id)[
                "QueryExecution"
            ]
            if execution["Status"]["State"] in _TERMINAL_STATES:
                return execution
            pause = delay
            if timeout_s is not None:
                # Read again, because the status request takes time of its own:
                # sleeping after one that ran past the cap would leave the
                # statement running, and billing, for that much longer.
                remaining = timeout_s - (time.monotonic() - started)
                if remaining <= 0:
                    raise StatementTimeout(timeout_s)
                pause = min(delay, remaining)
            _sleep(pause)
            delay = min(delay * _POLL_BACKOFF, _POLL_MAX_S)

    def _stop(self, client: Any, query_execution_id: str) -> None:
        """Ask Athena to stop a statement; best effort, never raises."""
        try:
            with _naming_connection_errors():
                client.stop_query_execution(QueryExecutionId=query_execution_id)
        except Exception as error:
            # No traceback: it would include the error that led to the stop,
            # whose text from AWS can hold a session token.
            logger.warning(
                "Failed to stop Athena query %s; it may run to completion: %s",
                query_execution_id,
                error,
            )

    def _failure(
        self,
        execution: dict[str, Any],
        query_execution_id: str,
        timeout_s: float | None,
        started: float,
    ) -> Exception:
        status = execution["Status"]
        state = str(status["State"])
        error = status.get("AthenaError") or {}
        reason = str(
            status.get("StateChangeReason") or error.get("ErrorMessage") or ""
        ).strip()
        error_type = error.get("ErrorType")
        # Athena's own DML timeout (30 minutes unless the quota was raised) can
        # fire before the caller's cap; that is still a statement timeout.
        if timeout_s is not None and _ran_out_of_time(reason, error_type):
            return StatementTimeout.since(timeout_s, started)
        return AthenaQueryError(
            f"Athena query {state.lower()}: {reason or 'no reason given'}",
            query_execution_id=query_execution_id,
            state=state,
            error_category=error.get("ErrorCategory"),
            error_type=(
                _INSUFFICIENT_RESOURCES
                if _ran_out_of_resources(state, reason, error_type)
                else None
            ),
            reason=reason,
        )

    def _results(
        self,
        client: Any,
        query_execution_id: str,
        execution: dict[str, Any],
        *,
        timeout_s: float | None = None,
        started: float = 0.0,
        max_rows: int | None = None,
    ) -> pd.DataFrame:
        """Read the result pages into a DataFrame with typed values.

        The deadline is read before each page is requested and again when it
        arrives, so a statement that finished quickly cannot then spend minutes
        handing back millions of rows. The statement has already succeeded by
        now, so there is nothing left to stop: what a timeout here ends is the
        reading.

        With *max_rows*, reading stops once that many rows are held. Whether
        anything was left behind is known only by finding one row more, so the
        warning is logged when that row turns up.

        A NULL arrives as a cell with no ``VarCharValue`` and is read as
        ``None``. A cell Athena sends with an empty ``VarCharValue`` is an empty
        string and stays one.

        Raises:
            StatementTimeout: *timeout_s* passed before the last page was read.
        """
        columns: list[str] | None = None
        converters: list[Callable[[str], Any] | None] = []
        rows: list[list[Any]] = []
        truncated = False
        # Only a SELECT-style result repeats its column names as the first row;
        # DDL and utility statements (SHOW, DESCRIBE, EXPLAIN) start with data.
        header_expected = execution.get("StatementType") == "DML"

        pages = iter(
            client.get_paginator("get_query_results").paginate(
                QueryExecutionId=query_execution_id,
                PaginationConfig={"PageSize": _RESULT_PAGE_SIZE},
            )
        )
        while not truncated:
            # Before the request, as in ``_wait``: iterating is what sends it.
            if timeout_s is not None and time.monotonic() - started >= timeout_s:
                raise StatementTimeout.since(timeout_s, started)
            page = next(pages, None)
            if page is None:
                break
            # And after it: a page that arrives past the deadline is late
            # whether its rows are kept or are the ones the cap leaves behind.
            if timeout_s is not None and time.monotonic() - started >= timeout_s:
                raise StatementTimeout.since(timeout_s, started)
            result_set = page.get("ResultSet", {})
            page_rows = result_set.get("Rows", [])
            if not columns:
                info = result_set.get("ResultSetMetadata", {}).get("ColumnInfo", [])
                columns = [str(column["Name"]) for column in info]
                converters = [
                    _converter_for(str(column.get("Type", ""))) for column in info
                ]
            # The first row there is, which need not be on the first page.
            if header_expected and page_rows:
                header_expected = False
                if _is_header(page_rows[0], columns):
                    page_rows = page_rows[1:]
            for row in page_rows:
                if max_rows is not None and len(rows) >= max_rows:
                    truncated = True
                    break
                cells = [cell.get("VarCharValue") for cell in row.get("Data", [])]
                cells += [None] * (len(converters) - len(cells))
                rows.append(
                    [
                        _convert(text, convert)
                        for text, convert in zip(cells, converters)
                    ]
                )

        if truncated:
            logger.warning(
                "Athena result truncated at max_rows=%s; add a LIMIT or raise "
                "max_rows on the connection. Query %s",
                max_rows,
                query_execution_id,
            )

        if not columns:
            return pd.DataFrame()
        frame = pd.DataFrame(rows, columns=columns)
        # pandas reads integers beside a NULL as float64, which rounds anything
        # past 2**53: a BIGINT key would come back as a different key. Such a
        # column keeps its Python ints and None instead. By position, because
        # a result may repeat a column name.
        #
        # A float column is treated the same when it holds a NULL and a NaN,
        # which pandas would both show as NaN. With only one of them it stays
        # float64 (or all None, when there is nothing but NULLs).
        for position, convert in enumerate(converters):
            if convert not in (int, float):
                continue
            values = [row[position] for row in rows]
            if any(value is None for value in values) and (
                convert is int or any(value != value for value in values)
            ):
                frame.isetitem(position, pd.Series(values, dtype=object))
        return frame

    # ------------------------------------------------------------------
    # Schema introspection
    # ------------------------------------------------------------------

    def _information_schema(self, relation: str) -> str:
        """Return the quoted reference to one ``information_schema`` relation.

        Left unqualified by catalog: every statement runs with this connection's
        catalog as its execution context, which is how Athena documents reading
        a catalog's ``information_schema``.
        """
        return _qualified(_SYSTEM_SCHEMA, relation)

    def _schema_condition(self, column: str = "table_schema") -> str:
        """The ``WHERE`` condition selecting which schemas to introspect.

        The allowlist is pushed to the server: ``information_schema`` is a live
        read of the Glue Data Catalog, and unfiltered it lists every database.
        """
        if not self._schema_names:
            return f"{column} <> {_quoted_literal(_SYSTEM_SCHEMA)}"
        names = ", ".join(
            _quoted_literal(name.casefold()) for name in self._schema_names
        )
        return f"{column} IN ({names})"

    def _filter_by_schema(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Drop rows outside the allowlist, matching schema names case-insensitively."""
        if (
            self._schema_filter is None
            or frame.empty
            or "table_schema" not in frame.columns
        ):
            return frame
        keep = (
            frame["table_schema"].astype(str).str.casefold().isin(self._schema_filter)
        )
        return frame.loc[keep].reset_index(drop=True)

    def get_schemas(self) -> list[str]:
        """List the catalog's Glue databases, within the allowlist if there is one.

        Used by the connection test: it runs a real query, so it proves the
        credentials, the workgroup, the output location and the catalog all work.
        A connection pinned with ``?schema=`` lists that database alone, or
        nothing when the catalog has no database of that name.
        """
        frame = self._query(
            f"SELECT schema_name FROM {self._information_schema('schemata')} "
            f"WHERE {self._schema_condition('schema_name')} "
            "ORDER BY schema_name",
            cap_rows=False,
        )
        if frame.empty:
            return []
        return [str(name) for name in frame.iloc[:, 0].tolist()]

    def get_tables(self) -> pd.DataFrame:
        frame = self._query(
            f"""
            SELECT
                table_schema,
                table_name,
                CASE table_type
                    WHEN 'VIEW' THEN '{TableTypes.VIEW}'
                    ELSE '{TableTypes.BASE_TABLE}'
                END AS table_type
            FROM {self._information_schema("tables")}
            WHERE {self._schema_condition()}
            ORDER BY table_schema, table_name
        """,
            cap_rows=False,
        )
        if frame.empty:
            return pd.DataFrame(columns=_TABLE_SCHEMA)
        return self._filter_by_schema(frame)

    def get_columns(self) -> pd.DataFrame:
        frame = self._query(
            f"""
            SELECT
                table_schema,
                table_name,
                column_name,
                data_type,
                is_nullable = 'YES' AS is_nullable,
                ordinal_position
            FROM {self._information_schema("columns")}
            WHERE {self._schema_condition()}
            ORDER BY table_schema, table_name, ordinal_position
        """,
            cap_rows=False,
        )
        if frame.empty:
            return pd.DataFrame(columns=_COLUMN_SCHEMA)
        return self._filter_by_schema(frame)

    def get_views(self) -> pd.DataFrame:
        """Return view definitions, or nothing when the catalog cannot list them.

        A federated catalog is not required to implement
        ``information_schema.views``; one that does not fails the query instead
        of returning an empty result. That is not an ingestion error. Only a
        failure that says the relation is not there is read that way. One with
        any other cause (permissions, throttling, a cancelled or timed-out
        statement, a request that never ran) still raises, so ingestion does
        not quietly store a catalog without its views.
        """
        try:
            frame = self._query(
                f"""
                SELECT
                    table_schema,
                    table_name,
                    view_definition
                FROM {self._information_schema("views")}
                WHERE {self._schema_condition()}
                ORDER BY table_schema, table_name
            """,
                cap_rows=False,
            )
        except AthenaQueryError as error:
            if not _relation_unavailable(error):
                raise
            logger.debug(
                "Athena catalog %s does not expose information_schema.views",
                self._catalog,
                exc_info=True,
            )
            return pd.DataFrame(columns=_VIEW_SCHEMA)
        if frame.empty:
            return pd.DataFrame(columns=_VIEW_SCHEMA)
        return self._filter_by_schema(frame)

    def get_queries(self, hours: int = 24) -> pd.DataFrame:
        """Return recent successful ``SELECT`` statements from the workgroup history.

        Empty unless the connection opts in with ``include_query_history=true``:
        the statements may be other users' SQL, with the literal values they
        typed, and ingestion stores and embeds them.

        History is per workgroup. It is read from this connection's workgroup
        unless the URL names others with ``history_workgroup=``, which is what a
        connector running in its own cost-capped workgroup needs in order to see
        what analysts ran. Reading it takes ``athena:ListQueryExecutions`` and
        ``athena:BatchGetQueryExecution``; a workgroup that cannot be read is
        skipped rather than failing ingestion, as on Snowflake and BigQuery, and
        the others still contribute.

        A workgroup is shared by every database its users query, so a statement
        run with another catalog as its context, or with a database outside the
        schema allowlist, is left out, and so is one that names a table in
        another catalog. Bare table names in the others are given
        the database the statement ran in.
        """
        if not self._settings["include_query_history"]:
            return pd.DataFrame(columns=_QUERY_SCHEMA)
        window_start = datetime.now(timezone.utc) - timedelta(hours=int(hours))
        rows: list[tuple[datetime, str]] = []
        for workgroup in self._settings["history_workgroups"]:
            found: list[tuple[datetime, str]] = []
            try:
                self._read_workgroup_history(workgroup, window_start, found)
            except Exception:
                logger.exception(
                    "Failed to fetch Athena query history from workgroup %s",
                    workgroup,
                )
            # Kept when a later page failed: a long walk is many requests, and
            # one of them failing must not discard what the others returned.
            rows.extend(found)
        if not rows:
            return pd.DataFrame(columns=_QUERY_SCHEMA)
        rows.sort(key=lambda row: row[0], reverse=True)
        return pd.DataFrame(rows[:_QUERY_HISTORY_LIMIT], columns=_QUERY_SCHEMA)

    @_naming_connection_errors()
    def _read_workgroup_history(
        self,
        workgroup: str,
        window_start: datetime,
        rows: list[tuple[datetime, str]],
    ) -> None:
        """Add one workgroup's executions that ended since *window_start* to *rows*.

        Athena offers no filter by time and does not promise an order, so the
        walk is not cut short at an old execution or at a page of them: an
        execution inside the window may still be listed after it. Only the
        limits end the walk. They are per workgroup: a busy one must not use up
        the allowance and leave the next contributing only its first page.
        """
        client = self._client()

        examined = 0
        pages = client.get_paginator("list_query_executions").paginate(
            WorkGroup=workgroup,
            PaginationConfig={"PageSize": _HISTORY_BATCH_SIZE},
        )
        for page in pages:
            ids = page.get("QueryExecutionIds", [])
            if not ids:
                continue
            # Judged here and not after the batch, so that the warning is given
            # only when there was more to read.
            if len(rows) >= _QUERY_HISTORY_LIMIT:
                limit = f"{_QUERY_HISTORY_LIMIT} statements kept"
            elif examined >= _QUERY_HISTORY_SCAN_LIMIT:
                limit = f"{_QUERY_HISTORY_SCAN_LIMIT} executions examined"
            else:
                limit = None
            if limit:
                logger.warning(
                    "Athena query history of workgroup %s was not read to its end; "
                    "limit reached: %s",
                    workgroup,
                    limit,
                )
                break
            batch = client.batch_get_query_execution(QueryExecutionIds=ids)
            # Counted as listed, not as returned: an execution Athena hands
            # back unprocessed cost a request all the same, and a run of such
            # batches must still reach the scan limit.
            examined += len(ids)
            for execution in batch.get("QueryExecutions", []):
                # Judged by when it ended, never by when it was submitted: a
                # query can wait in a capacity reservation's queue for hours
                # and still finish inside the window.
                row = self._history_row(execution, window_start)
                if row is not None:
                    rows.append(row)

    def _history_row(
        self, execution: dict[str, Any], window_start: datetime
    ) -> tuple[datetime, str] | None:
        """Return ``(end_time, query_text)`` for an execution worth learning from."""
        status = execution.get("Status", {})
        if status.get("State") != "SUCCEEDED":
            return None
        if execution.get("StatementType") != "DML":
            return None
        # Separates SELECT from INSERT, MERGE, UNLOAD and CREATE TABLE AS. Older
        # executions lack it, and their text is read for the same answer below.
        substatement = execution.get("SubstatementType")
        if substatement and str(substatement).upper() != "SELECT":
            return None
        context = execution.get("QueryExecutionContext") or {}
        # An execution that names no catalog ran in the default one.
        catalog = str(context.get("Catalog") or DEFAULT_CATALOG)
        if catalog.casefold() != self._catalog.casefold():
            return None
        # An unqualified table name means the context database. Run from one
        # that was not ingested, it would be matched to a table of the same
        # name in one that was. An execution that names no database ran in the
        # default one, often because its tables are all qualified, so that one
        # is judged by its text below.
        named = context.get("Database")
        database = str(named or DEFAULT_DATABASE)
        ingested = (
            self._schema_filter is None or database.casefold() in self._schema_filter
        )
        if named and not ingested:
            return None
        query_text = str(execution.get("Query") or "").strip()
        if not query_text or _issued_here(query_text):
            return None
        if not substatement and not _reads_as_select(query_text):
            return None
        end_time = status.get("CompletionDateTime") or status.get("SubmissionDateTime")
        if end_time is None or end_time < window_start:
            return None
        # Left out when its tables cannot be worked out: a bare name still in
        # the text could be linked to a table in the wrong schema.
        tables = _bare_tables(query_text, self._catalog)
        if tables is None:
            return None
        if tables and (not ingested or database.casefold() == _SYSTEM_SCHEMA):
            return None
        qualified = _with_database(query_text, tables, database)
        return None if qualified is None else (end_time, qualified)

    def get_pks(self) -> pd.DataFrame:
        """The Glue Data Catalog declares no primary keys, so this is always empty."""
        return pd.DataFrame(columns=_PK_SCHEMA)

    def get_fks(self) -> pd.DataFrame:
        """The Glue Data Catalog declares no foreign keys, so this is always empty."""
        return pd.DataFrame(columns=_FK_SCHEMA)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def ping(self) -> None:
        """Verify the credentials, the workgroup, and that the catalog is readable."""
        self.execute(f"SELECT 1 FROM {self._information_schema('schemata')} LIMIT 1")

    def close(self) -> None:
        with self._lock:
            client, self._athena = self._athena, None
        if client is not None:
            try:
                client.close()
            except Exception:
                logger.debug("Failed to close Athena client", exc_info=True)
