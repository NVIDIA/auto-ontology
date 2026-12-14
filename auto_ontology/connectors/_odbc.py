# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ODBC connection string and error handling shared by Microsoft connectors."""

DEFAULT_DRIVER = "ODBC Driver 18 for SQL Server"


def odbc_value(value: str) -> str:
    """Brace-quote an ODBC attribute value so delimiters stay inside it."""
    return "{" + value.replace("}", "}}") + "}"


def sqlstate(error: BaseException) -> str | None:
    """Read the SQLSTATE that pyodbc puts first in the exception arguments."""
    args = error.args
    return args[0] if args and isinstance(args[0], str) else None
