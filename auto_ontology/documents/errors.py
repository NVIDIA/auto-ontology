# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Failures whose message is written for the person who uploaded the file."""

from __future__ import annotations


class DocumentError(Exception):
    """The document cannot be processed. ``str(exc)`` is shown to the user."""


class UnsupportedFileError(DocumentError):
    """Not a file type we read, or one we refuse (macros, encryption)."""


class InvalidFileError(DocumentError):
    """The right type, but the content is broken, too deep or too large."""


class ParserUnavailableError(DocumentError):
    """This type needs an endpoint that is not configured."""


class ParseFailedError(DocumentError):
    """The parser ran and could not read the file."""
