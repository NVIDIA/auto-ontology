# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What an uploaded file is, from its bytes rather than its name.

Text formats have no magic bytes, so among those the name decides, once the
content is known to be text. Runs in the API server before anything is queued,
so it reads a file without parsing it.
"""

from __future__ import annotations

import zipfile
from pathlib import Path, PurePosixPath

from auto_ontology.documents.errors import (
    DocumentError,
    InvalidFileError,
    UnsupportedFileError,
)
from auto_ontology.documents.model import FileType

__all__ = ["detect_file_type"]

_SUPPORTED = "Upload a docx, pptx, html, pdf, txt, md or json file."

_TEXT_TYPES = {
    ".txt": FileType.TXT,
    ".md": FileType.MD,
    ".markdown": FileType.MD,
    ".html": FileType.HTML,
    ".htm": FileType.HTML,
    ".json": FileType.JSON,
}

#: How far into a file pdfium looks for the header.
_PDF_HEADER_WITHIN = 1024

_ZIP_MAGIC = b"PK\x03\x04"
_ZIP_ENTRY_MAGIC = b"PK\x01\x02"
_OLE_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
#: The stream an encrypted Office file keeps its content in, as OLE spells it.
_OLE_ENCRYPTED = "EncryptedPackage".encode("utf-16-le")

#: What an Office file may unpack to: python-docx and python-pptx hold it all
#: in memory.
_MAX_ZIP_BYTES = 512 * 1024 * 1024
_MAX_ZIP_ENTRIES = 10_000

_CONTENT_TYPES = "[Content_Types].xml"
_MAX_CONTENT_TYPES_BYTES = 4 * 1024 * 1024
#: What a part is packed with, by the Office file format. Python unpacks others
#: without a bound on the output.
_ZIP_METHODS = {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}
#: Media types, compared in lower case.
_MACRO_TYPES = (b"macroenabled.main+xml", b"vnd.ms-office.vbaproject")
_OFFICE_MAIN_TYPES = {
    b"openxmlformats-officedocument.wordprocessingml.document.main+xml": FileType.DOCX,
    b"openxmlformats-officedocument.presentationml.presentation.main+xml": (
        FileType.PPTX
    ),
}


def detect_file_type(path: Path, file_name: str) -> FileType:
    """The type of the file at *path*, which was uploaded as *file_name*.

    Raises :class:`UnsupportedFileError` for a type that is not read, and
    :class:`InvalidFileError` for one that is but is broken or too large.
    """
    raw = path.read_bytes()
    if not raw:
        raise InvalidFileError("The file is empty.")
    if raw.startswith(b"%PDF-"):
        return FileType.PDF
    if raw.startswith(_ZIP_MAGIC):
        return _office_type(path, raw)
    if raw.startswith(_OLE_MAGIC):
        if _OLE_ENCRYPTED in raw:
            raise UnsupportedFileError(
                "The file is password-protected. Remove the password and upload "
                "it again."
            )
        raise UnsupportedFileError(
            "Older Office formats are not supported. Save the file as docx or "
            "pptx and upload it again."
        )
    # Some programs write a few bytes before the header, and readers allow it.
    # Only for a name that says pdf: text may quote the header.
    if _is_named_pdf(file_name) and b"%PDF-" in raw[:_PDF_HEADER_WITHIN]:
        return FileType.PDF
    return _text_type(raw, file_name)


def _is_named_pdf(file_name: str) -> bool:
    return PurePosixPath(file_name).suffix.lower() == ".pdf"


def _office_type(path: Path, raw: bytes) -> FileType:
    # Counted before zipfile opens it, which builds an object for every entry.
    if raw.count(_ZIP_ENTRY_MAGIC) > _MAX_ZIP_ENTRIES:
        raise InvalidFileError("The file holds too many parts to open.")
    try:
        with zipfile.ZipFile(path) as archive:
            entries = archive.infolist()
            if sum(entry.file_size for entry in entries) > _MAX_ZIP_BYTES:
                raise InvalidFileError("The file is too large once unpacked.")
            if any(entry.flag_bits & 0x1 for entry in entries):
                raise UnsupportedFileError(
                    "The file is encrypted. Remove the encryption and upload it again."
                )
            if _CONTENT_TYPES not in archive.namelist():
                raise UnsupportedFileError(f"Zip files are not supported. {_SUPPORTED}")
            if archive.getinfo(_CONTENT_TYPES).file_size > _MAX_CONTENT_TYPES_BYTES:
                raise InvalidFileError("The file is not a valid Office document.")
            if any(entry.compress_type not in _ZIP_METHODS for entry in entries):
                raise InvalidFileError("The file is not a valid Office document.")
            # The size above is only what the file claims. Without a limit of
            # its own, a read unpacks everything before it compares the two.
            with archive.open(_CONTENT_TYPES) as part:
                content_types = part.read(_MAX_CONTENT_TYPES_BYTES).lower()
    except DocumentError:
        raise
    except Exception as exc:
        # Beyond BadZipFile, a bad part raises whatever its decompressor does.
        raise InvalidFileError("The file is damaged and cannot be opened.") from exc

    has_macros = any(kind in content_types for kind in _MACRO_TYPES) or any(
        PurePosixPath(entry.filename).name.lower() == "vbaproject.bin"
        for entry in entries
    )
    if has_macros:
        raise UnsupportedFileError(
            "Files with macros are not supported. Save the file as docx or pptx "
            "and upload it again."
        )
    for main_type, file_type in _OFFICE_MAIN_TYPES.items():
        if main_type in content_types:
            return file_type
    raise UnsupportedFileError(f"This Office format is not supported. {_SUPPORTED}")


def _text_type(raw: bytes, file_name: str) -> FileType:
    file_type = _TEXT_TYPES.get(PurePosixPath(file_name).suffix.lower())
    if file_type is None:
        raise UnsupportedFileError(f"This file type is not supported. {_SUPPORTED}")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise InvalidFileError("The file is not UTF-8 text.") from exc
    if "\0" in text:
        raise InvalidFileError("The file is not a text file.")
    if not text.strip():
        raise InvalidFileError("The file is empty.")
    return file_type
