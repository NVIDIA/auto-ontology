# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Client for Nemotron 3.5 Parse, which reads one page image per request.

Two request formats are in use, picked by the URL as in
:mod:`auto_ontology.utils.rerank`:

* ``…/parse`` (hosted, ``nvapi-`` keys) -- a multipart upload answered with
  ``{"content", "finish_reason", "usage"}``. The URL names the model.
* any other URL is the base of an OpenAI-compatible server (vLLM serving the
  published weights) and gets ``/chat/completions`` appended.

Both were written from public documentation, read 2026-12-25, and neither has
been run against a live endpoint: the API reference at
build.nvidia.com/nvidia/nemotron-3.5-parse and the Hugging Face model card.

The text is the same either way, a run of regions in reading order::

    <x_0.1><y_0.2>text<x_0.9><y_0.3><class_Text>

with boxes as fractions of the image and tables as LaTeX ``tabular``.
"""

from __future__ import annotations

import base64
import io
import logging
import random
import re
import threading
from collections import deque
from collections.abc import Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from types import TracebackType
from typing import Any, Self
from urllib.parse import urlsplit

import httpx
from PIL import Image

from auto_ontology.documents.errors import ParseFailedError, ParserUnavailableError
from auto_ontology.documents.limits import _positive
from auto_ontology.documents.model import Element, ElementKind, Locator
from auto_ontology.utils.model_config import resolve

logger = logging.getLogger(__name__)

PARSER_NAME = "nemotron-parse"

#: The largest page the model card recommends, width by height.
MAX_IMAGE_SIZE = (1664, 2048)

_ATTEMPTS = 4
_BACKOFF_SECONDS = 2.0
_BACKOFF_MAX_SECONDS = 30.0

# Boxes, classes, markdown text, and the text inside pictures. The leading
# tokens are part of the prompt the model was trained with.
_TASK_PROMPT = (
    "</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>"
)
_CHAT_MAX_TOKENS = 8744

# A page this uniform has nothing to read. About 340 pixels of a full-size
# page, less than half of a lone page number at body size.
_BLANK_INK_FRACTION = 0.0001
_INK_CONTRAST = 32


class PageReaderDownError(ParseFailedError):
    """The endpoint failed, not the image: the next image would fail as well."""


#: x1, y1, x2, y2 as fractions of the image.
Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Region:
    """One region of a page, with the class the model gave it."""

    label: str
    text: str
    box: Box | None = None


def parse_model() -> str:
    """The configured model id, stored as the parser version."""
    return resolve("PARSE", "MODEL")


def parsing_available() -> bool:
    """Whether an endpoint is configured to read pages and pictures.

    A self-hosted server may need no key; NVIDIA's hosted ones always do.
    """
    endpoint = resolve("PARSE", "ENDPOINT")
    if not endpoint:
        return False
    host = urlsplit(endpoint).hostname or ""
    return not host.endswith(".nvidia.com") or bool(resolve("PARSE", "API_KEY"))


def fit_image(image: Image.Image) -> Image.Image:
    """*image* as RGB on white, shrunk if needed to the size the model reads."""
    if image.has_transparency_data:
        rgba = image.convert("RGBA")
        image = Image.new("RGB", rgba.size, "white")
        image.paste(rgba, mask=rgba.getchannel("A"))
    else:
        image = image.convert("RGB")
    image.thumbnail(MAX_IMAGE_SIZE, Image.Resampling.LANCZOS)
    return image


def is_blank(image: Image.Image) -> bool:
    """Whether almost every pixel is the background, whatever its colour.

    Such an image is not sent: the model makes up text for it.
    """
    histogram = image.convert("L").histogram()
    background = histogram.index(max(histogram))
    ink = sum(
        count
        for level, count in enumerate(histogram)
        if abs(level - background) > _INK_CONTRAST
    )
    return ink <= sum(histogram) * _BLANK_INK_FRACTION


class ParseClient:
    """Reads images over a bounded number of concurrent requests.

    A context manager: leaving it drops the requests that have not started and
    ends the waits between retries, so one failure does not hold up a document
    that has already failed.
    """

    def __init__(self, transport: httpx.BaseTransport | None = None) -> None:
        if not parsing_available():
            raise ParserUnavailableError(
                "Reading pdf files and pictures needs a page reader, and none is "
                "configured. Set PARSE_ENDPOINT and PARSE_API_KEY."
            )
        endpoint = resolve("PARSE", "ENDPOINT").rstrip("/")
        self._hosted = endpoint.endswith("/parse")
        if self._hosted or endpoint.endswith("/chat/completions"):
            self._url = endpoint
        else:
            self._url = f"{endpoint}/chat/completions"
        self._model = parse_model()
        api_key = resolve("PARSE", "API_KEY")
        headers = {"Accept": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._http = httpx.Client(
            headers=headers,
            timeout=_positive("PARSE_TIMEOUT_SECONDS", 120),
            transport=transport,
        )
        self._concurrency = _positive("PARSE_MAX_CONCURRENCY", 4)
        self._pool = ThreadPoolExecutor(max_workers=self._concurrency)
        self._closing = threading.Event()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._closing.set()
        self._pool.shutdown(cancel_futures=True)
        self._http.close()

    def read_all[K](
        self, images: Iterable[tuple[K, Image.Image]]
    ) -> Iterator[tuple[K, Future[list[Region]]]]:
        """Read *images*, yielding each key with its result, in the given order.

        *images* is pulled only as requests free up, so a long document never
        has more than a few rendered pages in memory. ``Future.result()``
        raises :class:`ParseFailedError` for an image that could not be read.
        """
        window: deque[tuple[K, Future[list[Region]]]] = deque()
        for key, image in images:
            window.append((key, self._pool.submit(self.read, image)))
            if len(window) >= self._concurrency:
                # Wait here, so the next image is not made before it is needed.
                window[0][1].exception()
                yield window.popleft()
        yield from window

    def read(self, image: Image.Image) -> list[Region]:
        """The regions of one image, already fitted by :func:`fit_image`."""
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        body = self._request(buffer.getvalue())
        try:
            if self._hosted:
                content, finish = body["content"], body["finish_reason"]
            else:
                choice = body["choices"][0]
                content, finish = choice["message"]["content"], choice["finish_reason"]
        except (KeyError, IndexError, TypeError) as exc:
            raise PageReaderDownError(
                "The page reader returned an answer in an unknown format."
            ) from exc
        if finish != "stop":
            # Part of a page would be indexed as if it were all of it.
            raise ParseFailedError("There is too much on it to read in one pass.")
        if not isinstance(content, str):
            raise ParseFailedError("The page reader returned no text.")
        return split_regions(content)

    def _request(self, png: bytes) -> Any:
        """The decoded answer, retrying what may pass on its own."""
        delay = _BACKOFF_SECONDS
        for attempt in range(1, _ATTEMPTS + 1):
            wait = delay * random.uniform(0.75, 1.25)
            try:
                response = self._post(png)
            except httpx.TransportError as exc:
                problem = type(exc).__name__
            else:
                if response.is_success:
                    try:
                        return response.json()
                    except ValueError as exc:
                        raise PageReaderDownError(
                            "The page reader returned an answer in an unknown format."
                        ) from exc
                problem = f"HTTP {response.status_code}"
                if response.status_code not in (408, 429) and (
                    response.status_code < 500
                ):
                    logger.warning("Parse %s: %s", problem, response.text[:500])
                    raise _refusal(response.status_code)
                asked = response.headers.get("Retry-After", "")
                if asked.isdecimal():
                    wait = max(wait, min(int(asked), _BACKOFF_MAX_SECONDS))
            logger.warning("Parse attempt %d/%d: %s", attempt, _ATTEMPTS, problem)
            if attempt == _ATTEMPTS or self._closing.wait(wait):
                break
            delay = min(delay * 2, _BACKOFF_MAX_SECONDS)
        raise PageReaderDownError(
            f"The page reader did not answer ({problem}). Try again later."
        )

    def _post(self, png: bytes) -> httpx.Response:
        if self._hosted:
            return self._http.post(
                self._url, files={"document": ("page.png", png, "image/png")}
            )
        data_uri = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
        return self._http.post(
            self._url,
            json={
                "model": self._model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": _TASK_PROMPT},
                            {"type": "image_url", "image_url": {"url": data_uri}},
                        ],
                    }
                ],
                "temperature": 0,
                "top_k": 1,
                "repetition_penalty": 1.1,
                "max_tokens": _CHAT_MAX_TOKENS,
                # The region tokens are special tokens, dropped by default.
                "skip_special_tokens": False,
            },
        )


def _refusal(status: int) -> ParseFailedError:
    if status in (400, 413, 415, 422):
        return ParseFailedError(f"The page reader refused the image (HTTP {status}).")
    return PageReaderDownError(
        f"The page reader refused the request (HTTP {status}). An administrator "
        "should check PARSE_ENDPOINT, PARSE_API_KEY and PARSE_MODEL."
    )


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

_REGION = re.compile(
    r"<x_([\d.]+)><y_([\d.]+)>(.*?)<x_([\d.]+)><y_([\d.]+)><class_([^>]+)>",
    re.DOTALL,
)
# Region tokens without a partner, and the model's marks for a continued table
# and an unreadable character.
_STRAY_TOKENS = re.compile(
    r"<[xy]_[\d.]+>|<class_[^>]+>|<tbc>|\\<\|unk\|\\>|\\unknown\b"
)


def split_regions(content: str) -> list[Region]:
    """The regions of the model's answer, in its reading order.

    Text outside any region is kept as one, and a region repeated word for
    word in the same place, which the model does when it loops, is dropped.
    """
    regions: list[Region] = []
    seen: set[str] = set()

    def add(text: str, label: str, box: Box | None) -> None:
        text = _STRAY_TOKENS.sub("", text).strip()
        if text:
            regions.append(Region(label, text, box))

    end = 0
    for match in _REGION.finditer(content):
        add(content[end : match.start()], "Text", None)
        end = match.end()
        if match.group(0) in seen:
            continue
        seen.add(match.group(0))
        x1, y1, text, x2, y2, label = match.groups()
        try:
            box = (float(x1), float(y1), float(x2), float(y2))
        except ValueError:
            box = None
        add(text, label, box)
    add(content[end:], "Text", None)
    return regions


_HEADING = re.compile(r"(#{1,6})\s+")
_BOLD = re.compile(r"^\*\*(.+)\*\*$")
_HEADING_LEVELS = {"Title": 1, "Section-header": 2}


def to_elements(regions: Iterable[Region], locator: Locator) -> list[Element]:
    """*regions* as document elements, all at *locator*."""
    elements: list[Element] = []
    for region in regions:
        if region.label in _HEADING_LEVELS:
            marks = _HEADING.match(region.text)
            text = region.text[marks.end() :] if marks else region.text
            elements.append(
                Element(
                    ElementKind.HEADING,
                    _BOLD.sub(r"\1", text),
                    locator,
                    level=len(marks[1]) if marks else _HEADING_LEVELS[region.label],
                )
            )
        elif region.label == "Picture":
            elements.append(
                Element(ElementKind.FIGURE, region.text, locator, from_image=True)
            )
        elif region.label in ("Table", "Chart"):
            for is_table, text in _split_tables(region.text):
                kind = ElementKind.TABLE if is_table else ElementKind.PARAGRAPH
                elements.append(Element(kind, text, locator))
        else:
            elements.append(Element(ElementKind.PARAGRAPH, region.text, locator))
    return elements


def to_markdown(regions: Iterable[Region]) -> str:
    """*regions* as one text, for a picture that stays a single element."""
    return "\n\n".join(element.text for element in to_elements(regions, Locator()))


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

_TABULAR = re.compile(r"\\begin\{tabular\}(.*?)\\end\{tabular\}", re.DOTALL)
_RULE = re.compile(
    r"\\(?:hline|toprule|midrule|bottomrule|cline\s*\{[^}]*\})(?![a-zA-Z])"
)
_STYLE = re.compile(r"\\(?:textbf|textit|emph|underline|thead)\s*\{([^{}]*)\}")
_ESCAPED = re.compile(r"\\([&%$#_{}*])")
_BREAK = re.compile(r"\\newline\b|<br\s*/?>|\s+", re.IGNORECASE)

# The model writes the spans, so a page can ask for any number: a wider table
# than this is a misreading, not a table.
_MAX_COLUMNS = 512


def _split_tables(text: str) -> Iterator[tuple[bool, str]]:
    """*text* cut at its tables: (is a table, markdown).

    A table that cannot be converted keeps its source as plain text. Its words
    stay searchable, and nothing downstream takes it for a grid.
    """
    if text.startswith("|"):
        yield True, text
        return
    end = 0
    for match in _TABULAR.finditer(text):
        if before := text[end : match.start()].strip():
            yield False, before
        end = match.end()
        table = _tabular_to_markdown(match[1])
        if table is None:
            yield False, match[0]
        elif table:
            yield True, table
    if after := text[end:].strip():
        yield False, after


def _tabular_to_markdown(source: str) -> str | None:
    """A ``tabular`` body, column spec first, as a markdown table.

    A merged cell's text is repeated in every cell it covers, so each row still
    says what it is about when a long table is split. ``None`` if malformed.
    """
    try:
        _, start = _argument(source, 0)
        rows = _rows(source[start:])
    except ValueError:
        return None
    if not rows:
        return ""
    width = max(len(row) for row in rows)
    lines = ["| " + " | ".join(row + [""] * (width - len(row))) + " |" for row in rows]
    lines.insert(1, "|" + " --- |" * width)
    return "\n".join(lines)


def _rows(body: str) -> list[list[str]]:
    rows: list[list[str]] = []
    # Column -> (rows still covered, text) for merged cells above.
    covered: dict[int, tuple[int, str]] = {}
    for source in _split_top(_RULE.sub("", body), r"\\"):
        if not source.strip():
            continue
        row: list[str] = []
        below: dict[int, tuple[int, str]] = {}
        for cell in _split_top(source, "&"):
            text, row_span, column_span = _cell(cell)
            for _ in range(column_span):
                column = len(row)
                if column >= _MAX_COLUMNS:
                    raise ValueError("too many columns")
                left, above = covered.get(column, (0, ""))
                # A covered cell is still written out, empty.
                if left and not text:
                    row.append(above)
                    below[column] = (left - 1, above)
                else:
                    row.append(text)
                    below[column] = (row_span - 1, text)
        covered = below
        if any(row):
            rows.append(row)
    return rows


def _cell(source: str) -> tuple[str, int, int]:
    """One cell's text, row span and column span."""
    text = source.strip()
    spans = {"multirow": 1, "multicolumn": 1}
    while command := re.match(r"\\(multirow|multicolumn)\s*(?=\{)", text):
        count, end = _argument(text, command.end())
        _, end = _argument(text, end)
        inner, end = _argument(text, end)
        if not count.strip().isdecimal() or int(count) < 1:
            raise ValueError("bad span")
        spans[command[1]] = int(count)
        text = f"{inner}{text[end:]}".strip()
    while (plain := _STYLE.sub(r"\1", text)) != text:
        text = plain
    text = _ESCAPED.sub(r"\1", _BREAK.sub(" ", text)).strip()
    return text.replace("|", r"\|"), spans["multirow"], spans["multicolumn"]


def _argument(text: str, start: int) -> tuple[str, int]:
    """The braced argument at *start*, and the position after it."""
    while start < len(text) and text[start].isspace():
        start += 1
    if text[start : start + 1] != "{":
        raise ValueError("expected an argument")
    depth = 0
    position = start
    while position < len(text):
        char = text[position]
        if char == "\\":
            position += 1
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1 : position], position + 1
        position += 1
    raise ValueError("unbalanced braces")


def _split_top(text: str, separator: str) -> list[str]:
    """*text* split at *separator*, ignoring those escaped or inside braces."""
    parts: list[str] = []
    depth = start = position = 0
    while position < len(text):
        if depth == 0 and text.startswith(separator, position):
            parts.append(text[start:position])
            position += len(separator)
            start = position
            continue
        char = text[position]
        if char == "\\":
            position += 1
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth < 0:
                raise ValueError("unbalanced braces")
        position += 1
    if depth:
        raise ValueError("unbalanced braces")
    parts.append(text[start:])
    return parts
