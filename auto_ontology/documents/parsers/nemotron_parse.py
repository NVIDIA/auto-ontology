# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The page reader's client: one page image per request, to Nemotron 3.5 Parse.

Two request formats are in use, picked by the URL as in
:mod:`auto_ontology.utils.rerank`:

* ``…/parse`` (hosted, ``nvapi-`` keys) -- a multipart upload answered with
  ``{"content", "finish_reason", "usage"}``. The URL names the model.
* any other URL is the base of an OpenAI-compatible server (vLLM serving the
  published weights) and gets ``/chat/completions`` appended.

Both were written from public documentation, read 2026-12-25: the API reference at
build.nvidia.com/nvidia/nemotron-3.5-parse and the Hugging Face model card. Only
the second has read pages from a live endpoint, inference-api.nvidia.com.

The text is the same either way, a run of regions in reading order::

    <x_0.1><y_0.2>text<x_0.9><y_0.3><class_Text>

with boxes as fractions of the image. The API reference shows tables as LaTeX
``tabular``; the model also writes them as HTML or markdown, so all are read.
"""

from __future__ import annotations

import base64
import io
import itertools
import logging
import random
import re
import threading
import unicodedata
from collections import deque
from collections.abc import Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from html.parser import HTMLParser
from types import TracebackType
from typing import Any, Self
from urllib.parse import urlsplit

import httpx
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage, spatial

from auto_ontology.documents.errors import ParseFailedError, ParserUnavailableError
from auto_ontology.documents.model import Element, ElementKind, Locator
from auto_ontology.utils.model_config import resolve

logger = logging.getLogger(__name__)

PARSER_NAME = "nemotron-parse"

#: The largest page the model card recommends, width by height.
MAX_IMAGE_SIZE = (1664, 2048)

# Pages sent at once per document, and how long each request may take.
_MAX_CONCURRENCY = 4
_TIMEOUT_SECONDS = 120

_ATTEMPTS = 4
# A request that got no answer has already waited _TIMEOUT_SECONDS, so
# more than one more try would hold up the queue for a service that is down.
_TIMED_OUT_ATTEMPTS = 2
# Being over a quota passes with time, and a quota is often counted per minute:
# these attempts wait longer than one.
_RATE_LIMITED_ATTEMPTS = 7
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
# Above the grain of a scanned empty page and below pale grey text on white. Text
# taken for noise is lost without a trace, so this errs towards sending.
_INK_CONTRAST = 24
# How far from the edge the black marks of a scanner reach, as a fraction of the
# page. On the scans this was tried on, the furthest reached 0.03.
_EDGE_STRIP = 0.04
# How bright, of 255, a colour is when it can be lost on a white background, or
# on a black one.
_LIGHT = 192
_DARK = 64

# Where a page may be cut in two, as fractions of its height, and the most a
# scan is expected to be tilted, as a fraction of its width.
_CUT_RANGE = (0.3, 0.7)
_MAX_TILT = 0.02
# What counts as ink on the way of a cut. Where lines of text are so close that
# the blur around their letters touches, only the second leaves a gap.
_CUT_CONTRASTS = (_INK_CONTRAST, 64)
# An unbroken straight line this long, in pixels, is a table's rule, not text.
_RULE_PIXELS = 60

# An answer with fewer letters than this share of those on the page has left out
# part of it. On 58 scanned pages the six that had lost a large part were at 0.27
# to 0.56, and most of the others at 0.8 to 1.1.
_MIN_LETTERS_READ = 0.6
# Below this many letters on the page the share says little.
_MIN_LETTERS = 100
# How far from the background a letter is, and its height in pixels. Lower
# than this are dots and dashes, and higher are drawings.
_LETTER_CONTRAST = 90
_LETTER_HEIGHTS = (6, 80)
# The gap between two letters of a word is less than this many letter heights;
# the gap between two lines is usually more.
_WORD_GAP = 1.2
# How far up the page an answer may end from where it began, as a fraction of its
# height, and still be of a page that is the right way up.
_MAX_RISE = 0.1


class PageReaderDownError(ParseFailedError):
    """The endpoint failed, not the image: the next image would fail as well."""


class CutOffError(ParseFailedError):
    """The answer ended before the image did."""


class NoAnswerError(PageReaderDownError):
    """The endpoint is unreachable, overloaded or failing, whatever it is sent.

    Unlike a refusal or an address that is not valid, no setting is known to be
    wrong.
    """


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
    try:
        host = urlsplit(endpoint).hostname or ""
    except ValueError:
        return False
    return not host.endswith(".nvidia.com") or bool(resolve("PARSE", "API_KEY"))


def fit_image(image: Image.Image) -> Image.Image:
    """*image* as opaque RGB, shrunk if needed to the size the model reads."""
    if image.mode.startswith("I;16"):
        # Pillow would clip 16-bit grey at 255, which turns most of it white.
        image = image.convert("I").point(lambda level: level * (1 / 257)).convert("L")
        # Still a 16-bit level, which means nothing in the 8-bit image.
        image.info.pop("transparency", None)
    elif image.mode in ("I", "F"):
        image = _stretched(image)
    if image.has_transparency_data:
        rgba = image.convert("RGBA")
        image = Image.new("RGB", rgba.size, _background(rgba))
        image.paste(rgba, mask=rgba.getchannel("A"))
    else:
        image = image.convert("RGB")
    image.thumbnail(MAX_IMAGE_SIZE, Image.Resampling.LANCZOS)
    return image


def _stretched(image: Image.Image) -> Image.Image:
    """32-bit levels as 8-bit grey. They have no fixed range, so use the image's."""
    low, high = image.getextrema()
    if high == low:
        return Image.new("L", image.size, "white")
    scale = 255 / (high - low)
    offset = -low * scale
    return image.convert("F").point(lambda level: level * scale + offset).convert("L")


def _background(rgba: Image.Image) -> str:
    """The colour to put behind a transparent picture: white, or black for one
    made for a dark slide, whose light text would vanish on white."""
    opaque = rgba.getchannel("A").point(lambda alpha: 255 if alpha >= 128 else 0)
    histogram = rgba.convert("L").histogram(opaque)
    enough = rgba.width * rgba.height * _BLANK_INK_FRACTION
    light, dark = sum(histogram[_LIGHT:]), sum(histogram[:_DARK])
    return "black" if light > enough >= dark else "white"


def is_blank(image: Image.Image) -> bool:
    """Whether almost every pixel is the background, whatever its colour.

    Such an image is not sent: the model makes up text for it.
    """
    # Each channel by itself: colours can differ and still be equally bright.
    return not any(
        _has_ink(channel.histogram()) for channel in image.convert("RGB").split()
    )


def is_blank_page(image: Image.Image, *, top: bool = True, bottom: bool = True) -> bool:
    """Whether a page is blank but for the marks a scanner leaves at its edges.

    Only what touches an edge and stays close to it is such a mark. Anything
    else counts, however near the edge: it can be a page number or a footnote.
    *top* and *bottom* say whether those sides of *image* are edges of the page
    or where it was cut.
    """
    if is_blank(image):
        return True
    ink = _contrast(image) > _INK_CONTRAST
    enough = ink.size * _BLANK_INK_FRACTION
    height, width = ink.shape
    y, x = int(height * _EDGE_STRIP), int(width * _EDGE_STRIP)
    inside = (
        slice(y if top else 0, height - y if bottom else height),
        slice(x, -x or width),
    )
    if ink[inside].sum() > enough:
        return False
    shapes, _ = ndimage.label(ink, np.ones((3, 3)))
    sides = [shapes[:, 0], shapes[:, -1]]
    sides += [shapes[0]] * top + [shapes[-1]] * bottom
    marks = np.setdiff1d(np.concatenate(sides), shapes[inside])
    return int((ink & ~np.isin(shapes, marks)).sum()) <= enough


def _has_ink(histogram: list[int]) -> bool:
    background = histogram.index(max(histogram))
    ink = sum(
        count
        for level, count in enumerate(histogram)
        if abs(level - background) > _INK_CONTRAST
    )
    return ink > sum(histogram) * _BLANK_INK_FRACTION


def _halves(image: Image.Image) -> list[tuple[Image.Image, float, float]]:
    """*image* cut in two between lines of text, or nothing if it has no gap.

    Each half comes with its top and its height as fractions of the whole. The
    cut follows the tilt of the page, so it runs beside a row and not through it.
    Everything on the page is in exactly one half: with no overlap, no row is
    read twice.
    """
    cut = _cut(image)
    if cut is None:
        return []
    (left, right), (width, height) = cut, image.size
    top, bottom = min(left, right), max(left, right)
    background = tuple(
        histogram.index(max(histogram))
        for histogram in (channel.histogram() for channel in image.split())
    )
    upper = image.crop((0, 0, width, bottom))
    # What is past the line belongs to the other half.
    ImageDraw.Draw(upper).polygon(
        [(0, left), (width, right), (width, height), (0, height)], fill=background
    )
    lower = image.crop((0, top, width, height))
    ImageDraw.Draw(lower).polygon(
        [(0, left - top), (width, right - top), (width, -1), (0, -1)], fill=background
    )
    return [
        (upper, 0.0, bottom / height),
        (lower, top / height, (height - top) / height),
    ]


def _cut(image: Image.Image) -> tuple[int, int] | None:
    """Where a line through the tallest gap near the middle meets the two sides.

    ``None`` if there is no line that touches nothing but vertical rules.
    """
    contrast = _contrast(image)
    cuts = (_clear_line(contrast > least) for least in _CUT_CONTRASTS)
    return next(filter(None, cuts), None)


def _contrast(image: Image.Image) -> np.ndarray:
    """How far each pixel is from the background, in the channel that shows most.

    Each channel by itself: colours can differ and still be equally bright.
    """
    contrast = np.zeros((image.height, image.width), np.int16)
    for channel in image.convert("RGB").split():
        levels = np.asarray(channel).astype(np.int16)
        background = np.bincount(levels.ravel()).argmax()
        np.maximum(contrast, abs(levels - background), out=contrast)
    return contrast


def _clear_line(ink: np.ndarray) -> tuple[int, int] | None:
    height, width = ink.shape
    ink = ink & ~_vertical_rules(ink)
    rows, columns = np.nonzero(ink)

    def profile(tilt: int, step: int = 1) -> np.ndarray:
        """The ink along each line that is *tilt* pixels lower at the right."""
        lines = rows[::step] - np.rint(columns[::step] * tilt / width).astype(int)
        return np.bincount(lines.clip(0, height - 1), minlength=height)

    # Lines along the text are the ones that are either full or empty.
    most = int(width * _MAX_TILT)
    step = len(rows) // 100_000 + 1
    tilt = max(
        sorted(range(-most, most + 1), key=abs),
        key=lambda tilt: int((profile(tilt, step) ** 2).sum()),
    )
    first, last = (int(height * fraction) for fraction in _CUT_RANGE)
    clear = profile(tilt)[first:last] == 0
    gaps = [
        (len(gap), -abs(gap[len(gap) // 2] + first - height // 2), gap[len(gap) // 2])
        for gap in np.split(np.arange(len(clear)), np.flatnonzero(np.diff(clear)) + 1)
        if len(gap) and clear[gap[0]]
    ]
    if not gaps:
        return None
    left = int(max(gaps)[2]) + first
    return left, min(max(left + tilt, 1), height - 1)


def _vertical_rules(ink: np.ndarray) -> np.ndarray:
    """The part of *ink* in unbroken vertical runs too long to be a letter."""
    height = len(ink)
    if height < _RULE_PIXELS:
        return np.zeros_like(ink)
    counts = np.cumsum(np.pad(ink, ((1, 0), (0, 0))), axis=0, dtype=np.int32)
    full = counts[_RULE_PIXELS:] - counts[:-_RULE_PIXELS] == _RULE_PIXELS
    # Every pixel within a full run of that length.
    starts = np.cumsum(np.pad(full, ((1, 0), (0, 0))), axis=0, dtype=np.int32)
    index = np.arange(height)
    return (
        starts[np.minimum(index + 1, len(full))]
        > starts[np.clip(index - _RULE_PIXELS + 1, 0, len(full))]
    )


def _share_read(regions: list[Region], content: str, image: Image.Image) -> float:
    """About how much of the text on *image* is in its answer, 1 being all.

    An estimate: letters that touch are told apart by their width only. 1 if
    there is too little to compare.
    """
    text = _plain_text(regions)
    # Each of these is drawn as several shapes, so the two cannot be compared.
    wide = sum(unicodedata.east_asian_width(character) in "WF" for character in text)
    read = _letters_read(regions)
    if wide * 2 > read:
        return 1.0
    shown = _letters(image, _silent_pictures(content))
    return read / shown if shown >= _MIN_LETTERS else 1.0


def _plain_text(regions: list[Region]) -> str:
    texts = (element.text for element in to_elements(regions, Locator()))
    return _LATEX_COMMAND.sub("", " ".join(texts))


def _letters_read(regions: list[Region]) -> int:
    return sum(character.isalnum() for character in _plain_text(regions))


def _letters(image: Image.Image, pictures: Iterable[Box] = ()) -> int:
    """About how many letters and digits *image* shows outside *pictures*."""
    boxes = _shapes(image, pictures)
    heights, widths = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    least, most = _LETTER_HEIGHTS
    sized = (heights >= least) & (heights < most)
    single = sized & (widths * 0.4 <= heights)
    if not single.any():
        return 0
    usual = np.median(heights[single])
    # Letters that touch are one shape, as wide as all of them.
    counts = np.maximum(1, np.rint(widths / (usual * 0.8)))
    return int(counts[sized & (heights >= usual * 0.6)].sum())


def _shapes(image: Image.Image, pictures: Iterable[Box] = ()) -> np.ndarray:
    """The top, left, bottom and right of each shape on *image* that is no rule."""
    ink = _contrast(image) > _LETTER_CONTRAST
    ink &= ~(_vertical_rules(ink) | _vertical_rules(ink.T).T)
    height, width = ink.shape
    for x1, y1, x2, y2 in pictures:
        ink[
            int(y1 * height) : int(y2 * height) + 1,
            int(x1 * width) : int(x2 * width) + 1,
        ] = False
    shapes = ndimage.find_objects(ndimage.label(ink, np.ones((3, 3)))[0])
    boxes = [(y.start, x.start, y.stop, x.stop) for y, x in shapes]
    return np.array(boxes, dtype=int).reshape(-1, 4)


def _is_sideways(image: Image.Image) -> bool:
    """Whether the text on *image* runs up or down it instead of across.

    The letter closest to another one is next to it in the same word.
    """
    boxes = _shapes(image)
    # The longer side, which is the width of a letter that lies on its side.
    sizes = (boxes[:, 2:] - boxes[:, :2]).max(axis=1)
    least, most = _LETTER_HEIGHTS
    sized = (sizes >= least) & (sizes < most)
    if not sized.any():
        return False
    usual = np.median(sizes[sized])
    letters = boxes[sized & (sizes >= usual * 0.6)]
    if len(letters) < _MIN_LETTERS:
        return False
    centres = (letters[:, :2] + letters[:, 2:]) / 2
    distances, nearest = spatial.KDTree(centres).query(centres, k=2)
    down, across = abs(centres[nearest[:, 1]] - centres).T
    in_word = distances[:, 1] < usual * _WORD_GAP
    return bool((down > across)[in_word].sum() * 2 > in_word.sum())


def _runs_up(regions: list[Region]) -> bool:
    """Whether *regions* begin at the bottom, as those of an upside-down page do.

    The model can read such a page in part, and gives it in the order of its text.
    """
    boxes = [region.box for region in regions if region.box is not None]
    if not boxes:
        return False
    (_, top, _, bottom), (_, last_top, _, last_bottom) = boxes[0], boxes[-1]
    return (top + bottom) / 2 - (last_top + last_bottom) / 2 > _MAX_RISE


def _turned_back(region: Region, clockwise: bool) -> Region:
    """*region* of an image turned by 90 degrees, with its box on the original."""
    if region.box is None:
        return region
    x1, y1, x2, y2 = region.box
    box = (y1, 1 - x2, y2, 1 - x1) if clockwise else (1 - y2, x1, 1 - y1, x2)
    return replace(region, box=box)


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
                "configured. Set PARSE_ENDPOINT, PARSE_MODEL and PARSE_API_KEY."
            )
        endpoint = resolve("PARSE", "ENDPOINT").rstrip("/")
        self._hosted = endpoint.endswith("/parse")
        if self._hosted or endpoint.endswith("/chat/completions"):
            self._url = endpoint
        else:
            self._url = f"{endpoint}/chat/completions"
        self._model = parse_model()
        self._concurrency = _MAX_CONCURRENCY
        api_key = resolve("PARSE", "API_KEY")
        headers = {"Accept": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        try:
            self._http = httpx.Client(
                headers=headers,
                timeout=_TIMEOUT_SECONDS,
                transport=transport,
            )
        except (ValueError, OSError, httpx.InvalidURL) as exc:
            # A key that is not ASCII, or a bad proxy or certificate setting.
            # The cause can hold the key, so it is neither chained nor logged.
            raise ParserUnavailableError(
                "The page reader's settings are not valid. An administrator "
                "should check PARSE_API_KEY and the proxy and certificate "
                f"settings ({type(exc).__name__})."
            ) from None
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
        """The regions of one image, already fitted by :func:`fit_image`.

        An answer can stop short of the whole image in two ways. The model can
        fall into a loop, on rows of dashes for one, and write until it runs out
        of room; or it can leave out a table or a column and end as if it were
        done. Either way the image is read again in two halves.

        A cut-off answer is never used, since part of an image must not pass for
        all of it. If there is no place to cut the image, or a half is cut off
        too, the whole of it gets one more try, as a loop does not happen every
        time, and then it fails. That makes four requests at most.

        An image with sideways text is first turned upright instead, as halves
        would divide its columns. That takes two requests more.

        Whether text was left out is only an estimate, so that never fails an
        image: the fuller of the two answers is used.
        """
        try:
            content = self._read_whole(image)
        except CutOffError:
            logger.warning("An answer was cut off; trying the image in another way")
        else:
            regions = split_regions(content)
            share = _share_read(regions, content, image)
            if share >= _MIN_LETTERS_READ:
                return regions
            return self._fuller(image, regions, share)
        if _is_sideways(image) and (regions := self._read_turned(image)):
            return regions
        if halves := _halves(image):
            try:
                return self._read_halves(halves)
            except CutOffError:
                logger.warning("Half an image was cut off too; trying all of it again")
        return split_regions(self._read_whole(image))

    def _read_turned(self, image: Image.Image) -> list[Region]:
        """The regions of *image* turned upright, with their boxes as it was.

        Nothing if that is not certain. Which side is the top shows only in the
        answers, so both ways are read. The model also finishes an upside-down
        page, with much of it wrong, so one answer alone is not to be trusted.
        """
        readings = []
        for clockwise in (True, False):
            turn = (
                Image.Transpose.ROTATE_270 if clockwise else Image.Transpose.ROTATE_90
            )
            try:
                content = self._read_whole(fit_image(image.transpose(turn)))
            except CutOffError:
                logger.warning("The image was cut off when turned upright too")
                return []
            regions = split_regions(content)
            if not _runs_up(regions):
                readings.append([_turned_back(r, clockwise) for r in regions])
        return max(readings, key=_letters_read, default=[])

    def _fuller(
        self, image: Image.Image, regions: list[Region], share: float
    ) -> list[Region]:
        """*regions*, or those of the two halves if they have more text."""
        logger.warning(
            "An answer has about %.0f%% of the text; trying the image in two halves",
            share * 100,
        )
        try:
            halves = self._read_halves(_halves(image))
        except ParseFailedError as exc:
            logger.warning("Kept the first answer: %s", exc)
            return regions
        return max(regions, halves, key=_letters_read)

    def _read_halves(
        self, halves: list[tuple[Image.Image, float, float]]
    ) -> list[Region]:
        """The regions of both halves, with their boxes on the whole image."""
        regions: list[Region] = []
        for half, top, height in halves:
            # The model makes up text for an empty image.
            if is_blank_page(half, top=top == 0, bottom=top > 0):
                continue
            for region in split_regions(self._read_whole(half)):
                if region.box is not None:
                    x1, y1, x2, y2 = region.box
                    box = (x1, top + y1 * height, x2, top + y2 * height)
                    region = replace(region, box=box)
                regions.append(region)
        return regions

    def _read_whole(self, image: Image.Image) -> str:
        """The model's answer for *image*, which it has finished."""
        if self._closing.is_set():
            # The document has failed already, and nobody waits for this one.
            raise ParseFailedError("Reading was stopped.")
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return self._answer(self._request(buffer.getvalue()))

    def _answer(self, body: Any) -> str:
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
            raise CutOffError("There is too much on it to read in one pass.")
        if not isinstance(content, str):
            raise ParseFailedError("The page reader returned no text.")
        return content

    def _request(self, png: bytes) -> Any:
        """The decoded answer, retrying what may pass on its own."""
        delay = _BACKOFF_SECONDS
        for attempt in itertools.count(1):
            attempts = _ATTEMPTS
            wait = delay * random.uniform(0.75, 1.25)
            try:
                response = self._post(png)
            except (
                httpx.InvalidURL,
                httpx.UnsupportedProtocol,
                # From the socket layer, for a host name or port it cannot encode.
                UnicodeError,
                OverflowError,
            ) as exc:
                raise PageReaderDownError(
                    "The page reader's address is not valid. An administrator "
                    "should check PARSE_ENDPOINT."
                ) from exc
            except httpx.RequestError as exc:
                problem = type(exc).__name__
                if isinstance(exc, httpx.TimeoutException):
                    attempts = _TIMED_OUT_ATTEMPTS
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
                if response.status_code == 429:
                    attempts = _RATE_LIMITED_ATTEMPTS
                asked = response.headers.get("Retry-After", "")
                if asked.isdecimal():
                    wait = max(wait, min(int(asked), _BACKOFF_MAX_SECONDS))
            logger.warning("Parse attempt %d/%d: %s", attempt, attempts, problem)
            if attempt >= attempts or self._closing.wait(wait):
                break
            delay = min(delay * 2, _BACKOFF_MAX_SECONDS)
        raise NoAnswerError(
            f"The page reader did not answer ({problem}). Try again later."
        )

    def _post(self, png: bytes) -> httpx.Response:
        if self._hosted:
            return self._http.post(
                self._url, files={"document": ("page.png", png, "image/png")}
            )
        data_uri = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
        body = {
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
        }
        return self._http.post(self._url, json=body)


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


_LATEX_COMMAND = re.compile(r"\\[a-zA-Z]+")


def _silent_pictures(content: str) -> list[Box]:
    """Where the answer has a picture without any text: a photo, not lost text."""
    boxes = []
    for x1, y1, text, x2, y2, label in _REGION.findall(content):
        if label == "Picture" and not text.strip():
            try:
                boxes.append((float(x1), float(y1), float(x2), float(y2)))
            except ValueError:
                continue
    return boxes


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

_TABULAR_EDGE = re.compile(r"\\(begin|end)\{tabular\}")
_INNERMOST_TABULAR = re.compile(
    r"\\begin\{tabular\}((?:(?!\\begin\{tabular\}).)*?)\\end\{tabular\}", re.DOTALL
)
_HTML_EDGE = re.compile(r"<(?:(table)\b[^>]*|/table\s*)>", re.IGNORECASE)
# A "<" that opens no tag a table can hold is one the model did not escape, as
# in "a<b". Formatting tags must be complete, since "b" is one of them.
_BARE_LESS_THAN = re.compile(
    r"<(?!/?(?:table|thead|tbody|tfoot|tr|td|th|caption|colgroup|col)\b[^<>]*>"
    r"|/?(?:a|b|br|code|div|em|font|h[1-6]|hr|i|img|li|ol|p|s|small|span|strong"
    r"|sub|sup|u|ul)(?:\s+[\w-]+=[^<>]*)?\s*/?>)",
    re.IGNORECASE,
)
# A header row, the row of dashes that makes it a table, and the rows after it.
# Each has a bar somewhere; the ones at its two ends can be left out. Looking
# ahead for it keeps the time linear on a line that is all bars.
_PIPE_TABLE = re.compile(
    r"^(?=.*(?<!\\)\|).*\n"
    r"(?=.*\|)[ \t]*(?:\|[ \t]*)?:?-+:?[ \t]*"
    r"(?:\|[ \t]*:?-+:?[ \t]*)*+(?:\|[ \t]*)?$"
    r"(?:\n(?=.*(?<!\\)\|).*)*",
    re.MULTILINE,
)
# A bar between two cells, unless it is escaped.
_CELL_EDGE = re.compile(r"(?<!\\)\|")
_POSITION = re.compile(r"\s*\[[^\]]*\]")
_RULE = re.compile(
    r"\\(?:hline|toprule|midrule|bottomrule)(?![a-zA-Z])"
    r"|\\(?:cline|cmidrule\s*(?:\([^)]*\))?)\s*\{[^}]*\}"
)
# The extra space a row break may ask for. Only a length: a row can begin with
# other text in brackets.
_ROW_GAP = re.compile(r"\*?\[\s*-?[\d.]+\s*(?:pt|em|ex|mm|cm|in|pc|bp|sp)\s*\]")
_STYLE = re.compile(r"\\(?:textbf|textit|emph|underline|thead)\s*\{([^{}]*)\}")
_ESCAPED = re.compile(r"\\([&%$#_{}*])")
_BREAK = re.compile(r"\\newline\b|<br\s*/?>|\s+", re.IGNORECASE)

# The model writes the spans, so a page can ask for any number: a wider table
# than this is a misreading, not a table.
_MAX_COLUMNS = 512
# The most a table may grow to, by the text its merged cells repeat or by the
# cells its short rows are padded with.
_MAX_TABLE_CHARS = 4_000_000

#: A piece of a region: whether it is a table, and its text or markdown.
Piece = tuple[bool, str]


def _split_tables(text: str) -> Iterator[Piece]:
    """*text* cut at its tables, each converted to markdown.

    A table that cannot be converted keeps its source as plain text. Its words
    stay searchable, and nothing downstream takes it for a grid.
    """
    end = 0
    for start, stop, pieces in sorted(_tables(text), key=lambda table: table[0]):
        if start < end:
            continue
        if before := text[end:start].strip():
            yield False, before
        yield from pieces
        end = stop
    if after := text[end:].strip():
        yield False, after


def _tables(text: str) -> Iterator[tuple[int, int, list[Piece]]]:
    """Where each convertible table of *text* is, and what replaces it."""
    for match in _PIPE_TABLE.finditer(text):
        try:
            pieces = _markdown(_pipe_rows(match[0]))
        except ValueError:
            pieces = [(True, match[0].strip())]
        yield match.start(), match.end(), pieces
    for edge, convert in (
        (_TABULAR_EDGE, _convert_tabular),
        (_HTML_EDGE, _convert_html),
    ):
        for start, stop in _outermost(edge, text):
            try:
                yield start, stop, convert(text[start:stop])
            except ValueError:
                continue


def _outermost(edge: re.Pattern[str], text: str) -> Iterator[tuple[int, int]]:
    """The spans between matching edges; group 1 is set on an opening one."""
    depth = start = 0
    for match in edge.finditer(text):
        if match[1] and match[1] != "end":
            if depth == 0:
                start = match.start()
            depth += 1
        elif depth:
            depth -= 1
            if depth == 0:
                yield start, match.end()


def _markdown(rows: list[list[str]]) -> list[Piece]:
    """*rows* as a table. ``ValueError`` if short rows make it far too large."""
    if not rows:
        return []
    width = max(len(row) for row in rows)
    if width * len(rows) > _MAX_TABLE_CHARS:
        raise ValueError("too large")
    lines = ["| " + " | ".join(row + [""] * (width - len(row))) + " |" for row in rows]
    lines.insert(1, "|" + " --- |" * width)
    return [(True, "\n".join(lines))]


def _pipe_rows(source: str) -> list[list[str]]:
    """The cells of a markdown table, without its row of dashes.

    A model spaces and aligns the same table differently from one read to the
    next. Written out one way, unchanged text keeps its hash and its embedding.
    A column with nothing in it is left out for the same reason.
    """
    lines = source.strip().splitlines()
    del lines[1]
    rows = []
    for line in lines:
        cells = [" ".join(cell.split()) for cell in _CELL_EDGE.split(line.strip())]
        # Nothing is before an edge that opens the row, or after one that closes it.
        if len(cells) > 1 and not cells[0]:
            del cells[0]
        if len(cells) > 1 and not cells[-1]:
            del cells[-1]
        rows.append(cells)
    width = max(map(len, rows))
    if width * len(rows) > _MAX_TABLE_CHARS:
        raise ValueError("too large")
    used = [
        column
        for column in range(width)
        if any(column < len(row) and row[column] for row in rows)
    ]
    return [[row[c] if c < len(row) else "" for c in used] for row in rows if any(row)]


def _convert_tabular(source: str) -> list[Piece]:
    """A ``tabular`` as a markdown table. ``ValueError`` if it is malformed.

    A merged cell's text is repeated in every cell it covers, so each row still
    says what it is about when a long table is split.
    """
    while (match := _INNERMOST_TABULAR.fullmatch(source)) is None:
        # A table inside a cell, often only a way to break its lines, becomes
        # the cell's text.
        flat = _INNERMOST_TABULAR.sub(lambda inner: _flat_text(inner[1]), source)
        if flat == source:
            raise ValueError("unbalanced tables")
        source = flat
    return _markdown(_rows(_tabular_body(match[1])))


def _tabular_body(source: str) -> str:
    """What follows the optional position and the column spec, without rules."""
    position = _POSITION.match(source)
    _, start = _argument(source, position.end() if position else 0)
    return _RULE.sub("", source[start:])


def _flat_text(source: str) -> str:
    """The cells of a ``tabular`` in reading order, still as LaTeX."""
    cells = (
        _unspanned(cell)[0]
        for row in _split_rows(_tabular_body(source))
        for cell in _split_top(row, "&")
    )
    return " ".join(filter(None, cells))


def _strip_gap(row: str) -> str:
    gap = _ROW_GAP.match(row)
    return row[gap.end() :] if gap else row


def _split_rows(body: str) -> list[str]:
    first, *others = _split_top(body, r"\\")
    return [first, *(_strip_gap(row) for row in others)]


def _rows(body: str) -> list[list[str]]:
    rows: list[list[str]] = []
    # Column -> (rows still covered, text) for merged cells above.
    covered: dict[int, tuple[int, str]] = {}
    size = 0
    for source in _split_rows(body):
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
                size += len(row[-1]) + 1
                if size > _MAX_TABLE_CHARS:
                    raise ValueError("too large")
        # A row may end before the cells that are covered from above.
        last = max((c for c, (left, _) in covered.items() if left), default=-1)
        for column in range(len(row), last + 1):
            left, above = covered.get(column, (0, ""))
            row.append(above if left else "")
            if left:
                below[column] = (left - 1, above)
            size += len(row[-1]) + 1
            if size > _MAX_TABLE_CHARS:
                raise ValueError("too large")
        covered = below
        if any(row):
            rows.append(row)
    return rows


def _cell(source: str) -> tuple[str, int, int]:
    """One cell's text, row span and column span."""
    text, row_span, column_span = _unspanned(source)
    while (plain := _STYLE.sub(r"\1", text)) != text:
        text = plain
    text = _ESCAPED.sub(r"\1", _BREAK.sub(" ", text)).strip()
    return text.replace("|", r"\|"), row_span, column_span


def _unspanned(source: str) -> tuple[str, int, int]:
    """A cell without its span commands, still as LaTeX, and its two spans."""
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
    return text, spans["multirow"], spans["multicolumn"]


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


@dataclass
class _HtmlCell:
    row_span: int
    column_span: int
    parts: list[str]

    @property
    def text(self) -> str:
        return " ".join("".join(self.parts).split()).replace("|", r"\|")


class _HtmlTable(HTMLParser):
    """Collects the cells of one table; a table inside a cell is its text."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[_HtmlCell]] = []
        #: A caption, or text the model left between the cells.
        self.outside: list[str] = []
        self._cell: _HtmlCell | None = None
        self._depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "table":
            self._depth += 1
        elif self._depth == 1 and tag == "tr":
            self._cell = None
            self.rows.append([])
        elif self._depth == 1 and tag in ("td", "th"):
            if not self.rows:
                self.rows.append([])
            spans = dict(attrs)
            self._cell = _HtmlCell(
                _span(spans.get("rowspan")), _span(spans.get("colspan")), []
            )
            self.rows[-1].append(self._cell)
        elif tag in ("br", "p", "li", "div", "tr", "td", "th"):
            self.handle_data(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag == "table":
            self._depth -= 1
        elif self._depth == 1 and tag in ("td", "th", "tr"):
            self._cell = None

    def handle_data(self, data: str) -> None:
        (self.outside if self._cell is None else self._cell.parts).append(data)


def _span(value: str | None) -> int:
    value = (value or "").strip()
    return max(int(value), 1) if value.isdecimal() else 1


def _convert_html(source: str) -> list[Piece]:
    """An HTML table as markdown, merged cells repeated as for LaTeX.

    ``ValueError`` if it has no cells or its spans make it far too large.
    """
    table = _HtmlTable()
    table.feed(_BARE_LESS_THAN.sub("&lt;", source))
    table.close()
    if not any(table.rows):
        raise ValueError("no cells")
    outside = " ".join("".join(table.outside).split())
    return [(False, outside)] * bool(outside) + _markdown(_html_rows(table.rows))


def _html_rows(source: list[list[_HtmlCell]]) -> list[list[str]]:
    rows: list[list[str]] = []
    # Column -> (rows still covered, text) for merged cells above, which HTML,
    # unlike LaTeX, leaves out of the rows they cover.
    covered: dict[int, tuple[int, str]] = {}
    size = 0
    for cells in source:
        row: list[str] = []
        below: dict[int, tuple[int, str]] = {}
        waiting = deque(cells)
        while waiting or covered:
            if len(row) in covered:
                left, text = covered[len(row)]
                columns = 1
            elif waiting:
                cell = waiting.popleft()
                left, text, columns = cell.row_span, cell.text, cell.column_span
            else:
                left, text, columns = 1, "", 1
            if len(row) + columns > _MAX_COLUMNS:
                raise ValueError("too many columns")
            size += columns * (len(text) + 1)
            if size > _MAX_TABLE_CHARS:
                raise ValueError("too large")
            for _ in range(columns):
                covered.pop(len(row), None)
                if left > 1:
                    below[len(row)] = (left - 1, text)
                row.append(text)
        covered = below
        if any(row):
            rows.append(row)
    return rows
