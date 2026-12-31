# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Parse client: its two request formats, retries, and reading the output.

The responses here are constructed from the documented output format (the API
reference on build.nvidia.com and the Hugging Face model card, 2026-12-25).
None was captured from the service.
"""

from __future__ import annotations

import base64
import io
import json
import struct
import threading
import time
from collections.abc import Callable, Iterator

import httpx
import pytest
from PIL import Image, ImageColor, ImageDraw

from auto_ontology.documents.errors import ParseFailedError, ParserUnavailableError
from auto_ontology.documents.model import Element, ElementKind, Locator
from auto_ontology.documents.parsers import nemotron_parse
from auto_ontology.documents.parsers.nemotron_parse import (
    PageReaderDownError,
    ParseClient,
    Region,
    fit_image,
    is_blank,
    is_blank_page,
    parsing_available,
    split_regions,
    to_elements,
)

HOSTED = "https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-parse/parse"
PNG = b"\x89PNG\r\n\x1a\n"

PAGE = (
    "<x_0.05><y_0.03>**Quarterly review**<x_0.9><y_0.06><class_Title>\n\n"
    "<x_0.05><y_0.1>## Results<x_0.4><y_0.12><class_Section-header>\n\n"
    "<x_0.05><y_0.15>Revenue grew.<x_0.9><y_0.2><class_Text>\n\n"
    "<x_0.05><y_0.25>\\begin{tabular}{cc}\nRegion & Growth\\\\\n"
    "R\\&D & 5\\%\\\\\n\\end{tabular}<x_0.9><y_0.5><class_Table>\n\n"
    "<x_0.05><y_0.55><x_0.4><y_0.7><class_Picture>\n\n"
    "<x_0.5><y_0.55>Our plant<x_0.9><y_0.7><class_Picture>"
)


@pytest.fixture(autouse=True)
def parse_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for name in ("DEFAULT_MODELS_API_KEY", "NVIDIA_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PARSE_ENDPOINT", HOSTED)
    monkeypatch.setenv("PARSE_MODEL", "nvidia/nemotron-3.5-parse")
    monkeypatch.setenv("PARSE_API_KEY", "nvapi-test")
    monkeypatch.setattr(nemotron_parse, "_BACKOFF_SECONDS", 0.001)
    return monkeypatch


def _hosted(content: str, finish_reason: str = "stop") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "content": content,
            "finish_reason": finish_reason,
            "usage": {"output_tokens": 1},
        },
    )


def _client(handler: Callable[[httpx.Request], httpx.Response]) -> ParseClient:
    return ParseClient(transport=httpx.MockTransport(handler))


def _image() -> Image.Image:
    return Image.new("RGB", (20, 20), "white")


# --- requests ---------------------------------------------------------------


def test_the_hosted_endpoint_gets_a_multipart_upload() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return _hosted(PAGE)

    with _client(handler) as client:
        regions = client.read(_image())

    (request,) = requests
    assert str(request.url) == HOSTED
    assert request.headers["Authorization"] == "Bearer nvapi-test"
    assert request.headers["Content-Type"].startswith("multipart/form-data")
    assert b'name="document"' in request.content
    assert PNG in request.content
    assert regions[0] == Region(
        "Title", "**Quarterly review**", (0.05, 0.03, 0.9, 0.06)
    )


def test_another_endpoint_gets_a_chat_request(
    parse_env: pytest.MonkeyPatch,
) -> None:
    parse_env.setenv("PARSE_ENDPOINT", "http://parse.internal:8000/v1/")
    parse_env.setenv("PARSE_MODEL", "nemotron-parse")
    parse_env.delenv("PARSE_API_KEY")
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        choice = {"message": {"content": PAGE}, "finish_reason": "stop"}
        return httpx.Response(200, json={"choices": [choice]})

    with _client(handler) as client:
        regions = client.read(_image())

    (request,) = requests
    body = json.loads(request.content)
    text, image = body["messages"][0]["content"]
    assert str(request.url) == "http://parse.internal:8000/v1/chat/completions"
    assert "Authorization" not in request.headers
    assert body["model"] == "nemotron-parse"
    assert body["skip_special_tokens"] is False
    assert body["top_k"] == 1
    assert body["max_tokens"] == 8744
    assert text["text"] == nemotron_parse._TASK_PROMPT
    encoded = image["image_url"]["url"].removeprefix("data:image/png;base64,")
    assert base64.b64decode(encoded).startswith(PNG)
    assert regions[0].label == "Title"


@pytest.mark.parametrize("content", ["", "\n\n"])
def test_an_image_without_text_has_no_regions(content: str) -> None:
    assert split_regions(content) == []


@pytest.mark.parametrize("status", [429, 500, 503])
def test_a_passing_failure_is_retried(status: int) -> None:
    answers = iter([httpx.Response(status), _hosted(PAGE)])
    with _client(lambda _: next(answers)) as client:
        assert client.read(_image())


@pytest.mark.parametrize(
    ("error", "attempts"),
    [
        (httpx.ReadError, nemotron_parse._ATTEMPTS),
        # It has waited for the whole timeout each time.
        (httpx.ReadTimeout, 2),
        (httpx.ConnectTimeout, 2),
    ],
)
def test_a_dropped_connection_is_retried_then_reported(
    error: type[httpx.TransportError], attempts: int
) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise error("slow", request=request)

    with _client(handler) as client, pytest.raises(PageReaderDownError):
        client.read(_image())
    assert calls == attempts


def test_an_undecodable_answer_is_retried_then_reported() -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            headers={"Content-Encoding": "gzip"},
            stream=httpx.ByteStream(b"not gzip"),
        )

    with _client(handler) as client, pytest.raises(PageReaderDownError):
        client.read(_image())
    assert calls == nemotron_parse._ATTEMPTS


def test_an_invalid_address_is_reported(parse_env: pytest.MonkeyPatch) -> None:
    parse_env.setenv("PARSE_ENDPOINT", "http://host:port/v1")
    with (
        _client(lambda _: pytest.fail("a request was sent")) as client,
        pytest.raises(PageReaderDownError, match="PARSE_ENDPOINT"),
    ):
        client.read(_image())


def test_a_host_name_that_cannot_be_encoded_is_reported(
    parse_env: pytest.MonkeyPatch,
) -> None:
    # No fake transport: the socket layer rejects the name before any lookup.
    parse_env.setenv("PARSE_ENDPOINT", "http://parse..internal/v1")
    with (
        ParseClient() as client,
        pytest.raises(PageReaderDownError, match="PARSE_ENDPOINT"),
    ):
        client.read(_image())


def test_a_key_that_cannot_be_sent_is_reported(parse_env: pytest.MonkeyPatch) -> None:
    parse_env.setenv("PARSE_API_KEY", "nvapi-t\u00e9st")
    with pytest.raises(ParserUnavailableError, match="PARSE_API_KEY") as raised:
        ParseClient()
    assert "nvapi-" not in str(raised.value)


def test_a_rate_limit_is_waited_out_for_over_a_minute(
    parse_env: pytest.MonkeyPatch,
) -> None:
    parse_env.setattr(nemotron_parse, "_BACKOFF_SECONDS", 2.0)
    waits: list[float] = []

    def wait(seconds: float) -> bool:
        waits.append(seconds)
        return False

    def handler(_: httpx.Request) -> httpx.Response:
        return _hosted("text") if sum(waits) > 60 else httpx.Response(429)

    with _client(handler) as client:
        parse_env.setattr(client._closing, "wait", wait)
        assert client.read(_image())[0].text == "text"


@pytest.mark.parametrize(("status", "down"), [(401, True), (404, True), (422, False)])
def test_a_refusal_is_not_retried(status: int, down: bool) -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(status, json={"message": "no"})

    with _client(handler) as client, pytest.raises(ParseFailedError) as raised:
        client.read(_image())
    assert calls == 1
    assert isinstance(raised.value, PageReaderDownError) is down
    assert "nvapi-test" not in str(raised.value)


# --- answers that are cut off ------------------------------------------------


def _rows(count: int = 20, tilt: int = 0, rules: bool = False) -> Image.Image:
    """A made-up table: rows of words, each *tilt* pixels lower at the right."""
    image = Image.new("RGB", (800, count * 40), "white")
    draw = ImageDraw.Draw(image)
    for row in range(count):
        for x in range(40, 760, 90):
            y = row * 40 + 12 + round(tilt * x / 800)
            draw.rectangle((x, y, x + 60, y + 12), fill="black")
    if rules:
        for x in (20, 400, 780):
            draw.line((x, 0, x, image.height), fill="black", width=3)
    return image


def _sent(request: httpx.Request) -> Image.Image:
    start = request.content.index(PNG)
    end = request.content.index(b"IEND", start) + 8
    return Image.open(io.BytesIO(request.content[start:end])).convert("RGB")


def _ink(image: Image.Image) -> int:
    return image.convert("L").histogram()[0]


def _reader(*answers: httpx.Response) -> tuple[ParseClient, list[Image.Image]]:
    """A client that gets *answers* in turn, and the images it has sent."""
    waiting, sent = iter(answers), []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(_sent(request))
        return next(waiting)

    return _client(handler), sent


CUT_OFF = _hosted("- - - -", "length")


def test_a_page_that_is_read_whole_takes_one_request() -> None:
    client, sent = _reader(_hosted(PAGE))
    with client:
        assert client.read(_rows())
    assert len(sent) == 1


def test_a_page_that_is_cut_off_is_read_in_halves() -> None:
    client, sent = _reader(
        CUT_OFF,
        _hosted("<x_0.1><y_0.5>first<x_0.9><y_1.0><class_Text>"),
        _hosted("loose <x_0.1><y_0.0>second<x_0.9><y_0.5><class_Text>"),
    )
    with client:
        regions = client.read(_rows())

    assert [region.text for region in regions] == ["first", "loose", "second"]
    first, loose, second = (region.box for region in regions)
    assert first == pytest.approx((0.1, 0.25, 0.9, 0.5), abs=0.01)
    assert loose is None
    assert second == pytest.approx((0.1, 0.5, 0.9, 0.75), abs=0.01)
    assert len(sent) == 3


@pytest.mark.parametrize("tilt", [-14, 0, 14])
@pytest.mark.parametrize("rules", [False, True])
def test_every_row_is_in_exactly_one_half(tilt: int, rules: bool) -> None:
    page = _rows(tilt=tilt, rules=rules)
    client, sent = _reader(CUT_OFF, _hosted("a"), _hosted("b"))
    with client:
        client.read(page)

    _, *halves = sent
    # A rule is cut through; look at the words between two of them only.
    words = [half.crop((30, 0, 390, half.height)) for half in halves]
    assert sum(map(_ink, words)) == _ink(page.crop((30, 0, 390, page.height)))
    # No row is divided: each half has whole rows of words.
    row = _ink(_rows(count=1).crop((30, 0, 390, 40)))
    assert [_ink(half) % row for half in words] == [0, 0]


def test_the_cut_is_made_in_the_widest_gap_near_the_middle() -> None:
    page = _rows()
    page.paste("white", (0, 440, 800, 520))
    client, sent = _reader(CUT_OFF, _hosted("a"), _hosted("b"))
    with client:
        client.read(page)
    assert sent[1].height == pytest.approx(480, abs=12)


def test_a_blank_half_is_not_sent() -> None:
    page = _rows()
    page.paste("white", (0, 240, 800, 800))
    client, sent = _reader(CUT_OFF, _hosted("text"))
    with client:
        assert [region.text for region in client.read(page)] == ["text"]
    assert len(sent) == 2


@pytest.mark.parametrize(
    "halves", [[CUT_OFF], [_hosted("a"), CUT_OFF]], ids=["first", "second"]
)
def test_a_page_with_a_cut_off_half_gets_one_more_try(
    halves: list[httpx.Response],
) -> None:
    client, sent = _reader(CUT_OFF, *halves, _hosted("whole"))
    with client:
        assert [region.text for region in client.read(_rows())] == ["whole"]
    assert sent[-1].size == sent[0].size


def test_a_page_with_no_place_to_cut_gets_one_more_try() -> None:
    page = _rows()
    ImageDraw.Draw(page).line((0, 100, 800, 700), fill="black", width=20)
    client, sent = _reader(CUT_OFF, _hosted("whole"))
    with client:
        assert [region.text for region in client.read(page)] == ["whole"]
    assert [image.size for image in sent] == [page.size] * 2


def test_a_page_that_is_always_cut_off_is_a_failure() -> None:
    client, sent = _reader(CUT_OFF, _hosted("a"), CUT_OFF, CUT_OFF)
    with client, pytest.raises(ParseFailedError, match="too much"):
        client.read(_rows())
    assert len(sent) == 4


def test_a_half_the_reader_does_not_answer_for_is_not_covered_up() -> None:
    client, sent = _reader(CUT_OFF, httpx.Response(401))
    with client, pytest.raises(PageReaderDownError):
        client.read(_rows())
    assert len(sent) == 2


def test_a_half_with_only_the_marks_of_a_scanner_is_not_sent() -> None:
    page = _rows()
    page.paste("white", (0, 0, 800, 520))
    page.paste("black", (0, 0, 800, 12))
    client, sent = _reader(CUT_OFF, _hosted("text"))
    with client:
        assert [region.text for region in client.read(page)] == ["text"]
    assert len(sent) == 2


# --- sideways pages -----------------------------------------------------------


CLOCKWISE = Image.Transpose.ROTATE_270
COUNTERCLOCKWISE = Image.Transpose.ROTATE_90


def _lines() -> Image.Image:
    """A made-up page, wider than high: lines of words of six letters."""
    image = Image.new("RGB", (1000, 700), "white")
    draw = ImageDraw.Draw(image)
    for y in range(40, 660, 40):
        for word in range(40, 940, 120):
            for x in range(word, word + 84, 14):
                draw.rectangle((x, y, x + 9, y + 15), outline="black", width=3)
    # Its top left corner, to tell the turns apart.
    image.paste("red", (0, 0, 30, 30))
    return image


def _is_upright(image: Image.Image) -> bool:
    return image.getpixel((10, 10)) == (255, 0, 0)


def _down(letters: int) -> httpx.Response:
    """An answer in the order of a page that is the right way up."""
    return _hosted(
        "<x_0.1><y_0.0>top<x_0.3><y_0.1><class_Text>"
        f"<x_0.1><y_0.2>{'a' * letters}<x_0.9><y_1.0><class_Table>"
    )


def _up(letters: int) -> httpx.Response:
    """An answer in the order of an upside-down page."""
    return _hosted(
        "<x_0.7><y_0.9>top<x_0.9><y_1.0><class_Text>"
        f"<x_0.1><y_0.0>{'a' * letters}<x_0.9><y_0.8><class_Table>"
    )


@pytest.mark.parametrize(
    ("turn", "box"),
    [
        # Printed with the top at the left of the page, and at the right.
        (COUNTERCLOCKWISE, (0.0, 0.7, 0.1, 0.9)),
        (CLOCKWISE, (0.9, 0.1, 1.0, 0.3)),
    ],
    ids=["top at the left", "top at the right"],
)
# The upside-down answer is not used even if it has more text.
@pytest.mark.parametrize("wrong", [_up(500), _down(50)], ids=["runs up", "less text"])
def test_a_sideways_page_that_is_cut_off_is_turned_upright(
    turn: Image.Transpose, box: tuple[float, ...], wrong: httpx.Response
) -> None:
    sent = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(_sent(request))
        if len(sent) == 1:
            return CUT_OFF
        return _down(200) if _is_upright(sent[-1]) else wrong

    page = _lines().transpose(turn)
    with _client(handler) as client:
        top, table = client.read(page)

    assert [image.size for image in sent] == [(700, 1000), (1000, 700), (1000, 700)]
    assert table.text == "a" * 200
    # Where it is on the page as it was given.
    assert top.box == pytest.approx(box)


def test_a_sideways_page_that_is_read_whole_is_not_turned() -> None:
    client, sent = _reader(_down(2000))
    with client:
        client.read(_lines().transpose(CLOCKWISE))
    assert len(sent) == 1


def test_an_upright_page_that_is_cut_off_is_not_turned() -> None:
    client, sent = _reader(CUT_OFF, _hosted("a"), _hosted("b"))
    with client:
        assert [region.text for region in client.read(_lines())] == ["a", "b"]
    assert [image.width for image in sent] == [1000] * 3


@pytest.mark.parametrize(
    "turned",
    [[CUT_OFF], [_down(200), CUT_OFF], [_up(200), _up(200)]],
    ids=["first cut off", "second cut off", "both upside down"],
)
def test_a_sideways_page_with_no_certain_turn_is_read_in_halves(
    turned: list[httpx.Response],
) -> None:
    client, sent = _reader(CUT_OFF, *turned, _hosted("a"), _hosted("b"))
    with client:
        regions = client.read(_lines().transpose(CLOCKWISE))
    assert [region.text for region in regions] == ["a", "b"]
    assert len(sent) == len(turned) + 3


def test_a_sideways_page_that_is_always_cut_off_is_a_failure() -> None:
    client, _ = _reader(*[CUT_OFF] * 6)
    with client, pytest.raises(ParseFailedError, match="too much"):
        client.read(_lines().transpose(CLOCKWISE))


# --- answers that leave text out ---------------------------------------------


def _text_page(rows: int = 20) -> Image.Image:
    """A made-up page of 20 letters a row."""
    image = Image.new("RGB", (800, rows * 40), "white")
    draw = ImageDraw.Draw(image)
    for row in range(rows):
        for column in range(20):
            x, y = 40 + column * 30, row * 40 + 10
            draw.rectangle((x, y, x + 9, y + 15), outline="black", width=3)
    return image


def _said(letters: int) -> httpx.Response:
    return _hosted(f"<x_0><y_0>{'a' * letters}<x_1><y_1><class_Text>")


def test_letters_are_counted_without_rules_dashes_and_dots() -> None:
    page = _text_page()
    assert nemotron_parse._letters(page) == 400
    draw = ImageDraw.Draw(page)
    draw.line((20, 0, 20, 800), fill="black", width=3)
    draw.line((0, 35, 800, 35), fill="black", width=3)
    for x in range(650, 780, 20):
        draw.rectangle((x, 60, x + 8, 62), fill="black")
        draw.rectangle((x, 100, x + 2, 102), fill="black")
    assert nemotron_parse._letters(page) == 400
    assert nemotron_parse._letters(Image.new("RGB", (100, 100), "white")) == 0


@pytest.mark.parametrize("letters", [240, 400])
def test_a_page_with_most_of_its_text_takes_one_request(letters: int) -> None:
    client, sent = _reader(_said(letters))
    with client:
        client.read(_text_page())
    assert len(sent) == 1


def test_a_page_that_lost_text_is_read_in_halves() -> None:
    client, sent = _reader(_said(100), _said(200), _said(190))
    with client:
        regions = client.read(_text_page())
    assert [len(region.text) for region in regions] == [200, 190]
    assert len(sent) == 3


@pytest.mark.parametrize(
    ("halves", "requests"),
    [
        ([_said(40), _said(40)], 3),
        ([_said(200), _hosted("a" * 900, "length")], 3),
        ([httpx.Response(401)], 2),
    ],
    ids=["less text", "cut off", "refused"],
)
def test_the_first_answer_is_kept_if_the_halves_are_no_better(
    halves: list[httpx.Response], requests: int
) -> None:
    client, sent = _reader(_said(100), *halves)
    with client:
        (region,) = client.read(_text_page())
    assert len(region.text) == 100
    assert len(sent) == requests


def test_a_photo_does_not_count_as_lost_text() -> None:
    photo = "<x_0><y_0><x_1><y_1><class_Picture>"
    client, sent = _reader(_hosted(photo))
    with client:
        assert client.read(_text_page()) == []
    assert len(sent) == 1


def test_a_script_drawn_in_many_strokes_is_not_compared() -> None:
    client, sent = _reader(_hosted("\u6771" * 50))
    with client:
        client.read(_text_page())
    assert len(sent) == 1


@pytest.mark.parametrize("body", [b"<html>", b"[]", b'{"content": "x"}'])
def test_an_unknown_answer_is_a_failure(body: bytes) -> None:
    with (
        _client(lambda _: httpx.Response(200, content=body)) as client,
        pytest.raises(PageReaderDownError, match="unknown format"),
    ):
        client.read(_image())


def test_results_keep_their_order_and_requests_are_bounded(
    parse_env: pytest.MonkeyPatch,
) -> None:
    parse_env.setattr(nemotron_parse, "_MAX_CONCURRENCY", 3)
    lock = threading.Lock()
    running = most_running = calls = made = read = most_waiting = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal running, most_running, calls
        with lock:
            calls += 1
            call = calls
            running += 1
            most_running = max(most_running, running)
        # Earlier requests take longer, so finishing order is not page order.
        time.sleep(0.03 if call % 3 == 1 else 0.001)
        with lock:
            running -= 1
        return _hosted("text")

    def images() -> Iterator[tuple[int, Image.Image]]:
        nonlocal made, most_waiting
        for number in range(12):
            made += 1
            most_waiting = max(most_waiting, made - read)
            yield number, _image()

    order = []
    with _client(handler) as client:
        for number, regions in client.read_all(images()):
            assert regions.result()[0].text == "text"
            order.append(number)
            read += 1

    assert order == list(range(12))
    assert 1 < most_running <= 3
    assert most_waiting <= 3


# --- availability -----------------------------------------------------------


def test_hosted_parsing_needs_a_key(parse_env: pytest.MonkeyPatch) -> None:
    assert parsing_available()
    parse_env.delenv("PARSE_API_KEY")
    assert not parsing_available()
    with pytest.raises(ParserUnavailableError):
        ParseClient()


def test_a_self_hosted_server_needs_no_key(parse_env: pytest.MonkeyPatch) -> None:
    parse_env.delenv("PARSE_API_KEY")
    parse_env.setenv("PARSE_ENDPOINT", "http://parse.internal:8000/v1")
    assert parsing_available()


def test_nothing_configured_is_unavailable(parse_env: pytest.MonkeyPatch) -> None:
    parse_env.delenv("PARSE_API_KEY")
    parse_env.delenv("PARSE_ENDPOINT")
    assert not parsing_available()


def test_an_sk_key_is_all_it_takes(parse_env: pytest.MonkeyPatch) -> None:
    for name in ("PARSE_ENDPOINT", "PARSE_MODEL", "PARSE_API_KEY"):
        parse_env.delenv(name)
    parse_env.setenv("NVIDIA_API_KEY", "sk-test")
    seen: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        choice = {"message": {"content": PAGE}, "finish_reason": "stop"}
        return httpx.Response(200, json={"choices": [choice]})

    assert parsing_available()
    with _client(answer) as client:
        assert client.read(_image())

    [request] = seen
    assert str(request.url) == "https://inference-api.nvidia.com/v1/chat/completions"
    assert request.headers["Authorization"] == "Bearer sk-test"
    body = json.loads(request.content)
    assert body["model"] == "nvidia/nvidia/nemotron-3.5-parse"


def test_another_providers_key_does_not_make_it_available(
    parse_env: pytest.MonkeyPatch,
) -> None:
    for name in ("PARSE_ENDPOINT", "PARSE_MODEL", "PARSE_API_KEY"):
        parse_env.delenv(name)
    parse_env.setenv("DEFAULT_MODELS_API_KEY", "sk-another-provider")
    parse_env.setenv("DEFAULT_MODELS_ENDPOINT", "https://chat.example/v1")
    assert not parsing_available()
    with pytest.raises(ParserUnavailableError, match="PARSE_ENDPOINT"):
        ParseClient()


def test_a_malformed_address_is_unavailable(parse_env: pytest.MonkeyPatch) -> None:
    parse_env.setenv("PARSE_ENDPOINT", "http://[parse/v1")
    assert not parsing_available()


# --- output -----------------------------------------------------------------


def test_regions_become_elements() -> None:
    page = Locator(page=2)
    assert to_elements(split_regions(PAGE), page) == [
        Element(ElementKind.HEADING, "Quarterly review", page, level=1),
        Element(ElementKind.HEADING, "Results", page, level=2),
        Element(ElementKind.PARAGRAPH, "Revenue grew.", page),
        Element(
            ElementKind.TABLE,
            "| Region | Growth |\n| --- | --- |\n| R&D | 5% |",
            page,
        ),
        Element(ElementKind.FIGURE, "Our plant", page, from_image=True),
    ]


def test_no_text_is_lost_and_no_token_is_kept() -> None:
    content = (
        "before <x_0.1><y_0.1>a<tbc><x_0.2><y_0.2><class_Text> between "
        "<x_0.3><y_0.3>cut off"
    )
    texts = [region.text for region in split_regions(content)]
    assert texts == ["before", "a", "between cut off"]


def test_a_region_repeated_in_place_is_dropped() -> None:
    region = "<x_0.1><y_0.1>again<x_0.2><y_0.2><class_Text>"
    assert len(split_regions(region * 3)) == 1


def _only(label: str, text: str) -> Element:
    (element,) = to_elements([Region(label, text)], Locator())
    return element


def test_merged_cells_repeat_their_text() -> None:
    table = _only(
        "Table",
        "\\begin{tabular}{ccc}\n\\hline\n"
        "\\multicolumn{2}{c}{\\textbf{Site}} & Count\\\\\n"
        "\\multirow{2}{*}{North} & a | b & 1\\\\\n"
        " & c & 2\\\\\n\\end{tabular}",
    )
    assert table.text == (
        "| Site | Site | Count |\n"
        "| --- | --- | --- |\n"
        "| North | a \\| b | 1 |\n"
        "| North | c | 2 |"
    )


@pytest.mark.parametrize(
    ("body", "rows"),
    [
        (
            "{cc}Item & Region\\\\ A & \\multirow{2}{*}{North}\\\\ B\\\\ C\\\\",
            [["Item", "Region"], ["A", "North"], ["B", "North"], ["C", ""]],
        ),
        (
            "{ccc}x & y & \\multirow{3}{*}{z}\\\\ a\\\\ b & c\\\\",
            [["x", "y", "z"], ["a", "", "z"], ["b", "c", "z"]],
        ),
    ],
)
def test_a_merged_cell_covers_a_row_that_ends_before_it(
    body: str, rows: list[list[str]]
) -> None:
    assert _grid(f"\\begin{{tabular}}{body}\\end{{tabular}}") == rows


@pytest.mark.parametrize(
    "body",
    [
        "{cc}\n\\multicolumn{999999999}{c}{x}\\\\\n",
        "{cc}\n\\textbf{open & x\\\\\n",
        "no column spec",
    ],
)
def test_a_malformed_table_keeps_its_source_as_text(body: str) -> None:
    source = f"\\begin{{tabular}}{body}\\end{{tabular}}"
    element = _only("Table", source)
    assert (element.kind, element.text) == (ElementKind.PARAGRAPH, source)


@pytest.mark.parametrize(
    "body",
    [
        ("\\multicolumn{500}{c}{" + "x" * 1000 + "}\\\\\n") * 10,
        "\\multirow{9999}{*}{" + "x" * 1000 + "}" + "\\\\\n&" * 5000,
        "&" * 500 + "x" + "\\\\\nx" * 9000,
    ],
    ids=["columns", "rows", "padding"],
)
def test_a_table_that_would_expand_without_end_keeps_its_source(body: str) -> None:
    source = f"\\begin{{tabular}}{{c}}{body}\\end{{tabular}}"
    element = _only("Table", source)
    assert element.kind is ElementKind.PARAGRAPH
    assert element.text == source


def test_a_chart_is_a_table_beside_its_caption() -> None:
    elements = to_elements(
        [
            Region(
                "Chart", "Sales\n\\begin{tabular}{cc}\nQ1 & 4\\\\\n\\end{tabular}\nnote"
            )
        ],
        Locator(page=1),
    )
    assert [(element.kind, element.text) for element in elements] == [
        (ElementKind.PARAGRAPH, "Sales"),
        (ElementKind.TABLE, "| Q1 | 4 |\n| --- | --- |"),
        (ElementKind.PARAGRAPH, "note"),
    ]


def _grid(source: str) -> list[list[str]]:
    """The cells of a region that must become exactly one table."""
    table = _only("Table", source)
    assert table.kind is ElementKind.TABLE
    lines = table.text.split("\n")
    del lines[1]
    return [line[2:-2].split(" | ") for line in lines]


@pytest.mark.parametrize(
    ("body", "rows"),
    [
        ("A & B\\\\\\cline{1-2}C & D", [["A", "B"], ["C", "D"]]),
        ("A & B\\\\\\cmidrule(lr){1-2}C & D", [["A", "B"], ["C", "D"]]),
        ("A & B \\\\[2pt] C & D", [["A", "B"], ["C", "D"]]),
        ("A & B \\\\\n[1] & D", [["A", "B"], ["[1]", "D"]]),
        (
            "A & \\begin{tabular}[c]{@{}c@{}}R\\&D\\\\ \\textbf{x}\\end{tabular}\\\\C & D",
            [["A", "R&D x"], ["C", "D"]],
        ),
    ],
    ids=["cline", "cmidrule", "row gap", "bracketed text", "nested"],
)
def test_latex_layout_commands_leave_no_trace(body: str, rows: list[list[str]]) -> None:
    assert _grid(f"\\begin{{tabular}}{{cc}}{body}\\end{{tabular}}") == rows


def test_an_html_table_repeats_merged_cells() -> None:
    assert _grid(
        "<table><thead><tr><th colspan='2'>Site</th><th>Count</th></tr></thead>"
        "<tr><td rowspan=2>North</td><td>a | b<br>R&amp;D</td><td>1</td></tr>"
        "<tr><td><table><tr><td>c</td><td>d</td></tr></table></td><td>2</td></tr>"
        "</table>"
    ) == [
        ["Site", "Site", "Count"],
        ["North", "a \\| b R&D", "1"],
        ["North", "c d", "2"],
    ]


def test_an_html_caption_is_kept_beside_the_table() -> None:
    source = "<table><caption>Sales</caption><tr><td>Q1</td></tr></table>"
    elements = to_elements([Region("Table", source)], Locator())
    assert [(element.kind, element.text) for element in elements] == [
        (ElementKind.PARAGRAPH, "Sales"),
        (ElementKind.TABLE, "| Q1 |\n| --- |"),
    ]


@pytest.mark.parametrize(
    "source",
    [
        "<table><tr><td colspan=999999999>x</td></tr></table>",
        "<table><tr><td colspan=500 rowspan=9999>"
        + "x" * 1000
        + "</td></tr>"
        + "<tr></tr>" * 1000
        + "</table>",
        "<table>no cells</table>",
    ],
    ids=["wide", "huge", "empty"],
)
def test_an_unusable_html_table_keeps_its_source_as_text(source: str) -> None:
    element = _only("Table", source)
    assert (element.kind, element.text) == (ElementKind.PARAGRAPH, source)


@pytest.mark.parametrize(
    ("cell", "text"),
    [
        ("a<b", "a<b"),
        ("p<0.05", "p<0.05"),
        ("a<bc and d>e", "a<bc and d>e"),
        ("<![foo[x", "<![foo[x"),
        ("a&lt;b", "a<b"),
        ('<b>x</b><br/><span class="n">y</span>', "x y"),
    ],
)
def test_an_unescaped_less_than_is_text(cell: str, text: str) -> None:
    source = f"<table><tr><td nowrap>{cell}</td><td>2</td></tr></table>"
    assert _grid(source) == [[text, "2"]]


def test_a_markdown_table_is_found_below_its_caption() -> None:
    grid = "| a | b |\n| --- | --- |\n| 1 | 2 |"
    elements = to_elements([Region("Chart", f"T\n{grid}\nnote")], Locator())
    assert [(element.kind, element.text) for element in elements] == [
        (ElementKind.PARAGRAPH, "T"),
        (ElementKind.TABLE, grid),
        (ElementKind.PARAGRAPH, "note"),
    ]


@pytest.mark.parametrize(
    "source",
    [
        "| a | b |\n|---|---|\n| 1 | 2 |",
        "| a | b |\n| :--- | ---: |\n| 1 | 2 |",
        "|a|b|\n|-|-|\n|1|2|",
        "| a | b\n| --- | ---\n| 1 | 2",
        "|  | a   | b |\n| --- | --- | --- |\n|  | 1 | 2 |",
        "a | b\n--- | ---\n1 | 2",
        "a | b\n:-- | --:\n| 1 | 2 |",
        "| a | b |\n|---|---|\n1 | 2",
    ],
)
def test_a_markdown_table_is_always_written_the_same_way(source: str) -> None:
    assert _only("Table", source).text == "| a | b |\n| --- | --- |\n| 1 | 2 |"


@pytest.mark.parametrize(
    "text",
    ["Terms\n---\nPay within 30 days", "a | b\n---\nc", "a \\| b\n--- | ---\nc"],
)
def test_a_line_over_dashes_is_not_a_table(text: str) -> None:
    assert _only("Table", text) == Element(ElementKind.PARAGRAPH, text, Locator())


def test_rewriting_a_markdown_table_keeps_every_cell() -> None:
    source = "| | Q1 |\n|---|---|\n| EMEA | |\n| a\\|b | 2 | extra |\n| | |"
    assert _only("Table", source).text == (
        "|  | Q1 |  |\n| --- | --- | --- |\n| EMEA |  |  |\n| a\\|b | 2 | extra |"
    )


# --- images -----------------------------------------------------------------


def test_an_image_is_shrunk_to_fit_and_never_enlarged() -> None:
    assert fit_image(Image.new("L", (4000, 1000))).size == (1664, 416)
    assert fit_image(Image.new("L", (200, 100))).size == (200, 100)


def test_transparency_becomes_white() -> None:
    image = fit_image(Image.new("RGBA", (10, 10), (0, 0, 0, 0)))
    assert (image.mode, image.getpixel((0, 0))) == ("RGB", (255, 255, 255))


@pytest.mark.parametrize(
    ("inks", "background"),
    [
        (["white"], "black"),
        (["white", (0, 112, 192)], "black"),
        (["black"], "white"),
        (["white", "black"], "white"),
    ],
    ids=["light", "light and blue", "dark", "light and dark"],
)
def test_transparency_does_not_hide_the_text(
    inks: list[str | tuple[int, int, int]], background: str
) -> None:
    source = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
    for index, ink in enumerate(inks):
        source.paste(ink, (20, 20 + 40 * index, 80, 40 + 40 * index))

    image = fit_image(source)

    assert image.getpixel((0, 0)) == ImageColor.getrgb(background)
    assert not is_blank(image)


@pytest.mark.parametrize(
    ("mode", "paper", "ink"), [("I", 20000, 3000), ("F", 1.0, 0.0)]
)
def test_32_bit_grey_keeps_its_levels(mode: str, paper: float, ink: float) -> None:
    source = Image.new(mode, (200, 200), paper)
    assert is_blank(fit_image(source))
    source.paste(ink, (20, 20, 80, 40))

    image = fit_image(source)

    assert image.getpixel((0, 0)) == (255, 255, 255)
    assert image.getpixel((30, 30)) == (0, 0, 0)


@pytest.mark.parametrize("colour", ["white", "navy"])
def test_a_page_of_one_colour_is_blank(colour: str) -> None:
    image = Image.new("RGB", (1000, 1000), colour)
    assert is_blank(image)
    image.paste("orange", (0, 0, 20, 20))
    assert not is_blank(image)


@pytest.mark.parametrize(
    ("paper", "ink"),
    [((255, 255, 255), (224, 224, 224)), ((255, 80, 80), (0, 214, 60))],
    ids=["pale", "equally bright"],
)
def test_faint_text_is_not_blank(
    paper: tuple[int, int, int], ink: tuple[int, int, int]
) -> None:
    image = Image.new("RGB", (600, 400), paper)
    image.paste(ink, (50, 50, 90, 60))
    assert not is_blank(image)


def test_the_noise_of_a_scanned_empty_page_is_blank() -> None:
    noise = Image.effect_noise((600, 400), 4).convert("RGB")
    assert is_blank(noise)


def _scanned() -> Image.Image:
    """A made-up empty page with the black marks of a scanner on every side."""
    image = Image.new("RGB", (1500, 2000), "white")
    draw = ImageDraw.Draw(image)
    draw.polygon([(0, 0), (1500, 0), (1500, 25), (0, 8)], fill="black")
    draw.polygon([(200, 2000), (1500, 2000), (1500, 1960), (200, 1990)], fill="black")
    draw.rectangle((0, 800, 10, 940), fill="black")
    draw.rectangle((1460, 300, 1500, 2000), fill="black")
    return image


def test_the_marks_of_a_scanner_at_the_edges_are_blank() -> None:
    page = _scanned()
    assert not is_blank(page)
    assert is_blank_page(page)


@pytest.mark.parametrize(
    "ink",
    [
        # As small as a page number, a few pixels from the edge.
        (740, 1965, 765, 1985),
        (740, 5, 765, 25),
        (6, 1000, 26, 1025),
        # A mark that goes on into the page: a photo, say.
        (0, 0, 300, 100),
    ],
    ids=["bottom", "top", "side", "photo"],
)
def test_what_is_near_an_edge_is_not_taken_for_a_mark(
    ink: tuple[int, int, int, int],
) -> None:
    page = Image.new("RGB", (1500, 2000), "white")
    page.paste("black", ink)
    assert not is_blank_page(page)


def test_a_page_number_beside_the_marks_of_a_scanner_is_not_blank() -> None:
    page = _scanned()
    page.paste("black", (740, 1945, 765, 1970))
    assert not is_blank_page(page)


def test_a_line_where_a_page_was_cut_is_not_taken_for_a_mark() -> None:
    half = Image.new("RGB", (1500, 1000), "white")
    half.paste("black", (100, 980, 600, 1000))
    assert not is_blank_page(half, bottom=False)
    half = half.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    assert not is_blank_page(half, top=False)


@pytest.mark.parametrize("transparency", [None, 20000])
def test_16_bit_grey_keeps_its_levels(transparency: int | None) -> None:
    levels = [3000] * 50 + [20000] * 350
    source = Image.frombytes("I;16", (20, 20), struct.pack("<400H", *levels))
    buffer = io.BytesIO()
    options = {} if transparency is None else {"transparency": transparency}
    source.save(buffer, format="PNG", **options)

    image = fit_image(Image.open(buffer))

    assert image.mode == "RGB"
    assert not is_blank(image)


def test_coloured_text_as_bright_as_its_background_is_not_cut_through() -> None:
    page = Image.new("RGB", (800, 800), (128, 128, 128))
    draw = ImageDraw.Draw(page)
    for y in (*range(20, 340, 40), *range(460, 780, 40)):
        draw.rectangle((40, y, 760, y + 12), fill="black")
    draw.rectangle((40, 380, 760, 392), fill=(255, 88, 0))
    client, sent = _reader(CUT_OFF, _hosted("a"), _hosted("b"))
    with client:
        client.read(page)
    coloured = [
        sum(pixel == (255, 88, 0) for pixel in half.get_flattened_data())
        for half in sent[1:]
    ]
    assert sorted(coloured) == [0, 721 * 13]


def test_a_closed_client_starts_no_further_reads() -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        client._closing.set()
        return CUT_OFF

    client = _client(handler)
    with client, pytest.raises(ParseFailedError):
        client.read(_rows())
    assert calls == 1
