# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import socket
import subprocess
import zipfile
from pathlib import Path

import docx
import pptx
import pytest
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.opc.packuri import PackURI
from docx.opc.part import Part
from docx.oxml.ns import qn
from lxml import etree
from PIL import Image
from pptx.chart.data import BubbleChartData, CategoryChartData, XyChartData
from pptx.enum.chart import XL_CHART_TYPE
from pptx.util import Inches

from auto_ontology.documents.errors import InvalidFileError, ParseFailedError
from auto_ontology.documents.model import Element, ElementKind, FileType, ParsedDocument
from auto_ontology.documents.parsers import create_parser
from auto_ontology.documents.tests.office_files import png, save

ATTACHED_TEMPLATE = (
    "http://schemas.openxmlformats.org/officeDocument/2006/relationships/"
    "attachedTemplate"
)
CHART_URI = "http://schemas.openxmlformats.org/drawingml/2006/chart"
URL = "http://169.254.169.254/latest/picture.png"


@pytest.fixture(autouse=True)
def reached_out(monkeypatch) -> list[object]:
    """Everything a parse tried to connect to or run, which must be nothing."""
    attempts: list[object] = []

    def refuse(*args: object, **kwargs: object) -> None:
        attempts.append(args)
        raise OSError("blocked in tests")

    for name in ("connect", "connect_ex", "sendto"):
        monkeypatch.setattr(socket.socket, name, refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.setattr(subprocess, "Popen", refuse)
    return attempts


def _parse(path: Path, file_type: FileType) -> ParsedDocument:
    return create_parser(file_type).parse(path)


def _html(tmp_path: Path, body: str) -> ParsedDocument:
    path = tmp_path / "upload"
    path.write_text(body, encoding="utf-8")
    return _parse(path, FileType.HTML)


def _outline(document: ParsedDocument) -> list[tuple[str, str]]:
    return [(e.kind.value, e.text) for e in document.elements]


def _find(document: ParsedDocument, text: str) -> Element:
    return next(e for e in document.elements if e.text == text)


# -- docx ---------------------------------------------------------------------


def test_a_word_file_keeps_its_structure(tmp_path: Path) -> None:
    word = docx.Document()
    word.add_heading("Handbook", 0)
    word.add_heading("Plan", 1)
    paragraph = word.add_paragraph("one ")
    paragraph.add_run("bold").bold = True
    paragraph.add_run("er")
    word.add_heading("Budget", 2)
    word.add_paragraph("rent", style="List Bullet")
    table = word.add_table(2, 2)
    for cell, text in zip(table._cells, ["item", "cost", "rent", "4|5"], strict=True):
        cell.text = text
    word.add_heading("Risks", 1)
    word.add_paragraph("none")
    word.sections[0].header.paragraphs[0].text = "Confidential"
    word.add_comment(paragraph.runs, "Really?", author="Reviewer")

    document = _parse(save(word, tmp_path / "upload"), FileType.DOCX)

    assert _outline(document) == [
        ("heading", "Handbook"),
        ("heading", "Plan"),
        ("paragraph", "one bolder"),
        ("heading", "Budget"),
        ("paragraph", "- rent"),
        ("table", "| item | cost |\n| --- | --- |\n| rent | 4\\|5 |"),
        ("heading", "Risks"),
        ("paragraph", "none"),
    ]
    assert document.elements[5].locator.section_path == ("Handbook", "Plan", "Budget")
    assert document.elements[7].locator.section_path == ("Handbook", "Risks")
    assert [e.level for e in document.elements if e.level] == [1, 2, 3, 2]
    assert document.title == "Handbook"
    assert document.page_count is None
    assert (document.parser, bool(document.parser_version)) == ("docling", True)


def test_word_pictures_carry_their_bytes(tmp_path: Path) -> None:
    word = docx.Document()
    word.add_paragraph("before")
    word.add_picture(png(300, 200))
    cells = word.add_table(1, 2)._cells
    cells[0].paragraphs[0].add_run().add_picture(png(120, 110))
    cells[1].text = "beside"
    word.add_paragraph("after")

    document = _parse(save(word, tmp_path / "upload"), FileType.DOCX)

    assert [e.kind.value for e in document.elements] == [
        "paragraph",
        "figure",
        "table",
        "figure",
        "paragraph",
    ]
    sizes = []
    for element in document.elements:
        if element.image is not None:
            (tmp_path / "picture").write_bytes(element.image)
            sizes.append(Image.open(tmp_path / "picture").size)
    assert sizes == [(300, 200), (120, 110)]
    assert (document.picture_count, document.pictures_skipped) == (2, 0)


def test_a_table_inside_a_cell_is_not_lost(tmp_path: Path) -> None:
    word = docx.Document()
    cells = word.add_table(1, 2)._cells
    cells[0].text = "outer"
    cells[1].add_table(1, 1)._cells[0].text = "inner"
    document = _parse(save(word, tmp_path / "upload"), FileType.DOCX)
    assert "| outer | inner |" in document.elements[0].text


# -- pptx ---------------------------------------------------------------------


def test_a_deck_keeps_slides_notes_and_chart_data(tmp_path: Path) -> None:
    deck = pptx.Presentation()
    first = deck.slides.add_slide(deck.slide_layouts[1])
    first.shapes.title.text = "Sales"
    first.placeholders[1].text = "up\ndown"
    first.shapes.add_picture(png(300, 200), 0, 0)
    first.notes_slide.notes_text_frame.text = "Mention the outage."
    second = deck.slides.add_slide(deck.slide_layouts[5])
    second.shapes.title.text = "Regions"
    data = CategoryChartData()
    data.categories = ["AMER", "EMEA"]
    data.add_series("Revenue", (12.5, 7.25))
    box = (Inches(1), Inches(2), Inches(4), Inches(3))
    second.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, *box, data)

    document = _parse(save(deck, tmp_path / "upload"), FileType.PPTX)

    assert sorted(_outline(document)[:5]) == [
        ("figure", ""),
        ("heading", "Sales"),
        ("notes", "Mention the outage."),
        ("paragraph", "- down"),
        ("paragraph", "- up"),
    ]
    assert _outline(document)[5:] == [
        ("heading", "Regions"),
        (
            "table",
            "|  | Revenue |\n| --- | --- |\n| AMER | 12.5 |\n| EMEA | 7.25 |",
        ),
    ]
    for element in document.elements[:5]:
        assert element.locator.to_json() == {"slide": 1, "section_path": ["Sales"]}
    assert document.elements[6].locator.slide == 2
    assert document.page_count == 2
    # A native chart is read from its data, not counted as a picture.
    assert document.picture_count == 1


def _points(data: XyChartData, name: str, *points: tuple[float, ...]) -> None:
    series = data.add_series(name)
    for point in points:
        series.add_data_point(*point)


def _chart_deck(kind: XL_CHART_TYPE, data: XyChartData) -> pptx.Presentation:
    deck = pptx.Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[6])
    slide.shapes.add_chart(kind, 0, 0, Inches(4), Inches(3), data)
    return deck


def _word_with_chart(deck: pptx.Presentation) -> docx.Document:
    """A Word file with the deck's chart, as python-docx cannot make one."""
    (shape,) = deck.slides[0].shapes
    word = docx.Document()
    part = Part(
        PackURI("/word/charts/chart1.xml"),
        shape.chart.part.content_type,
        shape.chart.part.blob,
        word.part.package,
    )
    word.add_picture(png(300, 200))
    (data,) = word.element.body.iter(qn("a:graphicData"))
    data.clear()
    data.set("uri", CHART_URI)
    chart = etree.SubElement(data, f"{{{CHART_URI}}}chart")
    chart.set(qn("r:id"), word.part.relate_to(part, RELATIONSHIP_TYPE.CHART))
    return word


def _both_ways(tmp_path: Path, deck: pptx.Presentation) -> list[list[tuple[str, str]]]:
    word_path = save(_word_with_chart(deck), tmp_path / "word")
    deck_path = save(deck, tmp_path / "deck")
    return [
        _outline(_parse(deck_path, FileType.PPTX)),
        _outline(_parse(word_path, FileType.DOCX)),
    ]


def test_a_scatter_chart_keeps_the_x_of_every_series(tmp_path: Path) -> None:
    data = XyChartData()
    _points(data, "A", (1, 2), (3, 4))
    _points(data, "B", (1, 5), (3, 6))
    _points(data, "C", (7.5, 8))
    table = (
        "| x | A | B | x | C |\n| --- | --- | --- | --- | --- |\n"
        "| 1 | 2 | 5 | 7.5 | 8 |\n| 3 | 4 | 6 |  |  |"
    )
    for outline in _both_ways(tmp_path, _chart_deck(XL_CHART_TYPE.XY_SCATTER, data)):
        assert ("table", table) in outline


def test_a_bubble_chart_keeps_its_sizes(tmp_path: Path) -> None:
    data = BubbleChartData()
    _points(data, "A", (1, 2, 10), (3, 4, 20))
    table = "| x | A | A size |\n| --- | --- | --- |\n| 1 | 2 | 10 |\n| 3 | 4 | 20 |"
    for outline in _both_ways(tmp_path, _chart_deck(XL_CHART_TYPE.BUBBLE, data)):
        assert ("table", table) in outline


def test_points_drawn_over_columns_keep_both(tmp_path: Path) -> None:
    columns = CategoryChartData()
    columns.categories = ["AMER", "EMEA"]
    columns.add_series("Revenue", (12.5, 7.25))
    deck = _chart_deck(XL_CHART_TYPE.COLUMN_CLUSTERED, columns)
    points = XyChartData()
    _points(points, "A", (1, 2), (3, 4))
    other = _chart_deck(XL_CHART_TYPE.XY_SCATTER, points)
    (scatter,) = other.slides[0].shapes[0].chart.element.chart.plotArea.xCharts
    (bars,) = deck.slides[0].shapes[0].chart.element.chart.plotArea.xCharts
    bars.addnext(scatter)
    table = (
        "|  | Revenue | x | A |\n| --- | --- | --- | --- |\n"
        "| AMER | 12.5 | 1 | 2 |\n| EMEA | 7.25 | 3 | 4 |"
    )
    for outline in _both_ways(tmp_path, deck):
        assert ("table", table) in outline


def test_a_hidden_slide_is_left_out_with_its_notes(tmp_path: Path) -> None:
    deck = pptx.Presentation()
    for title in ("Shown", "Hidden", "Last"):
        slide = deck.slides.add_slide(deck.slide_layouts[5])
        slide.shapes.title.text = title
        slide.notes_slide.notes_text_frame.text = f"{title} notes"
    deck.slides[1]._element.set("show", "0")
    document = _parse(save(deck, tmp_path / "upload"), FileType.PPTX)
    assert [(e.locator.slide, e.text) for e in document.elements] == [
        (1, "Shown"),
        (1, "Shown notes"),
        (3, "Last"),
        (3, "Last notes"),
    ]


def test_an_oversized_picture_is_skipped_and_counted(
    tmp_path: Path, monkeypatch
) -> None:
    word = docx.Document()
    word.add_picture(png(300, 200))
    word.add_paragraph("text")
    deck = pptx.Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[5])
    slide.shapes.title.text = "text"
    slide.shapes.add_picture(png(300, 200), 0, 0)
    word_path = save(word, tmp_path / "word")
    deck_path = save(deck, tmp_path / "deck")

    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1000)
    for path, file_type in (
        (word_path, FileType.DOCX),
        (deck_path, FileType.PPTX),
    ):
        document = _parse(path, file_type)
        assert [e.text for e in document.elements] == ["text"]
        assert (document.picture_count, document.pictures_skipped) == (1, 1)


# -- html ---------------------------------------------------------------------


def test_a_page_keeps_its_text_and_describes_its_pictures(tmp_path: Path) -> None:
    document = _html(
        tmp_path,
        "<html><head><meta charset='latin-1'><title>Caf\u00e9</title></head><body>"
        "<p>Above the <b>first</b> heading.</p><h1>Menu</h1>"
        "<p>Try <img src='a.png' alt='A cake'> this.</p><h2>Prices</h2>"
        "<figure><img src='b.png'><figcaption>Price chart</figcaption></figure>"
        "<img src='c.png'>"
        "<table><tr><th>What</th><th>\u20ac</th></tr><tr><td>Cake</td><td>4</td></tr>"
        "</table><script>steal()</script></body></html>",
    )
    assert document.title == "Caf\u00e9"
    assert ("paragraph", "Above the first heading.") in _outline(document)
    assert _find(document, "A cake").kind is ElementKind.FIGURE
    assert _find(document, "A cake").image is None
    assert _find(document, "Price chart").locator.section_path == ("Menu", "Prices")
    assert ("table", "| What | \u20ac |\n| --- | --- |\n| Cake | 4 |") in _outline(
        document
    )
    assert not any("steal" in e.text for e in document.elements)
    assert (document.picture_count, document.pictures_skipped) == (3, 3)


def test_a_captioned_image_keeps_its_alt_text(tmp_path: Path) -> None:
    figure = "<figure>{}<figcaption>Figure <b>{}</b></figcaption></figure>"
    document = _html(
        tmp_path,
        "<h1>Report</h1>"
        + figure.format("<img src=a alt='Revenue  grew\n12%'>", 1)
        + figure.format("<a href='/b'><img src=b alt='Linked'></a>", 2)
        + figure.format("<img src=c alt='Figure 3'>", 3)
        + figure.format("<img src=d alt='Left'><img src=e alt='Right'>", 4)
        + f"<table><tr><td>{figure.format('<img src=f alt=Cell>', 5)}</td></tr></table>",
    )
    figures = [e for e in document.elements if e.kind is ElementKind.FIGURE]
    assert [e.text for e in figures] == [
        "Figure 1\nRevenue grew 12%",
        "Figure 2\nLinked",
        "Figure 3",
        "Figure 4\nLeft",
        "Right",
        "Figure 5\nCell",
    ]
    assert all(e.locator.section_path == ("Report",) for e in figures)
    assert document.picture_count == 6


def test_html_that_is_not_utf8_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "upload"
    path.write_bytes(b"<p>caf\xe9</p>")
    with pytest.raises(InvalidFileError):
        _parse(path, FileType.HTML)


# -- untrusted files ----------------------------------------------------------


def test_html_references_are_never_opened(tmp_path: Path, reached_out) -> None:
    secret = tmp_path / "secret.png"
    secret.write_bytes(png(10, 10).getvalue())
    document = _html(
        tmp_path,
        f"<html><head><base href='{URL}'><link rel=stylesheet href='{URL}'>"
        f"<script src='{URL}'></script></head><body><h1>Page</h1>"
        f"<a href='{URL}'><img src='{URL}' alt='remote'></a>"
        f"<img src='{secret.as_uri()}' alt='local'><img src='secret.png' alt='near'>"
        f"<iframe src='{URL}'></iframe><video src='{URL}' poster='{URL}'></video>"
        "</body></html>",
    )
    assert {"remote", "local", "near"} <= {e.text for e in document.elements}
    assert all(element.image is None for element in document.elements)
    assert reached_out == []


def test_word_external_references_are_never_opened(tmp_path: Path, reached_out) -> None:
    word = docx.Document()
    word.add_paragraph("text")
    word.add_picture(png(300, 200))
    linked = word.part.relate_to(URL, RELATIONSHIP_TYPE.IMAGE, is_external=True)
    (blip,) = word.element.body.iter(qn("a:blip"))
    del blip.attrib[qn("r:embed")]
    blip.set(qn("r:link"), linked)
    word.part.relate_to(URL, ATTACHED_TEMPLATE, is_external=True)

    document = _parse(save(word, tmp_path / "upload"), FileType.DOCX)

    assert ("paragraph", "text") in _outline(document)
    assert all(element.image is None for element in document.elements)
    assert (document.picture_count, document.pictures_skipped) == (1, 1)
    assert reached_out == []


def test_deck_external_references_are_never_opened(tmp_path: Path, reached_out) -> None:
    deck = pptx.Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[5])
    slide.shapes.title.text = "text"
    slide.shapes.title.text_frame.paragraphs[0].runs[0].hyperlink.address = URL
    picture = slide.shapes.add_picture(png(300, 200), 0, 0)
    linked = slide.part.relate_to(URL, RELATIONSHIP_TYPE.IMAGE, is_external=True)
    (blip,) = picture._element.iter(qn("a:blip"))
    del blip.attrib[qn("r:embed")]
    blip.set(qn("r:link"), linked)

    document = _parse(save(deck, tmp_path / "upload"), FileType.PPTX)

    assert ("heading", "text") in _outline(document)
    assert all(element.image is None for element in document.elements)
    assert (document.picture_count, document.pictures_skipped) == (1, 1)
    assert reached_out == []


def test_an_external_entity_is_never_opened(tmp_path: Path, reached_out) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("hunter2")
    word = docx.Document()
    word.add_paragraph("before ENTITY after")
    path = tmp_path / "upload"
    with (
        zipfile.ZipFile(save(word, tmp_path / "word")) as source,
        zipfile.ZipFile(path, "w") as target,
    ):
        for name in source.namelist():
            part = source.read(name)
            if name == "word/document.xml":
                head, body = part.split(b"?>", 1)
                doctype = f"<!DOCTYPE d [<!ENTITY x SYSTEM '{secret.as_uri()}'>]>"
                body = body.replace(b"ENTITY", b"&x;")
                part = head + b"?>" + doctype.encode() + body
            target.writestr(name, part)
    # Left unresolved, it is a node Docling cannot read, so the file fails;
    # resolved, it would be the secret's text in a readable paragraph.
    with pytest.raises(ParseFailedError):
        _parse(path, FileType.DOCX)
    assert reached_out == []


@pytest.mark.parametrize("file_type", [FileType.DOCX, FileType.PPTX])
def test_a_damaged_file_fails_with_a_message(tmp_path: Path, file_type) -> None:
    path = tmp_path / "upload"
    path.write_bytes(b"PK\x03\x04junk")
    with pytest.raises(ParseFailedError, match="could not be read"):
        _parse(path, file_type)


def test_a_page_nested_too_deeply_fails_with_a_message(tmp_path: Path) -> None:
    with pytest.raises(ParseFailedError):
        _html(tmp_path, "<div>" * 3000 + "deep")
