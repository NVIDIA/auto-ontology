# ABOUTME: Tests for sfcr_extract: number parsing, the ruled-table reader, the text-layout reader, reader agreement,
# ABOUTME: the gold-set comparison, and (when the downloaded SFCR is on disk) extraction accuracy against the gold set.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations
import os

import csv
import sys
from decimal import Decimal
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sfcr_extract as se

HERE = Path(__file__).resolve().parents[1]
SFCR = Path(os.environ.get("SFCR_ZIE_PDF", "/nonexistent"))
GOLD = HERE / "out" / "sfcr" / "zurich-insurance-europe-ag" / "gold.tsv"


@pytest.mark.parametrize("text, value, percent", [
    ("1,633,944", Decimal("1633944"), False), ("-656,234", Decimal("-656234"), False), ("0", Decimal("0"), False),
    ("153%", Decimal("153"), True), ("0.0", Decimal("0.0"), False), ("(1,234)", Decimal("-1234"), False),
    (" 12,036\n", Decimal("12036"), False)])
def test_parse_number_reads_printed_amounts_and_percentages(text: str, value: Decimal, percent: bool) -> None:
    assert se.parse_number(text) == (value, percent)


@pytest.mark.parametrize("text", ["No adjustment", "IT", "", None, "2009/138/EC", "1,2,3a"])
def test_parse_number_refuses_text(text) -> None:
    assert se.parse_number(text) is None


def test_columns_keep_left_to_right_order_and_fill_the_nearest_codes() -> None:
    header = [("C0010", 50, 55), ("C0020", 63, 68), ("C0030", 76, 81), ("C0040", 89, 94)]

    assert se.assign_columns([("0", 54, 55), ("0", 93, 94)], header) == ["C0010", "C0040"]
    assert se.assign_columns([("1,183,675", 86, 95)], header) == ["C0040"]
    assert se.assign_columns([("-656,234", 50, 58), ("0", 63, 64)], header) == ["C0010", "C0020"]


def test_a_row_with_more_amounts_than_columns_is_not_assigned() -> None:
    assert se.assign_columns([("1", 0, 1), ("2", 5, 6)], [("C0010", 0, 5)]) == []


def test_columns_follow_order_when_a_value_sits_nearer_the_next_code() -> None:
    # Eight right-aligned amounts under eight codes in wide cells: the seventh ends nearer the eighth code.
    header = [(f"C0{110 + 10 * i}", 10 + 20 * i, 15 + 20 * i) for i in range(8)]
    amounts = [("0", 25 + 20 * i, 26 + 20 * i) for i in range(7)] + [("1,183,675", 166, 175)]

    assert se.assign_columns(amounts, header)[-2:] == ["C0170", "C0180"]


def test_word_reader_keeps_a_far_footer_away_from_the_last_row() -> None:
    words = [{"text": "S.28.01.01", "x0": 10, "x1": 60, "top": 100.0},
             {"text": "C0070", "x0": 300, "x1": 330, "top": 110.0},
             {"text": "R0300", "x0": 200, "x1": 230, "top": 120.0}, {"text": "632,189", "x0": 290, "x1": 330, "top": 120.0},
             {"text": "R0400", "x0": 200, "x1": 230, "top": 130.0}, {"text": "481,427", "x0": 290, "x1": 330, "top": 130.0},
             {"text": "92", "x0": 320, "x1": 330, "top": 400.0}]

    cells = se.cells_from_words(words, page=92, template=None)

    assert [(c.code, c.text) for c in cells] == [("S.28.01.01/R0300/C0070", "632,189"), ("S.28.01.01/R0400/C0070", "481,427")]


def test_word_reader_groups_words_into_lines_by_their_top_edge() -> None:
    words = [{"text": "S.28.01.01", "x0": 10, "x1": 60, "top": 100.0},
             {"text": "C0010", "x0": 300, "x1": 330, "top": 120.0},
             {"text": "Linear", "x0": 10, "x1": 40, "top": 140.2}, {"text": "MCR", "x0": 42, "x1": 60, "top": 140.0},
             {"text": "R0300", "x0": 200, "x1": 230, "top": 141.0}, {"text": "632,189", "x0": 290, "x1": 330, "top": 140.5}]

    cells = se.cells_from_words(words, page=92, template=None)

    assert [(c.code, c.text, c.page) for c in cells] == [("S.28.01.01/R0300/C0010", "632,189", 92)]


def at(*parts: tuple[int, str]) -> str:
    """A text line with each text placed at its character column."""
    line = ""
    for pos, text in parts:
        line = line.ljust(pos) + text
    return line


# Column headers C0010 at 50-54 and C0020 at 63-67; amounts are right-aligned under them, the codes sit at 40.
LAYOUT = [
    "S.23.01.01",
    at((0, "Own funds"), (50, "Total"), (63, "Tier 1")),
    at((3, "in EUR thousands, as of December 31")),
    at((50, "C0010"), (63, "C0020")),
    at((2, "Basic own funds before deduction as foreseen in article 68 of")),
    at((2, "Ordinary share capital"), (40, "R0010"), (50, "8,158"), (63, "8,158")),
    at((2, "Share premium account related to ordinary share")),
    at((40, "R0030"), (54, "0"), (67, "0")),
    at((2, "capital")),
    at((2, "Adjustment for restricted own fund items in respect")),
    at((2, "of matching adjustment portfolios"), (54, "0")),
    at((2, "funds"), (40, "R0740")),
    at((2, "Total available own funds"), (40, "R0500"), (46, "-1,633,944")),
    at((50, "C0060")),
    at((2, "Reconciliation reserve"), (40, "R0760"), (46, "1,510,205")),
]


def test_layout_reader_uses_codes_column_spans_and_attaches_values_printed_on_a_neighbour_line() -> None:
    cells = se.cells_from_layout(LAYOUT, page=89, template=None)

    assert [(c.template, c.row, c.col, c.text) for c in cells] == [
        ("S.23.01.01", "R0010", "C0010", "8,158"), ("S.23.01.01", "R0010", "C0020", "8,158"),
        ("S.23.01.01", "R0030", "C0010", "0"), ("S.23.01.01", "R0030", "C0020", "0"),
        ("S.23.01.01", "R0740", "C0010", "0"), ("S.23.01.01", "R0500", "C0010", "-1,633,944"),
        ("S.23.01.01", "R0760", "C0060", "1,510,205")]


def test_layout_reader_ignores_narrative_lines_that_mention_a_template() -> None:
    lines = ["The inputs are shown in the Appendix: QRT S.28.01.01. These inputs were", "R0010 1,000"]

    assert se.cells_from_layout(lines, page=40, template=None) == []


def cell(row: str, col: str, text: str, page: int = 89) -> se.Cell:
    return se.Cell("S.23.01.01", row, col, text, page)


def test_agreement_keeps_values_both_readers_read_alike_and_flags_the_rest() -> None:
    plumber = [cell("R0010", "C0010", "8,158"), cell("R0500", "C0010", "1,633,944"), cell("R0620", "C0010", "153%")]
    poppler = [cell("R0010", "C0010", "8,158"), cell("R0500", "C0010", "1,633,945"), cell("R0700", "C0060", "0", 90)]

    merged = {m["code"]: m for m in se.agree(plumber, poppler, units={"S.23.01.01": "EUR thousands"})}

    assert merged["S.23.01.01/R0010/C0010"]["status"] == "agreed"
    assert merged["S.23.01.01/R0010/C0010"]["value"] == "8158" and merged["S.23.01.01/R0010/C0010"]["unit"] == "EUR thousands"
    assert merged["S.23.01.01/R0500/C0010"]["status"] == "disagree" and merged["S.23.01.01/R0500/C0010"]["value"] is None
    assert merged["S.23.01.01/R0620/C0010"]["status"] == "one-reader" and merged["S.23.01.01/R0620/C0010"]["value"] is None
    assert merged["S.23.01.01/R0700/C0060"]["page"] == 90


def test_agreed_percentages_keep_the_percent_unit() -> None:
    both = [cell("R0620", "C0010", "153%")]

    merged = se.agree(both, both, units={"S.23.01.01": "EUR thousands"})

    assert merged[0]["value"] == "153" and merged[0]["unit"] == "percent"


def test_unit_of_a_page_reads_the_currency_and_scale() -> None:
    assert se.page_unit("Balance Sheet  in EUR thousands, as of December 31") == "EUR thousands"
    assert se.page_unit("in CHF millions") == "CHF millions"
    assert se.page_unit("no unit here") == ""


def test_gold_comparison_counts_exact_matches_and_lists_every_miss() -> None:
    gold = [{"template": "S.23.01.01", "row": "R0010", "col": "C0010", "value": "8,158", "page": "89"},
            {"template": "S.23.01.01", "row": "R0620", "col": "C0010", "value": "153%", "page": "90"},
            {"template": "S.23.01.01", "row": "R0580", "col": "C0010", "value": "1,069,838", "page": "90"}]
    cells = [{"code": "S.23.01.01/R0010/C0010", "value": "8158", "unit": "EUR thousands", "page": 89, "status": "agreed"},
             {"code": "S.23.01.01/R0620/C0010", "value": "153", "unit": "percent", "page": 90, "status": "agreed"},
             {"code": "S.23.01.01/R0580/C0010", "value": None, "unit": "EUR thousands", "page": 90, "status": "disagree"}]

    result = se.compare_gold(gold, cells)

    assert result["gold_cells"] == 3 and result["exact"] == 2 and result["rate"] == pytest.approx(2 / 3)
    assert result["misses"] == [{"code": "S.23.01.01/R0580/C0010", "gold": "1,069,838", "got": None, "status": "disagree"}]


@pytest.mark.skipif(not (SFCR.exists() and GOLD.exists()), reason="downloaded SFCR or gold set not on disk")
def test_extraction_of_the_downloaded_sfcr_matches_the_hand_keyed_gold_set() -> None:
    cells = se.extract(SFCR)
    with open(GOLD, encoding="utf-8") as fh:
        gold = list(csv.DictReader(fh, delimiter="\t"))

    result = se.compare_gold(gold, cells)

    assert result["rate"] >= 0.99, result["misses"][:10]


EUROPEAN = {"thousands": ".", "decimal": ","}


@pytest.mark.parametrize("text, canonical", [("1.618.628", "1,618,628"), ("257,5%", "257.5%"), ("4.000", "4,000"),
                                             ("-79.552", "-79,552"), ("0", "0"), ("S.23.01.01", "S.23.01.01"),
                                             ("31.12.2025", "31.12.2025"), ("R0010", "R0010"), ("2015/35", "2015/35")])
def test_european_number_tokens_become_canonical_and_other_tokens_stay(text: str, canonical: str) -> None:
    assert se.normalise(text, EUROPEAN) == canonical
    assert se.normalise(text, None) == text


def test_a_template_line_may_carry_its_title_after_the_code() -> None:
    lines = [at((0, "S.28.01.01 Mindestkapitalanforderung")), at((60, "C0070")),
             at((2, "Lineare MCR"), (52, "R0300"), (64, "957.410"))]

    cells = se.cells_from_layout(lines, page=124, template=None, fmt=EUROPEAN)

    assert [(c.code, c.text) for c in cells] == [("S.28.01.01/R0300/C0070", "957,410")]


def test_rows_without_a_column_header_take_the_taxonomy_columns_when_the_counts_match() -> None:
    columns_of = {("S.02.01.02", "R0510"): ["C0010"], ("S.23.01.01", "R0500"): ["C0010", "C0020", "C0030", "C0040", "C0050"]}
    lines = ["S.02.01.02", at((2, "Riserve tecniche - Non vita"), (90, "R0510"), (110, "10.511.919")),
             "S.23.01.01", at((2, "Totale fondi propri"), (90, "R0500"), (100, "20.029.775"), (120, "19.780.958"), (160, "248.817"))]

    cells = se.cells_from_layout(lines, page=143, template=None, fmt=EUROPEAN, columns_of=columns_of)

    assert [(c.code, c.text) for c in cells] == [("S.02.01.02/R0510/C0010", "10,511,919")]


def test_a_page_of_row_codes_right_after_an_annex_page_is_an_annex_page() -> None:
    pages = ["intro text", "S.02.01.02\nAssets R0030 1\nR0040 2", "Liabilities R0510 1\nR0520 2\nR0530 3", "Narrative R0010 once"]

    assert se.annex_pages(pages) == [2, 3]


def test_a_page_set_sideways_is_turned_upright_before_lines_are_formed() -> None:
    # Text that runs bottom-to-top: the line is the x position, the reading position grows as y falls.
    words = [{"text": "S.25.05.21", "x0": 100, "x1": 105, "top": 700, "bottom": 740, "upright": False},
             {"text": "C0100", "x0": 120, "x1": 125, "top": 300, "bottom": 320, "upright": False},
             {"text": "R0220", "x0": 140, "x1": 145, "top": 400, "bottom": 420, "upright": False},
             {"text": "7.777.064", "x0": 140, "x1": 145, "top": 290, "bottom": 330, "upright": False},
             {"text": "163", "x0": 500, "x1": 510, "top": 20, "bottom": 30, "upright": True}]

    turned = se.upright_words(words, height=842)

    assert [w["text"] for w in turned] == ["S.25.05.21", "C0100", "R0220", "7.777.064"]
    cells = se.cells_from_words(turned, page=165, template=None, fmt=EUROPEAN)
    assert [(c.code, c.text) for c in cells] == [("S.25.05.21/R0220/C0100", "7,777,064")]


def test_an_upright_page_is_left_as_it_is() -> None:
    words = [{"text": "R0010", "x0": 10, "x1": 40, "top": 100, "bottom": 110, "upright": True}]

    assert se.upright_words(words, height=842) == words


def test_rows_seen_record_their_page_printed_columns_and_whether_every_amount_was_placed() -> None:
    seen: dict = {}
    lines = ["S.23.01.01", at((50, "C0010"), (63, "C0020"), (76, "C0030")),
             at((2, "Total available"), (40, "R0500"), (46, "2,807,559"), (60, "2,687,559")),
             at((2, "Too many"), (40, "R0510"), (46, "1"), (52, "2"), (58, "3"), (64, "4"))]

    se.cells_from_layout(lines, page=120, template=None, seen=seen)

    assert seen[("S.23.01.01", "R0500")] == [{"page": 120, "complete": True, "columns": ["C0010", "C0020", "C0030"]}]
    assert seen[("S.23.01.01", "R0510")][0]["complete"] is False


def test_a_blank_cell_of_a_shown_row_reads_as_zero_and_is_marked() -> None:
    row = {"page": 120, "complete": True, "columns": ["C0010", "C0020", "C0030"]}
    seen_a = {("S.23.01.01", "R0500"): [row], ("S.23.01.01", "R0510"): [{**row, "complete": False}]}
    seen_b = dict(seen_a)
    cells = [{"code": "S.23.01.01/R0500/C0010", "value": "2807559", "status": "agreed"}]
    data_cells = {"S.23.01.01/R0500/C0010", "S.23.01.01/R0500/C0030", "S.23.01.01/R0510/C0030", "S.23.01.01/R0500/C0050",
                  "S.23.01.01/R0600/C0010"}

    zeros = se.blank_cells(cells, seen_a, seen_b, data_cells, {"S.23.01.01": "EUR thousands"})

    assert [(z["code"], z["value"], z["status"], z["page"], z["unit"]) for z in zeros] == [
        ("S.23.01.01/R0500/C0030", "0", "blank-as-zero", 120, "EUR thousands")]


def test_a_blank_is_not_zero_when_one_reader_did_not_see_the_row() -> None:
    row = {"page": 120, "complete": True, "columns": ["C0030"]}

    assert se.blank_cells([], {("S.23.01.01", "R0500"): [row]}, {}, {"S.23.01.01/R0500/C0030"}, {}) == []


def test_a_row_code_used_by_two_tables_of_one_template_keeps_both_column_sets() -> None:
    first = {"page": 85, "complete": True, "columns": ["C0020", "C0150"]}
    second = {"page": 85, "complete": True, "columns": ["C0160", "C0210"]}
    seen = {("S.12.01.02", "R0010"): [first, second]}
    data = {f"S.12.01.02/R0010/{c}" for c in ("C0020", "C0150", "C0160", "C0210")}

    zeros = se.blank_cells([], seen, seen, data, {})

    assert [z["col"] for z in zeros] == ["C0020", "C0150", "C0160", "C0210"]


def test_a_template_line_may_start_with_a_short_label_word() -> None:
    assert se.line_template("QRT S.22.01.22") == "S.22.01.22"
    assert se.line_template("Template S.23.01.22 Own funds") == "S.23.01.22"
    assert se.line_template("Modèle S.02.01.02 Bilan") == "S.02.01.02"
    assert se.line_template("found in the QRT S.32.01.22 in the appendix") is None
    assert se.line_template("QRT S.22.01.22 R0010 5") is None


def test_the_unit_line_of_a_template_can_be_an_abbreviation() -> None:
    assert se.page_unit("Impact of long term guarantees\n€ thou\n") == "EUR thousands"
    assert se.page_unit("€ mn") == "EUR millions"
    assert se.page_unit("Amounts in EUR thousands") == "EUR thousands"


COLUMNS_OF = {("S.02.01.02", r): ["C0010"] for r in ("R0010", "R0020", "R0030", "R0040", "R0500")}
COLUMNS_OF.update({("S.23.01.01", r): ["C0010", "C0020", "C0030"] for r in ("R0010", "R0030", "R0500", "R0540")})


def test_a_page_without_a_template_title_takes_the_template_its_row_codes_fit_best() -> None:
    page = ["D.1 Solvency II balance sheet", "Goodwill  R0010  77", "Deferred acquisition costs R0020", "Intangible assets R0030 118"]
    assert se.page_template(None, page, COLUMNS_OF) == "S.02.01.02"
    # a title that names a code the dictionary does not have (an older release) also gives way to the codes
    assert se.page_template(None, ["S .02.01.01", "Bilan"] + page[1:], COLUMNS_OF) == "S.02.01.02"
    # a continuation page keeps the template carried from the page before when its rows fit it
    assert se.page_template("S.23.01.01", ["R0500 1 2 3", "R0540 4 5 6"], COLUMNS_OF) == "S.23.01.01"
    assert se.page_template(None, ["no codes here"], COLUMNS_OF) is None


def test_a_split_template_code_is_read_as_one_code() -> None:
    assert se.line_template("S .02.01.01") == "S.02.01.01"
    assert se.line_template("Appendix 1: Balance sheet (S.02.01.02)") == "S.02.01.02"


def test_a_page_with_many_row_and_column_codes_is_an_annex_page_without_a_title() -> None:
    pages = ["Introduction text", "Assets C0010\nGoodwill R0010 1\nDAC R0020 2\nIntangibles R0030 3\nOther R0040 4\nTotal R0500 5\nX R0510 6"]
    assert se.annex_pages(pages) == [2]


def test_numbers_with_a_space_between_thousands_are_one_amount_but_columns_stay_apart() -> None:
    fmt = {"thousands": "space", "decimal": ","}
    line = "Lokaty                R0070        70 733 637        12 979"
    merged = se.merge_spaced_numbers(se._tokens(line), fmt)
    assert [t[0] for t in merged] == ["Lokaty", "R0070", "70733637", "12979"]
    assert se.normalise("380,25%", fmt) == "380.25%"
    assert se.normalise("-1 234", fmt) == "-1 234"
    assert se.merge_spaced_numbers(se._tokens("R0070   1 2"), fmt)[1:] == [("1", 8, 9), ("2", 10, 11)]
    assert se.merge_spaced_numbers(se._tokens("R0070   70 733 637"), None)[1][0] == "70"


def test_a_code_printed_again_later_keeps_its_first_value_and_is_marked_repeated() -> None:
    first = se.Cell("S.02.01.02", "R0040", "C0010", "673,282", 235)
    later = se.Cell("S.02.01.02", "R0040", "C0010", "50,232", 273)
    cells = se.agree([first, later], [first, later], {})
    assert len(cells) == 1 and cells[0]["value"] == "673282" and cells[0]["page"] == 235 and cells[0]["repeated"] is True
    single = se.agree([first], [first], {})
    assert single[0]["repeated"] is False


def test_a_ratio_cell_printed_without_a_percent_sign_becomes_a_percent() -> None:
    cells = [{"code": "S.23.01.22/R0690/C0010", "value": "174", "unit": "EUR thousands", "status": "agreed"},
             {"code": "S.23.01.22/R0650/C0010", "value": "2.18", "unit": "EUR thousands", "status": "agreed"},
             {"code": "S.23.01.22/R0680/C0010", "value": "3490143", "unit": "EUR thousands", "status": "agreed"},
             {"code": "S.23.01.01/R0620/C0010", "value": "153", "unit": "percent", "status": "agreed"}]
    out = {c["code"]: c for c in se.mark_ratios(cells, {"S.23.01.22/R0690/C0010", "S.23.01.22/R0650/C0010", "S.23.01.01/R0620/C0010"})}
    assert (out["S.23.01.22/R0690/C0010"]["value"], out["S.23.01.22/R0690/C0010"]["unit"]) == ("174", "percent")
    assert (out["S.23.01.22/R0650/C0010"]["value"], out["S.23.01.22/R0650/C0010"]["unit"]) == ("218.00", "percent")
    assert out["S.23.01.22/R0680/C0010"]["unit"] == "EUR thousands"
    assert out["S.23.01.01/R0620/C0010"]["value"] == "153"


def test_a_font_with_a_broken_character_map_is_decoded() -> None:
    lvm = "".join(chr(0x120 - ord(c)) if 0x21 <= ord(c) <= 0xFF else c for c in "Total R0130 7.330")
    assert se.DECODERS["reflect-0x120"](lvm) == "Total R0130 7.330"
    assert se.DECODERS["cyrillic-digits-shift29"]("5ййкй   лн") == "R0010   24"
    assert se.choose_decoder(["no codes here", lvm + "\nR0140 x R0150 y R0160 z R0170 R0180 C0010"]) is None
    pages = [lvm * 8]
    assert se.choose_decoder(pages) == "reflect-0x120"


def test_an_en_dash_or_minus_sign_before_a_number_is_a_minus() -> None:
    assert se.normalise("–10657", None) == "-10657"
    assert se.normalise("−1,234", None) == "-1,234"
    assert se.normalise("–", None) == "–"


def test_gold_keyed_as_printed_matches_a_ratio_marked_as_percent() -> None:
    gold = [{"template": "S.23.01.22", "row": "R0690", "col": "C0010", "value": "1.98"}]
    cells = [{"code": "S.23.01.22/R0690/C0010", "value": "198.00", "unit": "percent", "status": "agreed", "ratio_without_sign": True}]
    assert se.compare_gold(gold, cells)["exact"] == 1
    assert se.compare_gold(gold, [{**cells[0], "ratio_without_sign": False}])["exact"] == 0


def test_a_blank_ratio_is_no_value_not_zero() -> None:
    cells = [{"code": "S.23.01.22/R0690/C0010", "value": "0", "unit": "EUR thousands", "status": "blank-as-zero"},
             {"code": "S.23.01.22/R0680/C0010", "value": "0", "unit": "EUR thousands", "status": "blank-as-zero"}]
    out = {c["code"]: c for c in se.mark_ratios(cells, {"S.23.01.22/R0690/C0010"})}
    assert out["S.23.01.22/R0690/C0010"]["value"] is None and out["S.23.01.22/R0690/C0010"]["unit"] == "percent"
    assert out["S.23.01.22/R0680/C0010"]["value"] == "0"        # an amount blank stays 0 (it can sit inside a sum)


def test_a_minus_sign_printed_apart_from_its_number_in_the_same_column_is_a_minus() -> None:
    lines = ["S.02.01.02", at((82, "C0010")),
             at((0, "Technical provisions - health (similar to life)"), (72, "R0610"), (80, "-"), (100, "373")),
             at((0, "  TP calculated as a whole"), (72, "R0620"), (100, "-")),
             at((0, "  Best estimate"), (72, "R0630"), (80, "-"), (97, "1.745"))]

    cells = se.cells_from_layout(lines, page=166, template=None, fmt=EUROPEAN)

    assert [(c.code, c.text) for c in cells] == [("S.02.01.02/R0610/C0010", "-373"), ("S.02.01.02/R0630/C0010", "-1,745")]


def test_a_nil_dash_stays_apart_when_the_row_has_one_mark_per_column() -> None:
    lines = ["S.05.01.02", at((50, "C0130"), (78, "C0140"), (111, "C0150"), (146, "C0160"), (166, "C0200")),
             at((0, "Geschaeft"), (31, "R0130"), (65, "1"), (93, "-"), (135, "-"), (156, "2.454"), (175, "2.455"))]

    cells = se.cells_from_layout(lines, page=72, template=None, fmt=EUROPEAN)

    assert [(c.code, c.text) for c in cells] == [
        ("S.05.01.02/R0130/C0130", "1"), ("S.05.01.02/R0130/C0160", "2,454"), ("S.05.01.02/R0130/C0200", "2,455")]


def test_amounts_on_a_wrapped_label_line_belong_to_the_row_code_above() -> None:
    lines = ["S.17.01.02", at((80, "C0020"), (96, "C0030")),
             at((0, "R0140"), (14, "Total recoverable from reinsurance/SPV and Finite Re")),
             at((14, "after the adjustment for expected losses due to"), (80, "-17"), (96, "-58")),
             at((14, "counterparty default"))]

    cells = se.cells_from_layout(lines, page=88, template=None)

    assert [(c.code, c.text) for c in cells] == [("S.17.01.02/R0140/C0020", "-17"), ("S.17.01.02/R0140/C0030", "-58")]


def test_a_number_inside_a_wrapped_label_is_not_an_amount() -> None:
    lines = ["S.23.01.01", at((60, "C0010")),
             at((0, "R0220"), (8, "Own funds referred to in"), (62, "5")),
             at((8, "article 68 of the Directive"))]

    cells = se.cells_from_layout(lines, page=1, template=None)

    assert [(c.code, c.text) for c in cells] == [("S.23.01.01/R0220/C0010", "5")]


def test_a_wrapped_label_line_gives_no_amounts_to_a_code_line_that_has_its_own() -> None:
    lines = ["S.17.01.02", at((80, "C0020"), (96, "C0030")),
             at((0, "Gross"), (40, "R0160"), (80, "7,196"), (96, "35,336")),
             at((0, "Total recoverable due to"), (30, "counteRr0p2a4r0ty"), (48, "default"), (80, "2,097"), (96, "701"))]

    cells = se.cells_from_layout(lines, page=185, template=None)

    assert [(c.code, c.text) for c in cells] == [("S.17.01.02/R0160/C0020", "7,196"), ("S.17.01.02/R0160/C0030", "35,336")]


def test_amounts_above_a_row_code_that_stands_alone_belong_to_that_code() -> None:
    lines = ["S.23.01.22", at((110, "C0010"), (125, "C0020")),
             at((3, "Own funds aggregated when using the D&A"), (105, "R0460")),
             at((3, "Total available own funds to meet the consolidated part of the group SCR"), (110, "1,811,160"), (125, "1,512,082")),
             at((105, "R0520")),
             at((3, "from other financial sector and from the undertakings included via D&A )"))]

    cells = se.cells_from_layout(lines, page=40, template=None)

    assert [(c.code, c.text) for c in cells] == [("S.23.01.22/R0520/C0010", "1,811,160"), ("S.23.01.22/R0520/C0020", "1,512,082")]


def test_a_spaced_number_joins_when_the_reader_lost_one_inner_space() -> None:
    fmt = {"thousands": "space", "decimal": ","}
    tokens = [("R0580", 271, 288), ("1794", 293, 311), ("029", 314, 327), ("3774", 352, 371), ("809", 374, 386)]
    assert [t[0] for t in se.merge_spaced_numbers(tokens, fmt)] == ["R0580", "1794029", "3774809"]


def test_a_line_of_amounts_gives_none_to_a_code_line_that_has_its_own() -> None:
    lines = ["S.23.01.01", at((60, "C0010"), (80, "C0020")),
             at((0, "own shares)"), (50, "RU"), (60, "1,305"), (80, "1,305")),
             at((0, "Share premium"), (50, "R0030"), (60, "400"), (80, "400"))]

    cells = se.cells_from_layout(lines, page=75, template=None)

    assert [(c.code, c.text) for c in cells] == [("S.23.01.01/R0030/C0010", "400"), ("S.23.01.01/R0030/C0020", "400")]


def test_tables_side_by_side_give_each_row_code_its_own_amounts() -> None:
    lines = ["S.02.01.02", at((84, "C0010"), (165, "C0010")),
             at((0, "Technical provisions - non-life"), (66, "R0510"), (81, "9,979,195"), (100, "Deferred tax liabilities"),
                (148, "R0780"), (164, "286,703")),
             at((0, "Technical provisions calculated as a whole"), (66, "R0530"), (88, "—"),
                (100, "Debts owed to credit institutions"), (148, "R0800"), (164, "485,608"))]

    cells = se.cells_from_layout(lines, page=50, template=None)

    assert [(c.code, c.text) for c in cells] == [
        ("S.02.01.02/R0510/C0010", "9,979,195"), ("S.02.01.02/R0780/C0010", "286,703"),
        ("S.02.01.02/R0800/C0010", "485,608")]


def test_a_page_title_and_its_column_codes_narrow_the_template_the_row_codes_choose() -> None:
    titles = se.template_titles([{"template": "S.02.01.02", "template_label": "Balance sheet"},
                                 {"template": "S.23.01.01", "template_label": "Own funds"}])
    # the row codes alone tie (R0010, R0030, R0500 are in both); the title decides
    page = ["Balance sheet (Group annual)", "Goodwill R0010 77", "Intangible assets R0030 118", "Total R0500 9"]
    assert se.page_template(None, page, COLUMNS_OF, titles) == "S.02.01.02"
    assert se.page_template(None, ["Own Funds - Group"] + page[1:], COLUMNS_OF, titles) == "S.23.01.01"
    # no title: the column codes of the page rule out a template that has fewer columns
    assert se.page_template("S.02.01.02", ["C0010 C0020 C0030", "R0010 1 2 3", "R0500 4 5 6"], COLUMNS_OF) == "S.23.01.01"


def test_a_named_template_needs_only_two_of_its_rows_on_the_page() -> None:
    columns_of = dict(COLUMNS_OF)
    columns_of.update({("S.05.01.02", r): ["C0010", "C0020"] for r in ("R0110", "R0120")})
    titles = {"Premiums, claims and expenses by line of business": {"S.05.01.02"}, "Balance sheet": {"S.02.01.02"}}
    page = ["Premiums, claims and expenses by line of business", "C0010 C0020",
            "R0110 1 2", "R0120 3 4", "R1410 5 6", "R1420 7 8", "R1500 9 9"]
    assert se.page_template("S.02.01.02", page, columns_of, titles) == "S.05.01.02"


def test_a_cell_left_blank_where_its_row_is_first_printed_keeps_no_later_value() -> None:
    seen = {("S.02.01.02", "R0570"): [{"page": 109, "complete": True, "columns": ["C0010"]},
                                      {"page": 190, "complete": True, "columns": ["C0010"]}],
            ("S.02.01.02", "R0510"): [{"page": 109, "complete": True, "columns": ["C0010"]}]}
    cells = [se.Cell("S.02.01.02", "R0510", "C0010", "100", 109), se.Cell("S.02.01.02", "R0570", "C0010", "2,251", 190)]

    assert se.first_printing(cells, seen) == [se.Cell("S.02.01.02", "R0510", "C0010", "100", 109)]


def test_a_full_label_wins_over_a_label_that_shares_its_first_words() -> None:
    titles = {"Premiums, claims and expenses by line of business": {"S.05.01.02"},
              "Premiums, claims and expenses by country": {"S.05.02.04"},
              "Solvency Capital Requirement - for undertakings on standard formula": {"S.25.01.21"}}
    assert se._titled(["PREMIUMS, CLAIMS AND EXPENSES BY COUNTRY", "R0010 1"], titles) == {"S.05.02.04"}
    assert se._titled(["F.1.6. S.25.01 SOLVENCY CAPITAL REQUIREMENT - STANDARD FORMULA"], titles) == {"S.25.01.21"}


def test_column_codes_of_an_older_release_do_not_override_the_row_codes() -> None:
    columns_of = {("S.25.01.21", r): ["C0110"] for r in ("R0010", "R0020", "R0030", "R0040")}
    columns_of.update({("S.28.02.01", r): ["C0030", "C0040"] for r in ("R0010", "R0020")})
    page = ["C0030 C0040", "R0010 1 2", "R0020 1 2", "R0030 1 2", "R0040 1 2"]
    assert se.page_template(None, page, columns_of) == "S.25.01.21"


def test_a_template_code_of_an_older_release_takes_the_one_template_of_its_family() -> None:
    columns_of = {("S.05.02.04", "R1410"): ["C0220", "C0230"], ("S.05.01.02", "R1410"): ["C0210", "C0280"]}
    lines = ["Appendix 3: Premiums, claims, and expenses by country (S.05.02.01)", at((60, "C0220"), (80, "C0230")),
             at((0, "Gross written premiums"), (40, "R1410"), (60, "1,000"), (80, "2,000"))]
    cells = se.cells_from_layout(lines, page=54, template="S.05.01.02", columns_of=columns_of)
    assert [(c.code, c.text) for c in cells] == [("S.05.02.04/R1410/C0220", "1,000"), ("S.05.02.04/R1410/C0230", "2,000")]
    assert se.line_template("S.05.02.01.01") == "S.05.02.01"
    assert se.same_family("S.25.01.21", {"S.25.01.21", "S.25.01.22"}) is None


@pytest.mark.parametrize("text, unit", [
    ("Amounts in €'000s", "EUR thousands"), ("€000s   €000s", "EUR thousands"), ("En milliers d'euros", "EUR thousands"),
    ("en milliers d’euros  C0010", "EUR thousands"), ("In thousands of euros", "EUR thousands"),
    ("Fuente: QRT S.02.01.02 Cifras en miles de euros", "EUR thousands"), ("(in migliaia di euro)", "EUR thousands"),
    ("EUR migliaia", "EUR thousands"), ("Euro/thousands  C0010", "EUR thousands"), ("Bilanz Werte in TEUR", "EUR thousands"),
    ("In K€", "EUR thousands"), ("Passifs en K€", "EUR thousands"), ("EUR thousand   C0060", "EUR thousands"),
    ("In EUR Thousand", "EUR thousands"), ("Units: EUR thousands", "EUR thousands"),
    ("Alle bedragen zijn x € 1.000 tenzij anders aangegeven", "EUR thousands"), ("en millions d'euros", "EUR millions"),
    ("Folksam Sak-gruppen (belopp i tkr)", "SEK thousands")])
def test_unit_of_a_page_reads_the_unit_lines_the_reports_print(text: str, unit: str) -> None:
    assert se.page_unit(text) == unit


def test_a_template_takes_its_own_page_unit_and_the_report_unit_only_when_its_page_has_none() -> None:
    pages_text = ["S.02.01.02 Balance sheet\nR0010 1\nNo unit printed here",
                  "S.05.01.02 Premiums\nAmounts in €'000s\nR0110 5",
                  "S.23.01.01 Own funds\nEn K€\nR0010 9"]
    units, default = se.report_units(pages_text, [1, 2, 3], "EUR millions")
    assert units == {"S.02.01.02": "EUR millions", "S.05.01.02": "EUR thousands", "S.23.01.01": "EUR thousands"}
    assert default == "EUR millions"


def test_without_a_configured_unit_the_one_unit_the_report_prints_is_the_unit_of_its_other_templates() -> None:
    pages_text = ["S.02.01.02 Balance sheet\nR0010 1", "S.05.01.02 Premiums\nAmounts in €'000s\nR0110 5"]
    units, default = se.report_units(pages_text, [1, 2], None)
    assert units == {"S.02.01.02": "EUR thousands", "S.05.01.02": "EUR thousands"} and default == "EUR thousands"
    two = pages_text + ["S.23.01.01 Own funds\nin EUR millions\nR0010 9"]
    units, default = se.report_units(two, [1, 2, 3], None)
    assert units["S.02.01.02"] == "" and default == ""


def test_a_ratio_without_a_sign_takes_the_reading_its_own_amounts_give() -> None:
    def cell(code, value, unit="EUR thousands"):
        return {"code": f"S.23.01.22/{code}/C0010", "value": value, "unit": unit, "status": "agreed"}
    percent = {"S.23.01.22/R0650/C0010", "S.23.01.22/R0690/C0010"}
    macsf = [cell("R0570", "1188000"), cell("R0610", "100000"), cell("R0650", "11.88"),   # 11.88 times the minimum
             cell("R0660", "250"), cell("R0680", "100"), cell("R0690", "250")]          # 250 percent
    out = {c["code"]: c["value"] for c in se.mark_ratios(macsf, percent)}
    assert out["S.23.01.22/R0650/C0010"] == "1188.00" and out["S.23.01.22/R0690/C0010"] == "250"
    alone = se.mark_ratios([cell("R0650", "11.88")], percent)                           # no amounts to compare with
    assert alone[0]["value"] == "11.88"


def test_a_ratio_read_from_a_workbook_keeps_every_digit_it_has() -> None:
    cell = {"code": "S.23.01.22/R0650/C0010", "value": "2.1011937877851457", "unit": "", "status": "structured"}
    out = se.mark_ratios([cell], {"S.23.01.22/R0650/C0010"})
    assert Decimal(out[0]["value"]) == Decimal("210.11937877851457")


def test_a_labelled_line_of_amounts_between_two_lone_codes_belongs_to_the_code_below() -> None:
    # Unipol S.23.01.22: each label line carries the amounts and its row code stands alone on the next line.
    lines = ["S.23.01.22", at((110, "C0010"), (125, "C0020")),
             at((3, "Non regulated undertakings carrying out financial activities")),
             at((105, "R0430")),
             at((3, "Total own funds of other financial sectors"), (110, "3.120.699"), (125, "3.120.699")),
             at((105, "R0440"))]

    cells = se.cells_from_layout(lines, page=167, template=None, fmt={"thousands": ".", "decimal": ","})

    assert [c.code for c in cells] == ["S.23.01.22/R0440/C0010", "S.23.01.22/R0440/C0020"]
