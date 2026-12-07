# ABOUTME: Tests for sfcr_fetch: the profile of a downloaded SFCR (templates printed, the unit and currency of the
# ABOUTME: annex in several languages, the number format) that the batch config needs before extraction.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sfcr_fetch as sf


def test_templates_printed_reads_template_codes_that_open_a_line_of_any_module() -> None:
    pages = ["Annex\nS.02.01.02 Balance sheet\nR0010 1,000", "S.23.01.22 Own funds\nS.25.05.22 SCR\nsee S.12.01.02 in text"]
    assert sf.templates_printed(pages) == ["S.02.01.02", "S.23.01.22", "S.25.05.22"]


def test_unit_is_read_in_several_languages_and_the_most_frequent_wins() -> None:
    assert sf.guess_unit(["All figures in EUR thousands"], "DE")[0] == "EUR thousands"
    assert sf.guess_unit(["Angaben in Tsd. Euro", "in Tsd. EUR"], "DE")[0] == "EUR thousands"
    assert sf.guess_unit(["Montants en milliers d'euros"], "FR")[0] == "EUR thousands"
    assert sf.guess_unit(["Importi in migliaia di euro"], "IT")[0] == "EUR thousands"
    assert sf.guess_unit(["Datos en miles de euros"], "ES")[0] == "EUR thousands"
    assert sf.guess_unit(["Bedragen x € 1.000"], "NL")[0] == "EUR thousands"
    assert sf.guess_unit(["Beløb i mio. kr."], "DK")[0] == "DKK millions"
    assert sf.guess_unit(["Belopp i tkr"], "SE")[0] == "SEK thousands"
    assert sf.guess_unit(["w tys. zł"], "PL")[0] == "PLN thousands"
    assert sf.guess_unit(["EUR millions", "in EUR million", "in EUR thousands"], "FR")[0] == "EUR millions"
    assert sf.guess_unit(["no unit here"], "FR")[0] == ""


def test_number_format_is_the_separator_style_most_annex_amounts_use() -> None:
    assert sf.guess_number_format(["R0010  1,618,628  2,300.5", "R0020 12,345"]) == {"thousands": ",", "decimal": "."}
    assert sf.guess_number_format(["R0010  1.618.628  2.300,5", "R0020 12.345"]) == {"thousands": ".", "decimal": ","}
    assert sf.guess_number_format(["R0010  1 618 628", "R0020 12 345"]) == {"thousands": "nbsp", "decimal": ","}
    assert sf.guess_number_format(["R0010  1618628"]) is None


def test_a_download_that_is_not_a_pdf_is_refused(tmp_path: Path) -> None:
    html = tmp_path / "x.pdf"
    html.write_bytes(b"<html>bot check</html>")
    assert sf.is_pdf(html) is False
    pdf = tmp_path / "y.pdf"
    pdf.write_bytes(b"%PDF-1.7 ...")
    assert sf.is_pdf(pdf) is True


def test_a_unit_with_no_currency_takes_the_country_currency_and_euro_by_default() -> None:
    assert sf.guess_unit(["Amounts in thousands"], "IT")[0] == "EUR thousands"
    assert sf.guess_unit(["Amounts in thousands"], "SE")[0] == "SEK thousands"
    assert sf.guess_unit(["€'000"], "IE")[0] == "EUR thousands"
    assert sf.guess_unit(["Belopp i tkr"], "FI")[0] == "EUR thousands"


def test_a_space_between_thousands_is_a_number_format_too() -> None:
    assert sf.guess_number_format(["R0060     1 646 557", "R0070    70 733 637", "R0080   573 058"]) == {"thousands": "space", "decimal": ","}
