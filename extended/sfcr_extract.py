# ABOUTME: Reads the public QRT annex of an SFCR PDF into cells (template, row, column, printed value, page) with two
# ABOUTME: independent text engines that must agree: pdfplumber words (pdfminer) and pdftotext -layout text (poppler).
# SPDX-License-Identifier: Apache-2.0
"""Usage (from nvidia-verum/):

    uv run --project .. --with pdfplumber python sfcr_extract.py <sfcr.pdf> out/sfcr/<slug>/cells.json \\
        [out/sfcr/<slug>/gold.tsv]

Reader 1 takes the words pdfplumber (pdfminer) places on the page, in points; reader 2 takes the pdftotext -layout
text (poppler), in character columns. Both group the page into lines and apply the same rules: a template line
(S.23.01.01) starts a table, a line of column codes (C0010) is the header, a line with a row code (R0010) is a row,
and an amount printed on a neighbour line of its row code (multi-line labels) belongs to the nearest code line. The
amounts of a row take the column codes in left-to-right order with the smallest total distance to the codes. The two
engines read the text independently; the row and column rules are shared, so the gold set measures the rules.
A cell gets a value only when both readers read the same number; otherwise its status is disagree or one-reader.
Numbers come from the printed text only; nothing here calls a language model. Values stay in the printed unit
(the unit is recorded per template); scaling to currency units happens where rules run.
"""

from __future__ import annotations

import csv
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

TEMPLATE = re.compile(r"^S\.\d{2}\.\d{2}\.\d{2}$")
ROW_CODE = re.compile(r"^R\d{4}$")
COL_CODE = re.compile(r"^C\d{4}$")
NUMBER = re.compile(r"^\(?-?\d{1,3}(?:,\d{3})*(?:\.\d+)?\)?%?$|^\(?-?\d+(?:\.\d+)?\)?%?$")
TOKEN = re.compile(r"\S+")
UNIT = re.compile(r"\b(?:in|units:) ([A-Z]{3}) (thousands?|millions?|units)\b", re.I)
# A unit line of its own under a template title, for example "€ thou" or "€ mn" (Allianz group annex).
SHORT_UNIT = re.compile(r"^\s*(€|EUR)\s*(thou|thousands?|k|mn|m|millions?)\.?\s*$", re.I | re.M)
# The unit lines the reports print in other forms and languages: (pattern, currency, scale).
UNIT_FORMS = [
    (re.compile(r"(?:€|EUR)\s?'?000s?\b|\bK€|\bk€|\bT€|\bTEUR\b|\bkEUR\b|x\s?€\s?1[.,]000\b", re.I), "EUR", "thousands"),
    (re.compile(r"\bEUR\s+thousands?\b|\bthousands of euros\b|\bEuro/thousands\b|\bmilliers d['’]euros\b|"
                r"\bmiles de euros\b|\bmigliaia di euro\b|\bEUR migliaia\b|\bTausend (?:Euro|EUR)\b", re.I), "EUR", "thousands"),
    (re.compile(r"\bEUR\s+millions?\b|\bmillions of euros\b|\bmillions d['’]euros\b|\bmillones de euros\b|"
                r"\bmilioni di euro\b|\bM€|\bMio\.?\s?(?:€|EUR)\b", re.I), "EUR", "millions"),
    (re.compile(r"\btkr\b"), "SEK", "thousands"),
]
SHORT_SCALE = {"thou": "thousands", "thousand": "thousands", "thousands": "thousands", "k": "thousands",
               "mn": "millions", "m": "millions", "million": "millions", "millions": "millions"}
TITLE_END_CODE = re.compile(r"\((S\.\d{2}\.\d{2}\.\d{2})\)\s*$")
MIN_ANNEX_ROW_CODES = 6
# A short word that may stand before the template code on its title line ("QRT S.22.01.22").
TEMPLATE_PREFIX = {"qrt", "template", "modèle", "modele", "tableau", "tabelle", "anlage", "annex", "modello",
                   "plantilla", "formulário", "formulario", "skabelon", "mall"}
NEIGHBOUR_LINES = 2


@dataclass(frozen=True)
class Cell:
    template: str
    row: str
    col: str
    text: str
    page: int

    @property
    def code(self) -> str:
        return f"{self.template}/{self.row}/{self.col}"


def parse_number(text: str | None) -> tuple[Decimal, bool] | None:
    """(value, is_percent) of a printed amount such as 1,633,944, -656,234, (1,234) or 153%; None for text."""
    if text is None:
        return None
    t = text.strip()
    if not t or not NUMBER.match(t):
        return None
    percent = t.endswith("%")
    t = t.rstrip("%")
    negative = t.startswith("(") and t.endswith(")")
    try:
        value = Decimal(t.strip("()").replace(",", ""))
    except InvalidOperation:
        return None
    return (-value if negative else value), percent


FOREIGN_NUMBER = re.compile(r"^\(?-?\d{1,3}(?:\.\d{3})+(?:,\d+)?\)?%?$|^\(?-?\d+(?:,\d+)?\)?%?$")


SPACED_HEAD = re.compile(r"^\(?-?\d+$")
SPACED_TAIL = re.compile(r"^\d{3}(?:,\d+)?\)?%?$")


def merge_spaced_numbers(tokens: list[Token], fmt: dict | None) -> list[Token]:
    """With a space (or no-break space) between thousands ("70 733 637"), the engines give one token per group. Join a
    group to the number token before it (a group of 1-3 digits, a joined number, or a longer number where OCR lost an
    inner space: "1794 029") when the gap is one character wide; columns of a table are further apart. Other formats
    are left alone."""
    if not fmt or fmt.get("thousands") not in {"space", "nbsp"} or not tokens:
        return tokens
    out = [tokens[0]]
    width = lambda tok: (tok[2] - tok[1]) / max(1, len(tok[0]))  # noqa: E731
    for tok in tokens[1:]:
        prev = out[-1]
        gap = tok[1] - prev[2]
        if SPACED_HEAD.match(prev[0]) and SPACED_TAIL.match(tok[0]) and gap <= 1.6 * min(width(prev), width(tok)):
            out[-1] = (prev[0] + tok[0], prev[1], tok[2])
            continue
        out.append(tok)
    return out


def _reflect(text: str) -> str:
    return "".join(chr(0x120 - ord(c)) if 0x21 <= ord(c) <= 0xFF else c for c in text)


def _cyrillic_digits_shift29(text: str) -> str:
    out = []
    for c in text:
        o = ord(c)
        out.append(str(o - 0x0439) if 0x0439 <= o <= 0x0442 else chr(o + 29) if 0x21 <= o <= 0x7E - 29 else c)
    return "".join(out)


# Annexes set in a font whose character map points at the wrong glyphs: the text engines then give text that a fixed
# substitution turns back into codes and figures (LVM: each character reflected; GRAWE: digits as Cyrillic letters,
# Latin shifted by 29). A decoder is used only when it turns a page without row codes into a page with many.
DECODERS = {"reflect-0x120": _reflect, "cyrillic-digits-shift29": _cyrillic_digits_shift29}


def choose_decoder(pages_text: list[str]) -> str | None:
    """The decoder that gives the most row codes, when the plain text has none at all and the decoded text has at
    least one page of a template (MIN_ANNEX_ROW_CODES row codes); else None."""
    if any(re.search(r"\bR\d{4}\b", p) for p in pages_text):
        return None
    best, best_n = None, 0
    for name, fn in DECODERS.items():
        n = max((len(re.findall(r"\bR\d{4}\b", fn(p))) for p in pages_text), default=0)
        if n >= MIN_ANNEX_ROW_CODES and n > best_n:
            best, best_n = name, n
    return best


def normalise(text: str, fmt: dict | None) -> str:
    """A number printed with '.' for thousands and ',' for decimals (fmt) becomes the canonical form (1,618,628;
    257.5%). Other tokens (codes, dates, labels) stay as they are."""
    if len(text) > 1 and text[0] in "\u2013\u2212" and text[1].isdigit():   # an en dash or minus sign as the sign
        text = "-" + text[1:]
    if fmt and fmt.get("thousands") in {"space", "nbsp"}:   # the groups are joined already; only the decimal comma is left
        return text.replace(",", ".") if re.match(r"^\(?-?\d+,\d+\)?%?$", text) else text
    if not fmt or fmt.get("thousands") != "." or not FOREIGN_NUMBER.match(text):
        return text
    return text.replace(".", "\x00").replace(",", ".").replace("\x00", ",")


TABLE_CODE = re.compile(r"^(S\.\d{2}\.\d{2}\.\d{2})\.\d{2}$")


def same_family(code: str, known: set[str]) -> str | None:
    """The one dictionary template of the same family (S.05.02) as a code of an older release (S.05.02.01 when the
    release has only S.05.02.04); None when the family has none or several."""
    family = [t for t in known if t[:7] == code[:7]]
    return family[0] if len(family) == 1 else None


def line_template(line: str) -> str | None:
    """The template code that opens a line ("S.23.01.01" or "S.23.01.01 Eigenmittel"); None for a line with a row code."""
    tokens = line.split()
    if len(tokens) > 1 and tokens[0] == "S" and tokens[1].startswith("."):   # "S .02.01.01": a code split by the text engine
        tokens = ["S" + tokens[1]] + tokens[2:]
    if tokens and tokens[0].lower() in TEMPLATE_PREFIX:
        tokens = tokens[1:]
    if tokens and TABLE_CODE.match(tokens[0]):   # a table code ("S.05.02.01.01") names its template
        tokens = [TABLE_CODE.match(tokens[0]).group(1)] + tokens[1:]
    end = TITLE_END_CODE.search(line)
    if end and not any(ROW_CODE.match(t) for t in tokens):   # "Appendix 1: Balance sheet (S.02.01.02)"
        return end.group(1)
    if not tokens or not TEMPLATE.match(tokens[0]) or any(ROW_CODE.match(t) for t in tokens):
        return None
    return tokens[0]


def page_unit(text: str) -> str:
    m = UNIT.search(text)
    if m:
        scale = m.group(2).lower()
        return f"{m.group(1).upper()} {scale if scale.endswith('s') else scale + 's'}"
    s = SHORT_UNIT.search(text)
    if s:
        return f"EUR {SHORT_SCALE[s.group(2).lower()]}"
    for pattern, currency, scale in UNIT_FORMS:
        if pattern.search(text):
            return f"{currency} {scale}"
    return ""


# Both readers turn a page into lines of tokens (text, start, end) and share the row and column rules below.

Token = tuple[str, float, float]


def _tokens(line: str) -> list[Token]:
    return [(m.group(), m.start(), m.end()) for m in TOKEN.finditer(line)]


def _distance(amount: Token, header: Token) -> float:
    """0 when the amount overlaps the column code; else the nearest of start-to-start, end-to-end, centre-to-centre."""
    _, s, e = amount
    _, hs, he = header
    if min(e, he) - max(s, hs) > 0:
        return 0.0
    return min(abs(e - he), abs(s - hs), abs((s + e) / 2 - (hs + he) / 2))


def assign_columns(amounts: list[Token], header: list[Token]) -> list[str]:
    """Column code of each amount: left-to-right order kept, at most one amount per column, smallest total distance to
    the column codes (dynamic programming). A row with more amounts than columns gets no assignment."""
    n, m = len(amounts), len(header)
    if n == 0 or n > m:
        return []
    inf = float("inf")
    cost = [[inf] * (m + 1) for _ in range(n + 1)]
    take = [[False] * (m + 1) for _ in range(n + 1)]
    for j in range(m + 1):
        cost[0][j] = 0.0
    for i in range(1, n + 1):
        for j in range(i, m + 1):
            skip = cost[i][j - 1]
            use = cost[i - 1][j - 1] + _distance(amounts[i - 1], header[j - 1])
            cost[i][j], take[i][j] = (use, True) if use <= skip else (skip, False)
    out, i, j = [], n, m
    while i > 0:
        if take[i][j]:
            out.append(header[j - 1][0])
            i -= 1
        j -= 1
    return list(reversed(out))


SIGNS = {"-", "\u2013", "\u2212"}


def join_detached_signs(tokens: list[Token], header: list[Token]) -> list[Token]:
    """A minus sign printed at the left edge of a cell, apart from its right-aligned number ("R0610  -      373"),
    becomes part of the number. A lone dash is also a nil mark, so a sign joins the number after it only while the
    row has more marks (amounts and dashes) than column codes, and only right of a row code."""
    code_at = next((i for i, t in enumerate(tokens) if ROW_CODE.match(t[0])), None)
    if code_at is None or not header:
        return tokens
    marks = [t for t in tokens[code_at + 1:] if t[0] in SIGNS or parse_number(t[0]) is not None]
    excess = len(marks) - len(header)
    out = list(tokens[:code_at + 1])
    i = code_at + 1
    while i < len(tokens):
        tok = tokens[i]
        nxt = tokens[i + 1] if i + 1 < len(tokens) else None
        if (excess > 0 and tok[0] in SIGNS and nxt and parse_number(nxt[0]) is not None
                and not nxt[0].startswith(("-", "("))):
            out.append(("-" + nxt[0], tok[1], nxt[2]))
            excess -= 1
            i += 2
            continue
        out.append(tok)
        i += 1
    return out


def cells_from_lines(lines: list[list[Token]], page: int, template: str | None, fmt: dict | None = None,
                     columns_of: dict[tuple[str, str], list[str]] | None = None, seen: dict | None = None) -> list[Cell]:
    """fmt: the number format of the report. columns_of: (template, row) -> the taxonomy's data columns of that row;
    a row printed under no column-code header takes them in order when the counts match, otherwise it is not read.
    seen collects every row code line: (template, row) -> page, the column codes it sits under, and whether every
    amount printed on it was placed in a column (needed before a blank cell of the row may read as 0)."""
    kinds = []   # per line: (template, header tokens, segment, row code token, amount tokens, all tokens) or None
    side: dict[int, list] = {}   # line -> the further row codes of a line with tables side by side: (code, amounts, header)
    header: list[Token] = []
    segment = 0
    for raw in lines:
        tokens = [(normalise(t, fmt), a, b) for t, a, b in merge_spaced_numbers(raw, fmt)]
        opened = line_template(" ".join(t[0] for t in tokens))
        if opened and columns_of and opened not in {k[0] for k in columns_of}:
            opened = same_family(opened, {k[0] for k in columns_of})
            if not opened:   # a code the dictionary does not have (an older release): page_template chose the template
                kinds.append(None)
                continue
        if opened:
            template, header = opened, []
            segment += 1
            kinds.append(None)
            continue
        cols = [t for t in tokens if COL_CODE.match(t[0])]
        rows = [t for t in tokens if ROW_CODE.match(t[0])]
        if cols and not rows:
            header = cols
            segment += 1
            kinds.append(None)
            continue
        tokens = join_detached_signs(tokens, header)
        line_header = list(header)
        if len(rows) > 1:
            # tables printed side by side (assets left, liabilities right): each row code reads only the amounts and
            # column codes up to the next row code
            bounds = [r[1] for r in rows[1:]] + [float("inf")]
            side[len(kinds)] = [(r, [t for t in tokens if r[2] <= t[1] < end and parse_number(t[0]) is not None],
                                 [h for h in header if r[1] <= h[1] < end]) for r, end in zip(rows[1:], bounds[1:])]
            tokens = [t for t in tokens if t[1] < bounds[0]]
            line_header = [h for h in header if h[1] < bounds[0]]
        amounts = [t for t in tokens if parse_number(t[0]) is not None]
        kinds.append((template, line_header, segment, rows[0] if rows else None, amounts, tokens))
    by_row: dict[int, list[Token]] = {}
    for i, k in enumerate(kinds):
        if not k or not k[0] or not k[4] or not (k[1] or columns_of):
            continue
        code = k[3]
        target = i if code else _nearest_code_line(kinds, i, k[2])
        if target is None:
            continue
        code_end = kinds[target][3][2]
        if not code and any(t[1] >= code_end for t in kinds[target][4]):
            continue   # a neighbour line gives amounts only to a code line that prints none of its own
        start = code_end
        words = [t for t in k[5] if t[1] >= code_end and parse_number(t[0]) is None]
        if not code and words:
            # a wrapped label line: only the amounts well right of its last word; a number inside the label
            # ("article 68 of") is text
            last = max(words, key=lambda t: t[2])
            start = last[2] + 3 * (last[2] - last[1]) / max(1, len(last[0]))
        by_row.setdefault(target, []).extend(t for t in k[4] if t[1] >= start)
    cells = []
    for i, k in enumerate(kinds):
        if not k or not k[0] or not k[3]:
            continue
        tmpl, hdr, _, code, _, _ = k
        for row_code, amounts, row_hdr in [(code, sorted(by_row.get(i, []), key=lambda t: t[1]), hdr)] + side.get(i, []):
            if row_hdr:
                columns = [h[0] for h in row_hdr]
                cols = assign_columns(amounts, row_hdr) if amounts else []
            else:
                columns = (columns_of or {}).get((tmpl, row_code[0]), [])
                cols = columns if amounts and len(columns) == len(amounts) else []
            if seen is not None:
                seen.setdefault((tmpl, row_code[0]), []).append(
                    {"page": page, "complete": len(cols) == len(amounts), "columns": columns})
            for (text, _, _), col in zip(amounts, cols):
                cells.append(Cell(tmpl, row_code[0], col, text, page))
    return cells


def _nearest_code_line(kinds: list, i: int, segment: int) -> int | None:
    """The nearest code line of the same table; between two at the same distance, the one with the row code alone on
    its line (the middle line of a label printed on three lines), else the one above. When both codes stand alone and
    the line of amounts starts with label words, the code below wins: the label and its amounts come first and the
    code follows on its own line (Unipol)."""
    labelled = bool(kinds[i][5]) and parse_number(kinds[i][5][0][0]) is None
    for distance in range(1, NEIGHBOUR_LINES + 1):
        found = [j for j in (i - distance, i + distance)
                 if 0 <= j < len(kinds) and kinds[j] and kinds[j][2] == segment and kinds[j][3]]
        if found:
            alone = [j for j in found if len(kinds[j][5]) == 1]
            if len(alone) == 2 and labelled:
                return alone[1]
            return (alone or found)[0]
    return None


def _rows_by_template(columns_of: dict[tuple[str, str], list[str]]) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for template, row in columns_of:
        out.setdefault(template, set()).add(row)
    return out


def _title_words(text: str) -> list[str]:
    """The words of a title line; one-letter tokens ("F.1.6. S.25.01 Solvency ...") are numbering, not words."""
    return [w for w in re.findall(r"[a-zà-ÿ]+", text.lower()) if len(w) > 1]


def template_titles(dictionary: list[dict]) -> dict[str, set[str]]:
    """The DPM label of each template ("Balance sheet", "Own funds") -> the templates that carry it."""
    out: dict[str, set[str]] = {}
    for c in dictionary:
        out.setdefault(c["template_label"], set()).add(c["template"])
    return out


def _titled(lines: list[str], titles: dict[str, set[str]]) -> set[str]:
    """The templates whose label opens a line above the first row code ("Balance sheet (Group annual)"). A full label
    wins; else the first three words decide, so a longer or shortened printed title still matches."""
    full: set[str] = set()
    start: set[str] = set()
    for ln in lines:
        if any(ROW_CODE.match(t) for t in ln.split()):
            break
        words = _title_words(ln)
        for label, templates in titles.items():
            want = _title_words(label)
            if want and words[:len(want)] == want:
                full |= templates
            elif want and words[:3] == want[:3]:
                start |= templates
    return full or start


def page_template(carried: str | None, lines: list[str], columns_of: dict[tuple[str, str], list[str]] | None,
                  titles: dict[str, set[str]] | None = None) -> str | None:
    """The template in force at the top of a page. A page title with a template's DPM label, and the page's column
    codes (a template must have half of them, unless that costs row codes), narrow the candidates. The one carried from the page before stays when
    it is a candidate and the page's row codes fit it; else the candidate that holds most of the page's row codes (a
    page with no title, or a title with a code the dictionary does not have). A title line on the page still opens
    its own template later."""
    if not columns_of:
        return carried
    rows = {t for ln in lines for t in ln.split() if ROW_CODE.match(t)}
    if not rows:
        return carried
    by_template = _rows_by_template(columns_of)
    candidates = set(by_template)
    named = _titled(lines, titles or {}) & candidates
    if named:
        candidates = named
    cols = {t for ln in lines for t in ln.split() if COL_CODE.match(t)}
    if cols:
        cols_of: dict[str, set[str]] = {}
        for (template, _), columns in columns_of.items():
            cols_of.setdefault(template, set()).update(columns)
        # a page can hold two templates, and a report can print the column codes of an older release: the filter
        # stays only when it keeps a template about as good on the row codes
        fitting = {t for t in candidates if len(cols & cols_of[t]) >= 0.5 * len(cols)}
        rows_best = lambda ts: max((len(rows & by_template[t]) for t in ts), default=0)  # noqa: E731
        if fitting and rows_best(fitting) >= 0.9 * rows_best(candidates):
            candidates = fitting
    if carried in candidates and len(rows & by_template[carried]) >= 0.6 * len(rows):
        return carried
    scored = sorted(((len(rows & by_template[t]), -len(by_template[t]), t) for t in candidates), reverse=True)
    best, _, template = scored[0]
    narrowed = len(candidates) < len(by_template)   # a title or the column codes named the candidates
    return template if best >= (2 if narrowed else max(2, 0.5 * len(rows))) else carried


def last_template(lines: list[str], default: str | None) -> str | None:
    return next((t for t in (line_template(ln) for ln in reversed(lines)) if t), default)


# Reader 1: pdfplumber words (pdfminer text engine), positions in points

def word_lines(words: list[dict], tolerance: float = 3.0) -> list[list[Token]]:
    """Words grouped into text lines by their top edge. A vertical gap wider than the usual line pitch becomes empty
    lines, as in the layout text, so a page footer is never a neighbour of the last table row."""
    lines: list[list[dict]] = []
    for w in sorted(words, key=lambda w: (w["top"], w["x0"])):
        if lines and abs(w["top"] - lines[-1][0]["top"]) <= tolerance:
            lines[-1].append(w)
        else:
            lines.append([w])
    tops = [line[0]["top"] for line in lines]
    gaps = sorted(b - a for a, b in zip(tops, tops[1:]))
    pitch = gaps[len(gaps) // 2] if gaps else 1.0
    out: list[list[Token]] = []
    for i, line in enumerate(lines):
        if i:
            out += [[] for _ in range(max(0, round((tops[i] - tops[i - 1]) / pitch) - 1))]
        out.append([(w["text"], w["x0"], w["x1"]) for w in sorted(line, key=lambda w: w["x0"])])
    return out


def upright_words(words: list[dict], height: float) -> list[dict]:
    """A page whose table is set sideways (text running bottom to top) is turned upright: the text line becomes the x
    position and the reading position grows as y falls. Upright words on such a page (running header, page number)
    are dropped. A page that is mostly upright is returned as it is."""
    sideways = [w for w in words if not w.get("upright", True)]
    if len(sideways) <= len(words) / 2:
        return words
    return [{**w, "x0": height - w["bottom"], "x1": height - w["top"], "top": w["x0"], "bottom": w["x1"]} for w in sideways]


def cells_from_words(words: list[dict], page: int, template: str | None, **options) -> list[Cell]:
    return cells_from_lines(word_lines(words), page, template, **options)


def read_words(pdf_path: Path, pages: list[int], decode: str | None = None, titles: dict[str, set[str]] | None = None,
               **options) -> list[Cell]:
    import pdfplumber

    cells: list[Cell] = []
    template = None
    with pdfplumber.open(pdf_path) as pdf:
        for n in pages:
            page = pdf.pages[n - 1]
            words = upright_words(page.extract_words(extra_attrs=["upright"], char_dir_rotated="btt"), page.height)
            if decode:
                words = [{**w, "text": DECODERS[decode](w["text"])} for w in words]
            template = page_template(template, [" ".join(t[0] for t in ln) for ln in word_lines(words)],
                                     options.get("columns_of"), titles)
            cells += cells_from_words(words, n, template, **options)
            template = last_template([" ".join(t[0] for t in line) for line in word_lines(words)], template)
    return cells


# Reader 2: pdftotext -layout text (poppler text engine), positions in character columns

def cells_from_layout(lines: list[str], page: int, template: str | None, **options) -> list[Cell]:
    return cells_from_lines([_tokens(line) for line in lines], page, template, **options)


def layout_pages(pdf_path: Path, decode: str | None = None) -> list[str]:
    text = subprocess.run(["pdftotext", "-layout", str(pdf_path), "-"], capture_output=True, text=True, check=True).stdout
    return [DECODERS[decode](p) for p in text.split("\f")] if decode else text.split("\f")


def read_layout(pages_text: list[str], pages: list[int], titles: dict[str, set[str]] | None = None,
                **options) -> list[Cell]:
    cells: list[Cell] = []
    template = None
    for n in pages:
        template = page_template(template, pages_text[n - 1].splitlines(), options.get("columns_of"), titles)
        cells += cells_from_layout(pages_text[n - 1].splitlines(), n, template, **options)
        template = last_template(pages_text[n - 1].splitlines(), template)
    return cells


CONTINUATION_ROW_CODES = 3


def annex_pages(pages_text: list[str]) -> list[int]:
    """Pages that open a template and carry row codes, and the pages right after them that carry several row codes
    without a template line (a template continued over a page)."""
    out: list[int] = []
    for i, text in enumerate(pages_text):
        codes = len(re.findall(r"\bR\d{4}\b", text))
        opens = any(line_template(ln) for ln in text.splitlines())
        coded = codes >= MIN_ANNEX_ROW_CODES and re.search(r"\bC\d{4}\b", text)   # a QRT page with no template title
        if (opens and codes) or coded or (out and out[-1] == i and codes >= CONTINUATION_ROW_CODES):
            out.append(i + 1)
    return out


def template_units(pages_text: list[str], pages: list[int]) -> dict[str, str]:
    units: dict[str, str] = {}
    for n in pages:
        unit = page_unit(pages_text[n - 1])
        for ln in pages_text[n - 1].splitlines():
            if line_template(ln) and unit:
                units.setdefault(line_template(ln), unit)
    return units


def report_units(pages_text: list[str], pages: list[int], unit: str | None) -> tuple[dict[str, str], str]:
    """The unit of each template and the report's unit. A template takes the unit its own page prints. A template whose
    page prints none takes the report's unit: the configured one, else the one unit all other pages print (none if
    they print several)."""
    printed = template_units(pages_text, pages)
    default = unit or (next(iter(set(printed.values()))) if len(set(printed.values())) == 1 else "")
    templates = {line_template(ln) for n in pages for ln in pages_text[n - 1].splitlines()} - {None}
    return {t: printed.get(t, default) for t in templates | set(printed)}, default


# Agreement, gold comparison

def first_printing(cells: list[Cell], seen: dict) -> list[Cell]:
    """Drop a cell read on a later page when its row was printed earlier, complete and under its column code, with the
    cell left blank: the first printing (mostly the group) is blank there, and the later value belongs to another
    entity of the report (a solo company's balance sheet after the group's)."""
    have = {(c.code, c.page) for c in cells}
    blank_on: dict[str, int] = {}
    for (template, row), entries in seen.items():
        for e in entries:
            for col in e["columns"] if e["complete"] else []:
                code = f"{template}/{row}/{col}"
                if (code, e["page"]) not in have:
                    blank_on[code] = min(blank_on.get(code, e["page"]), e["page"])
    return [c for c in cells if not (c.code in blank_on and blank_on[c.code] < c.page)]


def agree(plumber: list[Cell], poppler: list[Cell], units: dict[str, str], default: str = "") -> list[dict]:
    """One cell per code from the two readers. A report that covers several entities (a group and its solo companies)
    prints the same codes once per entity: each reader keeps the FIRST occurrence (the report's first entity, mostly
    the group) and the cell is marked `repeated`, because the code alone cannot say which entity a value belongs to."""
    a: dict[str, Cell] = {}
    b: dict[str, Cell] = {}
    seen: dict[str, int] = {}
    for reader, cells in ((a, plumber), (b, poppler)):
        for c in cells:
            reader.setdefault(c.code, c)
        for code, n in __import__("collections").Counter(c.code for c in cells).items():
            seen[code] = max(seen.get(code, 0), n)
    out = []
    for code in sorted(set(a) | set(b)):
        ca, cb = a.get(code), b.get(code)
        first = ca or cb
        pa, pb = parse_number(ca.text) if ca else None, parse_number(cb.text) if cb else None
        status = "agreed" if pa is not None and pa == pb else "disagree" if ca and cb else "one-reader"
        value = str(pa[0]) if status == "agreed" else None
        unit = "percent" if (pa or pb) and (pa or pb)[1] else units.get(first.template, default)
        out.append({"code": code, "template": first.template, "row": first.row, "col": first.col, "value": value,
                    "unit": unit, "page": ca.page if ca else cb.page, "status": status, "repeated": seen.get(code, 0) > 1,
                    "readers": {"pdfplumber": ca.text if ca else None, "pdftotext": cb.text if cb else None}})
    return out


def blank_cells(cells: list[dict], seen_a: dict, seen_b: dict, data_cells: set[str], units: dict[str, str],
                default: str = "") -> list[dict]:
    """A blank cell of a published QRT means 0. A data cell reads as 0 only when both readers saw its row code, every
    amount on that row was placed in a column, the row sits under a header that prints the cell's column code (or takes
    the taxonomy columns), and no reader read a value there. Rows or templates the report leaves out stay without value."""
    read = {c["code"] for c in cells}
    zeros: dict[str, dict] = {}
    for (template, row), entries in sorted(seen_a.items()):
        for a in entries:
            match = [b for b in seen_b.get((template, row), []) if b["columns"] == a["columns"] and b["complete"]]
            if not a["complete"] or not match:
                continue
            for col in a["columns"]:
                code = f"{template}/{row}/{col}"
                if code in data_cells and code not in read and code not in zeros:
                    zeros[code] = {"code": code, "template": template, "row": row, "col": col, "value": "0",
                                   "unit": units.get(template, default), "page": a["page"], "status": "blank-as-zero",
                                   "readers": {"pdfplumber": None, "pdftotext": None}}
    zeros = list(zeros.values())
    return zeros


def compare_gold(gold: list[dict[str, str]], cells: list[dict]) -> dict:
    by_code = {c["code"]: c for c in cells}
    exact, misses = 0, []
    for g in gold:
        code = f"{g['template']}/{g['row']}/{g['col']}"
        want = parse_number(g["value"])
        c = by_code.get(code)
        got = c["value"] if c else None
        ok = (c is not None and got is not None and want is not None and Decimal(got) == want[0]
              and (c["unit"] == "percent") == want[1])
        if not ok and c is not None and got is not None and want is not None and c.get("ratio_without_sign"):
            ok = not want[1] and Decimal(got) == want[0] * 100     # printed as 1.98, stored as 198 percent
        if ok:
            exact += 1
        else:
            misses.append({"code": code, "gold": g["value"], "got": got, "status": c["status"] if c else "missing"})
    return {"gold_cells": len(gold), "exact": exact, "rate": exact / len(gold) if gold else 0.0, "misses": misses}


def extract(pdf_path: Path, fmt: dict | None = None, unit: str | None = None,
            columns_of: dict[tuple[str, str], list[str]] | None = None, data_cells: set[str] | None = None,
            decode: str | None = None, titles: dict[str, set[str]] | None = None) -> list[dict]:
    """fmt and unit come from the insurer's config when the report does not print numbers or the unit in English.
    With data_cells (the taxonomy's data cells), blank cells of the rows the report shows are added as 0 (blank_cells)."""
    pages_text = layout_pages(pdf_path, decode)
    pages = annex_pages(pages_text)
    units, default = report_units(pages_text, pages, unit)
    seen_a: dict = {}
    seen_b: dict = {}
    options = {"fmt": fmt, "columns_of": columns_of}
    words = read_words(pdf_path, pages, seen=seen_a, decode=decode, titles=titles, **options)
    layout = read_layout(pages_text, pages, seen=seen_b, titles=titles, **options)
    cells = agree(first_printing(words, seen_a), first_printing(layout, seen_b), units, default)
    return cells + (blank_cells(cells, seen_a, seen_b, data_cells, units, default) if data_cells else [])


# The coverage ratios of S.23.01 and the amounts they divide: ratio row -> (numerator row, denominator row), column C0010.
RATIO_PARTS = {"S.23.01.01": {"R0620": ("R0540", "R0580"), "R0640": ("R0550", "R0600")},
               "S.23.01.22": {"R0630": ("R0560", "R0590"), "R0650": ("R0570", "R0610"), "R0690": ("R0660", "R0680")}}


def _ratio_from_amounts(code: str, values: dict[str, Decimal]) -> Decimal | None:
    """The percent that the ratio cell's own numerator and denominator give, if the report prints both."""
    template, row, _ = code.split("/")
    parts = RATIO_PARTS.get(template, {}).get(row)
    if not parts:
        return None
    num, den = (values.get(f"{template}/{r}/C0010") for r in parts)
    return num / den * 100 if num is not None and den else None


def mark_ratios(cells: list[dict], percent_cells: set[str]) -> list[dict]:
    """A cell the taxonomy types as a percentage but printed without "%" (Sampo prints 174, Allianz 2.18) is a ratio,
    not an amount in the template's unit. When the report prints the ratio's own numerator and denominator, the reading
    (percent or fraction) nearer to their quotient wins (MACSF prints 11.88 for 1,188%). Else a value above 10 is a
    percent, and a value of 10 or less is a fraction and is stored as its percent. Cells printed with "%" are left as
    they are. A blank ratio cell has no value."""
    values = {c["code"]: Decimal(c["value"]) for c in cells
              if c.get("value") is not None and c.get("unit") != "percent" and c["code"] not in percent_cells}
    out = []
    for c in cells:
        if c["code"] in percent_cells and c.get("status") == "blank-as-zero":   # a blank ratio is no value, not 0%
            out.append({**c, "unit": "percent", "value": None})
            continue
        if c["code"] in percent_cells and c.get("unit") != "percent" and c.get("value") is not None:
            v = Decimal(c["value"])
            quotient = _ratio_from_amounts(c["code"], values)
            as_percent = abs(v - quotient) <= abs(v * 100 - quotient) if quotient is not None else abs(v) > 10
            c = {**c, "unit": "percent", "value": c["value"] if as_percent else str(v * 100),
                 "ratio_without_sign": True}
        out.append(c)
    return out


def taxonomy_columns(dictionary: list[dict]) -> dict[tuple[str, str], list[str]]:
    """(template, row) -> the data columns of that row in the cell dictionary, in column order."""
    out: dict[tuple[str, str], list[str]] = {}
    for c in dictionary:
        out.setdefault((c["template"], c["row"]), []).append(c["col"])
    return {k: sorted(v) for k, v in out.items()}


def main(argv: list[str]) -> None:
    pdf, out = Path(argv[0]), Path(argv[1])
    cells = extract(pdf)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cells, ensure_ascii=False, indent=1))
    from collections import Counter
    print(f"{len(cells)} cells; {Counter(c['status'] for c in cells).most_common()}")
    if len(argv) > 2:
        with open(argv[2], encoding="utf-8") as fh:
            result = compare_gold(list(csv.DictReader(fh, delimiter="\t")), cells)
        print(f"gold: {result['exact']}/{result['gold_cells']} exact ({result['rate']:.1%})")
        for m in result["misses"]:
            print("  miss", m)


if __name__ == "__main__":
    main(sys.argv[1:])
