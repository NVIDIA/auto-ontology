# ABOUTME: Downloads the SFCRs of an insurer roster (direct links, or links found on reports pages), checks each file,
# ABOUTME: profiles its QRT annex (templates, unit and currency, number format, language) and writes the batch config.
# SPDX-License-Identifier: Apache-2.0
"""Usage (from nvidia-verum/):

    python3 sfcr_fetch.py <roster.tsv> <found dir> <pdf dir> <status.json> [slug ...] [--force]

roster.tsv has rank, slug, insurer, country, url, link_type, scope, notes. A "Direct PDF" row is fetched from its url;
a "Reports page" row from the pdf_url that an agent recorded in <found dir>/*.json (status "found"). Each PDF goes
to <pdf dir>/<slug>.pdf (outside the repository; never hosted). out/sfcr/<slug>/source.json is written for the batch;
an existing one is kept unless --force. The profile is a best guess from the printed text; the extractor checks it.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
SFCR = HERE / "out" / "sfcr"
# An honest client name; a site that refuses it gets no workaround here (the file is fetched by hand or left out).
AGENT = os.environ.get("SFCR_FETCH_AGENT", "auto-ontology-extended-sfcr-fetch/1.0 (+https://github.com/musicload/auto-ontology-extended)")
KRONE = {"DK": "DKK", "SE": "SEK", "NO": "NOK"}
CURRENCY_OF = {"PL": "PLN", "CZ": "CZK", "HU": "HUF", "RO": "RON", "BG": "BGN"}

# (pattern, currency or None for the local krone / the country's currency, scale)
UNIT_PATTERNS = [
    (r"\b(EUR|DKK|SEK|PLN|USD|GBP|CHF|CZK|HUF|RON)\s*(?:thousands?|'000|000s)\b", "group", "thousands"),
    (r"\bthousands? of (?:euros?|EUR)\b", "EUR", "thousands"),
    (r"\b(?:tsd\.?|tausend)\s*(?:euro|eur|€)", "EUR", "thousands"),
    (r"\bTEUR\b|\bkEUR\b|\bk€|\bT€", "EUR", "thousands"),
    (r"milliers d.euros|en k€|miles de euros|migliaia di euro|milhares de euros", "EUR", "thousands"),
    (r"x\s*€\s*1[.,]000\b|x\s*1[.,]000\s*(?:euro|€)|duizenden euro", "EUR", "thousands"),
    (r"tuhatta euroa|tisoč evrov|tis\. EUR", "EUR", "thousands"),
    (r"\btkr\b|\bt\.\s?kr\b|\btusinde\s+kr|\btusen\s+kr", None, "thousands"),
    (r"\b(?:amounts\s+)?in\s+thousands\b|€\s?'000|EUR\s?'000", None, "thousands"),
    (r"\btys\.?\s*(?:zł|zl|pln)\b", "PLN", "thousands"),
    (r"\b(EUR|DKK|SEK|PLN|USD|GBP|CHF|CZK|HUF|RON)\s*(?:millions?|mn|mio\.?|mln)\b", "group", "millions"),
    (r"\bmillions? of (?:euros?|EUR)\b|millions d.euros|millones de euros|milioni di euro|milhões de euros", "EUR", "millions"),
    (r"miljoen euro|\bmio\.?\s*(?:€|eur|euro)\b|\bMEUR\b|\bm€|miljoonaa euroa|mio\. EUR", "EUR", "millions"),
    (r"\bmio\.?\s*kr\b|\bmkr\b|miljoner kronor|millioner kr", None, "millions"),
    (r"\bMSEK\b", "SEK", "millions"),
    (r"\bmln\.?\s*(?:zł|zl|pln)\b", "PLN", "millions"),
]
COMMA_STYLE = re.compile(r"(?<![\d.,])\d{1,3}(?:,\d{3})+(?:\.\d+)?(?![\d,])")
DOT_STYLE = re.compile(r"(?<![\d.,])\d{1,3}(?:\.\d{3})+(?:,\d+)?(?![\d.])")
NBSP_STYLE = re.compile("\\d{1,3}(?:[\u00a0\u202f]\\d{3})+")
SPACE_STYLE = re.compile(r"(?<![\d,.])\d{1,3}(?: \d{3})+(?![\d])")
STOPWORDS = {
    "en": "the and of for with is are", "de": "der die und das mit für ist", "fr": "le les des et pour est une",
    "it": "il della e per con sono delle", "es": "el los las y para con del", "nl": "het van een en voor met zijn",
    "da": "og af til er det som med", "sv": "och av för är det som med", "fi": "ja on että sekä tai ovat",
    "pl": "i w oraz się na jest dla", "pt": "os da do e para com uma", "sl": "in je za na ki so se",
}


def local_currency(phrase: str, country: str) -> str:
    """The currency of a unit phrase that names none: the euro sign, else the country's own currency, else EUR."""
    if "€" in phrase or "eur" in phrase.lower():
        return "EUR"
    return KRONE.get(country) or CURRENCY_OF.get(country, "EUR")


def templates_printed(pages_text: list[str]) -> list[str]:
    """Template codes (any module) that open a title line, in code order (the extractor's own rule)."""
    import sfcr_extract as se

    return sorted({t for text in pages_text for line in text.splitlines() if (t := se.line_template(line))})


def guess_unit(texts: list[str], country: str) -> tuple[str, str]:
    """("EUR thousands", evidence) from the most frequent unit phrase, or ("", "") when none is printed."""
    votes: Counter = Counter()
    evidence: dict[str, str] = {}
    for text in texts:
        for pattern, currency, scale in UNIT_PATTERNS:
            for m in re.finditer(pattern, text, re.I):
                cur = m.group(1).upper() if currency == "group" else currency or local_currency(m.group(0), country)
                if currency == "EUR" and country in CURRENCY_OF:
                    cur = "EUR"
                key = f"{cur} {scale}"
                votes[key] += 1
                evidence.setdefault(key, m.group(0))
    if not votes:
        return "", ""
    best = votes.most_common(1)[0][0]
    return best, evidence[best]


def guess_number_format(texts: list[str]) -> dict | None:
    """The separator style most amounts of the annex use; None when no amount has a thousands separator."""
    joined = "\n".join(texts)
    counts = {",": len(COMMA_STYLE.findall(joined)), ".": len(DOT_STYLE.findall(joined)), "nbsp": len(NBSP_STYLE.findall(joined)),
              "space": len(SPACE_STYLE.findall(joined))}
    style, n = max(counts.items(), key=lambda kv: kv[1])
    if n == 0:
        return None
    return {"thousands": style, "decimal": "." if style == "," else ","}


def guess_language(texts: list[str]) -> str:
    words = Counter(w.lower() for t in texts for w in re.findall(r"[A-Za-zÀ-ÿ]+", t))
    scores = {lang: sum(words[w] for w in ws.split()) for lang, ws in STOPWORDS.items()}
    return max(scores, key=scores.get) if any(scores.values()) else ""


def is_pdf(path: Path) -> bool:
    with open(path, "rb") as fh:
        return fh.read(5) == b"%PDF-"


def download(url: str, dest: Path) -> dict:
    """Fetch url to dest; refuse anything that is not a PDF (a bot-check page, an HTML index)."""
    with tempfile.TemporaryDirectory() as tmp:
        part = Path(tmp) / "file"
        run = subprocess.run(["curl", "-sSL", "--max-time", "300", "-A", AGENT, "-H", "Accept: application/pdf,*/*",
                              "-H", "Accept-Language: en,de;q=0.8,fr;q=0.6", "-o", str(part), url],
                             capture_output=True, text=True)
        if run.returncode != 0 or not part.exists():
            return {"status": "download-failed", "error": (run.stderr or "no file").strip()[:200]}
        if not is_pdf(part):
            return {"status": "not-a-pdf", "error": part.read_bytes()[:120].decode("latin-1")}
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(part), dest)
    data = dest.read_bytes()
    info = subprocess.run(["pdfinfo", str(dest)], capture_output=True, text=True).stdout
    pages = int(re.search(r"Pages:\s+(\d+)", info).group(1)) if "Pages:" in info else None
    return {"status": "downloaded", "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data), "pages": pages}


def profile(pdf: Path, country: str) -> dict:
    import sfcr_extract as se

    pages_text = se.layout_pages(pdf)
    annex = se.annex_pages(pages_text)
    decode = None
    if not annex:   # a font with a broken character map (LVM, GRAWE): try the known decoders
        decode = se.choose_decoder(pages_text)
        if decode:
            pages_text = se.layout_pages(pdf, decode)
            annex = se.annex_pages(pages_text)
    texts = [pages_text[n - 1] for n in annex]
    unit, evidence = guess_unit(texts or pages_text, country)
    return {"annex_pages": annex, "templates_printed": templates_printed(texts), "unit_guess": unit,
            "unit_evidence": evidence, "number_format_guess": guess_number_format(texts),
            "language": guess_language(pages_text[:6]), "font_decode": decode}


def found_links(found_dir: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for f in sorted(found_dir.glob("batch-*.json")):
        for row in json.loads(f.read_text()):
            out[row["slug"]] = row
    return out


def process(row: dict, found: dict[str, dict], pdf_dir: Path, force: bool) -> dict:
    slug = row["slug"]
    folder = SFCR / slug
    base = {"slug": slug, "rank": int(row["rank"]), "insurer": row["insurer"], "country": row["country"],
            "scope": row["scope"], "link_type": row["link_type"]}
    if (folder / "source.json").exists() and not force:
        return {**base, "status": "kept", "note": "source.json exists"}
    hit = found.get(slug, {})
    url = row["url"] if row["link_type"] == "Direct PDF" else hit.get("pdf_url")
    if not url:
        return {**base, "status": hit.get("status", "no-link"), "note": hit.get("note", "no PDF link recorded")}
    pdf = pdf_dir / f"{slug}.pdf"
    got = download(url, pdf)
    if got["status"] != "downloaded":
        return {**base, **got, "download_url": url}
    prof = profile(pdf, row["country"])
    config = {
        "insurer": row["insurer"], "rank": int(row["rank"]), "country": row["country"],
        "report_scope": hit.get("report_scope", row["scope"].lower()), "entity": hit.get("entity", row["insurer"]),
        "page_url": hit.get("page_url") or url, "download_url": url, "pdf_path": str(pdf),
        "sha256": got["sha256"], "bytes": got["bytes"], "pages": got["pages"],
        "downloaded": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
        "language": prof["language"], "annex_pages": prof["annex_pages"], "templates_printed": prof["templates_printed"],
        "unit_evidence": prof["unit_evidence"], "taxonomy": {"release": "EIOPA Solvency II DPM 2.8.2", "modules": ["aps", "apg"]},
        "notes": "; ".join(x for x in (row.get("notes"), hit.get("note")) if x),
    }
    if prof["unit_guess"]:
        config["unit"] = prof["unit_guess"]
    if prof["number_format_guess"] and prof["number_format_guess"]["thousands"] != ",":
        config["number_format"] = prof["number_format_guess"]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "source.json").write_text(json.dumps(config, ensure_ascii=False, indent=1))
    return {**base, "status": "downloaded", "pages": got["pages"], "annex_pages": len(prof["annex_pages"]),
            "templates": len(prof["templates_printed"]), "unit": prof["unit_guess"], "language": prof["language"],
            "number_format": (prof["number_format_guess"] or {}).get("thousands", "")}


def apply_extras(annex_dir: Path, replacements: dict[str, str], pdf_dir: Path, roster: dict[str, dict]) -> list[dict]:
    """The agents' second look: a main document to replace (the solo report where the group one was meant, the annual
    accounts instead of the SFCR, a site that needs extra headers) and a separate QRT annex in PDF. A replaced document is
    downloaded and profiled again; an annex PDF with row codes becomes the file the extractor reads (annex_pdf_path)."""
    findings = {row["slug"]: row for f in sorted(annex_dir.glob("batch-*.json")) if ".input." not in f.name
                for row in json.loads(f.read_text())}
    out = []
    for slug, url in replacements.items():
        result = process(roster[slug], {slug: {"pdf_url": url, "status": "found", "note": "replaced after the annex check"}},
                         pdf_dir, force=True) if roster[slug]["link_type"] != "Direct PDF" else \
            process({**roster[slug], "url": url}, {}, pdf_dir, force=True)
        out.append({**result, "extra": "replaced main document"})
    for slug, f in findings.items():
        if f.get("finding") != "annex-not-in-pdf" or f.get("annex_format") != "pdf" or not f.get("annex_url") or slug in replacements:
            continue
        src = SFCR / slug / "source.json"
        if not src.exists():
            continue
        target = pdf_dir / f"{slug}-annex.pdf"
        got = download(f["annex_url"], target)
        row = {"slug": slug, "extra": "separate annex", **{k: v for k, v in got.items() if k != "error"}}
        if got["status"] == "downloaded":
            prof = profile(target, roster[slug]["country"])
            config = json.loads(src.read_text())
            if prof["annex_pages"]:
                config.update({"annex_pdf_path": str(target), "annex_url": f["annex_url"], "annex_sha256": got["sha256"],
                               "annex_pages": prof["annex_pages"], "templates_printed": prof["templates_printed"]})
                if prof["unit_guess"] and not config.get("unit"):
                    config["unit"] = prof["unit_guess"]
                if prof["number_format_guess"] and prof["number_format_guess"]["thousands"] != ",":
                    config["number_format"] = prof["number_format_guess"]
                src.write_text(json.dumps(config, ensure_ascii=False, indent=1))
            row.update({"annex_pages": len(prof["annex_pages"]), "templates": len(prof["templates_printed"])})
        out.append(row)
    return out


def main(argv: list[str]) -> None:
    if argv and argv[0] == "--extras":
        # sfcr_fetch.py --extras <roster.tsv> <annex dir> <replacements.json> <pdf dir> <out.json>
        roster = {r["slug"]: r for r in csv.DictReader(Path(argv[1]).open(), delimiter="\t")}
        result = apply_extras(Path(argv[2]), json.loads(Path(argv[3]).read_text()), Path(argv[4]), roster)
        Path(argv[5]).write_text(json.dumps(result, ensure_ascii=False, indent=1))
        print(Counter((r.get("extra"), r["status"], bool(r.get("annex_pages"))) for r in result))
        return
    force = "--force" in argv
    args = [a for a in argv if a != "--force"]
    roster_path, found_dir, pdf_dir, status_path = (Path(a) for a in args[:4])
    wanted = set(args[4:])
    rows = [r for r in csv.DictReader(roster_path.open(), delimiter="\t") if not wanted or r["slug"] in wanted]
    found = found_links(found_dir)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda r: process(r, found, pdf_dir, force), rows))
    old = {r["slug"]: r for r in json.loads(status_path.read_text())} if status_path.exists() else {}
    old.update({r["slug"]: r for r in results})
    status_path.write_text(json.dumps(sorted(old.values(), key=lambda r: r["rank"]), ensure_ascii=False, indent=1))
    print(Counter(r["status"] for r in results))


if __name__ == "__main__":
    main(sys.argv[1:])
