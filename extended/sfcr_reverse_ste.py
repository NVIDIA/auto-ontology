# ABOUTME: Puts the ASD-STE100 (Simplified Technical English) rewrites of the reverse-feed texts over the page data,
# ABOUTME: field by field, and writes the review page. The original texts stay in evidence/ and page-data.json.
# SPDX-License-Identifier: Apache-2.0
"""Usage (from nvidia-verum/):

    python3 sfcr_reverse_ste.py <ste dir> <page template> <page out>

<ste dir> holds out-review.json ({"SII-01": {"explanation", "suggested_fix"}}), out-identities.json ({id: text}) and
out-<slug>.json ({"inconsistencies": [{"i", "detail"}], "omitted": [{"i", "item", "searched"}], "no_ontology_home":
[{"i", "disclosure", "why"}], "gates": [{"question", "answer"}], "style": [{"label", "text"}]}). It writes
../../reverse-feed/page-data-ste.json and the page. A missing rewrite stops the build; it never falls back silently.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1].parent / "reverse-feed"
FIELDS = {"inconsistencies": ["detail"], "omitted": ["item", "searched"], "no_ontology_home": ["disclosure", "why"]}


def merge(page: dict, ste: Path) -> dict:
    out = copy.deepcopy(page)
    review = json.loads((ste / "out-review.json").read_text())
    for f in out["review"]:
        new = review[f["id"]]
        f["explanation"], f["suggested_fix"] = new["explanation"], new["suggested_fix"]
    identities = json.loads((ste / "out-identities.json").read_text())
    for slug, ins in out["insurers"].items():
        for i in ins["identities"]:
            i["ontology"] = identities[i["id"]]
        rw = json.loads((ste / f"out-{slug}.json").read_text())
        nar = ins["narrative"]
        for key, fields in FIELDS.items():
            by_i = {x["i"]: x for x in rw[key]}
            if len(by_i) != len(nar[key]):
                raise SystemExit(f"{slug} {key}: {len(by_i)} rewrites for {len(nar[key])} items")
            for i, item in enumerate(nar[key]):
                for fld in fields:
                    item[fld] = by_i[i][fld]
        nar["gates"], nar["style"] = rw["gates"], rw["style"]
    return out


def main(argv: list[str]) -> None:
    ste, template, page_out = (Path(a) for a in argv[:3])
    page = json.loads((PACKAGE / "page-data.json").read_text())
    merged = merge(page, ste)
    (PACKAGE / "page-data-ste.json").write_text(json.dumps(merged, ensure_ascii=False))
    data = json.dumps(merged, ensure_ascii=False).replace("<", "\\u003c")
    page_out.write_text(template.read_text().replace("__DATA__", data))
    print("written", page_out)


if __name__ == "__main__":
    main(sys.argv[1:])
