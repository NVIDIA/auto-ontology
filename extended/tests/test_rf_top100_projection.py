# ABOUTME: Tests for rf_top100_projection: the SFCRReport facts that come from the report text and national audit law.
# ABOUTME: Covers the printed and the missing publication date, the approval date precision and the audit status rules.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import rf_top100_projection as rp

SCOPE = {"FR": {"solo": "none", "group": "none"}, "DE": {"solo": "S.02.01 (VAG §35(2))", "group": "group S.02.01"}}


def test_a_report_without_a_printed_publication_date_gives_a_known_null() -> None:
    facts = rp.report_text_facts("x", "FR", "solo", {}, SCOPE, {})
    assert facts["publicationDate"]["value"] is None
    printed = rp.report_text_facts("x", "FR", "solo", {"publication_date_printed": {"date": "2026-04-02", "page": 92}},
                                   SCOPE, {})
    assert printed["publicationDate"] == {"value": "2026-04-02", "page": 92}


def test_only_a_full_approval_date_becomes_a_fact() -> None:
    assert rp.report_text_facts("x", "FR", "solo", {"approval": {"date": "2026-04-08", "page": 3}}, SCOPE, {})[
        "approvalDate"] == {"value": "2026-04-08", "page": 3}
    assert "approvalDate" not in rp.report_text_facts("x", "FR", "solo", {"approval": {"date": "2026-03"}}, SCOPE, {})
    assert "approvalDate" not in rp.report_text_facts("x", "FR", "solo", {"approval": {"date": None}}, SCOPE, {})


def test_the_audit_status_follows_the_national_law_and_the_reviewed_evidence() -> None:
    none = rp.report_text_facts("x", "FR", "group", {}, SCOPE, {})
    assert (none["auditRequiredScope"]["value"], none["auditOpinionStatus"]["value"]) == ("none", "NotRequired")
    required = rp.report_text_facts("x", "DE", "group", {}, SCOPE, {})
    assert required["auditRequiredScope"]["value"] == "group S.02.01" and "auditOpinionStatus" not in required
    issued = rp.report_text_facts("x", "DE", "solo", {}, SCOPE, {"x": {"page": 63}})
    assert issued["auditOpinionStatus"] == {"value": "Issued", "page": 63}
    assert rp.report_text_facts("x", "IE", "group", {}, SCOPE, {}).keys() == {"publicationDate"}
