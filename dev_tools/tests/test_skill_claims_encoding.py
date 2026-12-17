# SPDX-FileCopyrightText: 2026 souljoy
# SPDX-License-Identifier: Apache-2.0

"""Keep skill claim input decoding independent of the system locale."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_skill_claim_inputs_use_explicit_encoding(tmp_path: Path) -> None:
    skill = tmp_path / "skill.md"
    skill.write_text("UTF-8 example: café — 東京\n", encoding="utf-8")
    script = """
import sys
from pathlib import Path
from dev_tools import check_skill_claims as checker

skill = Path(sys.argv[1])
checker.REPO = skill.parent
checker._openapi()
checker._mcp_tools()
checker.check_file(skill)
"""
    # Catch missing encodings even on machines whose default is already UTF-8.
    subprocess.run(
        [
            sys.executable,
            "-X",
            "warn_default_encoding",
            "-W",
            "error::EncodingWarning:dev_tools.check_skill_claims",
            "-c",
            script,
            str(skill),
        ],
        cwd=Path(__file__).resolve().parents[2],
        check=True,
    )
