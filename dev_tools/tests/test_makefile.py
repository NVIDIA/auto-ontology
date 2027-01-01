# SPDX-FileCopyrightText: Copyright (c) 2026 dante01yoon
# SPDX-License-Identifier: Apache-2.0

"""The image targets in the Makefile build what `make help` says they build."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.skipif(
    shutil.which("make") is None, reason="make is not installed"
)


def _dry_run(target: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["make", "-n", target, "REGISTRY=reg", "TAG=t"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )


def _pushed_or_loaded(stdout: str) -> list[str]:
    return re.findall(r"-t (reg/\S+:t)", stdout)


@pytest.mark.parametrize(
    ("target", "images"),
    [
        ("build-backend", ["reg/auto-ontology:t"]),
        ("build-frontend", ["reg/auto-ontology-frontend:t"]),
        ("build", ["reg/auto-ontology:t", "reg/auto-ontology-frontend:t"]),
        ("publish-backend", ["reg/auto-ontology:t"]),
        ("publish-frontend", ["reg/auto-ontology-frontend:t"]),
        ("publish", ["reg/auto-ontology:t", "reg/auto-ontology-frontend:t"]),
    ],
)
def test_image_target_builds_its_images(target: str, images: list[str]) -> None:
    result = _dry_run(target)
    # make reports a target that depends on itself ("Circular build <- build") on stderr.
    assert result.stderr == "", result.stderr
    assert sorted(_pushed_or_loaded(result.stdout)) == sorted(images)


def test_help_lists_each_target_once() -> None:
    help_text = subprocess.run(
        ["make", "help"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout
    targets = re.findall(r"^\s+make (\S+)", help_text, flags=re.MULTILINE)
    assert len(targets) == len(set(targets)), targets
