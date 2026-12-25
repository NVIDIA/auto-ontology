# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the Helm chart renders to. Skips where ``helm`` is not installed."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

CHART = Path(__file__).resolve().parents[2] / "helm" / "auto-ontology"


def _render(**values: Any) -> subprocess.CompletedProcess[str]:
    if shutil.which("helm") is None:
        pytest.skip("helm is not installed")
    values = {"adminEmail": "admin@example.com", "adminPassword": "unused", **values}
    sets = [
        part for key, value in values.items() for part in ("--set", f"{key}={value}")
    ]
    return subprocess.run(
        ["helm", "template", "test", str(CHART), *sets], capture_output=True, text=True
    )


def test_two_ingestion_pods_never_run_at_once() -> None:
    """Uploaded documents are on the disk of the pod that received them."""
    rendered = _render()
    assert rendered.returncode == 0, rendered.stderr
    [ingestion] = [
        item
        for item in yaml.safe_load_all(rendered.stdout)
        if item
        and item["kind"] == "Deployment"
        and item["metadata"]["name"] == "ingestion"
    ]
    assert ingestion["spec"]["replicas"] == 1
    assert ingestion["spec"]["strategy"] == {"type": "Recreate"}

    refused = _render(**{"ingestion.replicas": 2})
    assert refused.returncode != 0
    assert "ingestion.replicas can be at most 1" in refused.stderr
