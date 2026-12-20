# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Helm chart tests for shared ingestion auth token rendering and documentation.

Ensures that offline renders (``helm template`` / Argo CD) never leave the
backend and ingestion Deployments with mismatched ``INGESTION_SERVICE_AUTH_TOKEN``
values, that ``randAlphaNum`` is evaluated once per render across ``secret.yaml``
and both Deployment ``checksum/secret`` annotations, and that ``values.yaml``
accurately documents ``bundledSecret.enabled=false`` behavior.
"""

from __future__ import annotations

import hashlib
import pathlib
import re
import shutil
import subprocess
from typing import Any

import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[3]
CHART_DIR = ROOT / "helm" / "auto-ontology"
VALUES_YAML = CHART_DIR / "values.yaml"
HELM_BIN = shutil.which("helm")

requires_helm = pytest.mark.skipif(
    HELM_BIN is None,
    reason="helm binary not installed",
)


def _helm_template(
    chart_dir: pathlib.Path,
    *extra_args: str,
    release: str = "rel",
) -> str:
    assert HELM_BIN is not None
    cmd = [HELM_BIN, "template", release, str(chart_dir), *extra_args]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, (
        f"helm template failed ({res.returncode}):\nSTDOUT:\n{res.stdout}\n"
        f"STDERR:\n{res.stderr}"
    )
    return res.stdout


def _extract_source_section(rendered: str, source_suffix: str) -> str:
    """Extract the exact raw template output for a ``# Source: ...`` section."""
    parts = re.split(r"(?m)^---\n# Source: ", rendered)
    for part in parts[1:]:
        header, _, body = part.partition("\n")
        if header.strip().endswith(source_suffix):
            # Helm CLI separates rendered template documents with a single extra
            # newline before the next ``---`` delimiter; strip only that
            # separator so the remaining bytes match ``include`` verbatim.
            return body[:-1] if body.endswith("\n\n") else body
    raise AssertionError(f"Source ending with {source_suffix!r} not found")


def _docs_by_kind_name(rendered: str) -> dict[tuple[str, str], dict[str, Any]]:
    docs = [doc for doc in yaml.safe_load_all(rendered) if doc]
    return {(doc["kind"], doc["metadata"]["name"]): doc for doc in docs}


def test_values_yaml_documents_bundled_secret_disabled_behavior() -> None:
    """``values.yaml`` must state ``ingestionServiceAuthToken`` has no effect when ``bundledSecret.enabled=false``."""
    text = VALUES_YAML.read_text()
    match = re.search(
        r"((?:^#.*\n)+)^ingestionServiceAuthToken:",
        text,
        flags=re.M,
    )
    assert match is not None, (
        "ingestionServiceAuthToken comment block missing in values.yaml"
    )
    comment = match.group(1)

    assert "bundledSecret.enabled=true" in comment
    assert "bundledSecret.enabled=false" in comment
    assert "INGESTION_SERVICE_AUTH_TOKEN" in comment
    assert "<release>-secrets" in comment
    assert "503" in comment
    # Old misleading text implied setting this value works when managing the
    # Secret outside the chart.
    assert "Set explicitly when managing the Secret outside" not in comment


@requires_helm
def test_helm_lint_passes() -> None:
    assert HELM_BIN is not None
    res = subprocess.run(
        [HELM_BIN, "lint", str(CHART_DIR)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"helm lint failed:\n{res.stdout}\n{res.stderr}"
    assert "0 chart(s) failed" in res.stdout


@requires_helm
def test_offline_render_shares_single_generated_token_and_matching_secret_checksum() -> (
    None
):
    """Offline render with auto-generated secrets must produce one token and matching checksums."""
    rendered = _helm_template(
        CHART_DIR,
        "--set",
        "adminEmail=admin@example.com",
        "--set",
        "adminPassword=bootstrap-password",
    )
    docs = _docs_by_kind_name(rendered)

    secret = docs[("Secret", "rel-secrets")]
    token = secret["stringData"]["INGESTION_SERVICE_AUTH_TOKEN"]
    auth_secret = secret["stringData"]["AUTH_SECRET"]
    assert len(token) == 48
    assert len(auth_secret) == 48

    backend_ann = docs[("Deployment", "rel")]["spec"]["template"]["metadata"].get(
        "annotations"
    )
    ingestion_ann = docs[("Deployment", "ingestion")]["spec"]["template"][
        "metadata"
    ].get("annotations")
    assert backend_ann is not None and "checksum/secret" in backend_ann
    assert ingestion_ann is not None and "checksum/secret" in ingestion_ann
    assert backend_ann["checksum/secret"] == ingestion_ann["checksum/secret"]

    # The checksum on BOTH Deployments must match the exact rendered secret.yaml
    # from this same Helm render — proving randAlphaNum was NOT re-evaluated per
    # Deployment or separately in secret.yaml.
    secret_raw = _extract_source_section(rendered, "/templates/secret.yaml")
    expected_sha = hashlib.sha256(secret_raw.encode("utf-8")).hexdigest()
    assert backend_ann["checksum/secret"] == expected_sha
    assert ingestion_ann["checksum/secret"] == expected_sha


@requires_helm
def test_explicit_token_is_deterministic_and_rotation_updates_both_deployments() -> (
    None
):
    """Explicit secrets yield identical renders; rotating token updates both Deployments together."""
    common = (
        "--set",
        "adminEmail=admin@example.com",
        "--set",
        "adminPassword=bootstrap-password",
        "--set",
        "authSecret=fixed-auth-secret-0123456789",
    )
    render_a = _helm_template(
        CHART_DIR, *common, "--set", "ingestionServiceAuthToken=token-v1"
    )
    render_b = _helm_template(
        CHART_DIR, *common, "--set", "ingestionServiceAuthToken=token-v1"
    )
    assert render_a == render_b

    docs_v1 = _docs_by_kind_name(render_a)
    cs_backend_v1 = docs_v1[("Deployment", "rel")]["spec"]["template"]["metadata"][
        "annotations"
    ]["checksum/secret"]
    cs_ingestion_v1 = docs_v1[("Deployment", "ingestion")]["spec"]["template"][
        "metadata"
    ]["annotations"]["checksum/secret"]
    assert cs_backend_v1 == cs_ingestion_v1

    render_v2 = _helm_template(
        CHART_DIR, *common, "--set", "ingestionServiceAuthToken=token-v2"
    )
    docs_v2 = _docs_by_kind_name(render_v2)
    cs_backend_v2 = docs_v2[("Deployment", "rel")]["spec"]["template"]["metadata"][
        "annotations"
    ]["checksum/secret"]
    cs_ingestion_v2 = docs_v2[("Deployment", "ingestion")]["spec"]["template"][
        "metadata"
    ]["annotations"]["checksum/secret"]
    assert cs_backend_v2 == cs_ingestion_v2
    assert cs_backend_v2 != cs_backend_v1


@requires_helm
def test_pod_annotations_merge_and_bundled_secret_disabled() -> None:
    """User ``podAnnotations`` merge cleanly and ``bundledSecret.enabled=false`` omits checksum."""
    rendered_enabled = _helm_template(
        CHART_DIR,
        "--set",
        "adminEmail=admin@example.com",
        "--set",
        "adminPassword=bootstrap-password",
        "--set",
        "authSecret=fixed-auth",
        "--set",
        "ingestionServiceAuthToken=fixed-tok",
        "--set",
        "podAnnotations.rolledAt=2026-12-20",
        "--set",
        "podAnnotations.checksum/secret=stale-override",
    )
    docs_enabled = _docs_by_kind_name(rendered_enabled)
    secret_raw = _extract_source_section(rendered_enabled, "/templates/secret.yaml")
    expected_sha = hashlib.sha256(secret_raw.encode("utf-8")).hexdigest()
    for name in ("rel", "ingestion"):
        ann = docs_enabled[("Deployment", name)]["spec"]["template"]["metadata"][
            "annotations"
        ]
        assert ann["rolledAt"] == "2026-12-20"
        assert ann["checksum/secret"] == expected_sha

    # bundledSecret.enabled=false with empty podAnnotations: no Secret, no annotations.
    rendered_off = _helm_template(
        CHART_DIR,
        "--set",
        "bundledSecret.enabled=false",
    )
    docs_off = _docs_by_kind_name(rendered_off)
    assert ("Secret", "rel-secrets") not in docs_off
    for name in ("rel", "ingestion"):
        meta = docs_off[("Deployment", name)]["spec"]["template"]["metadata"]
        assert "annotations" not in meta

    # bundledSecret.enabled=false with custom podAnnotations: keeps custom annotations only.
    rendered_off_ann = _helm_template(
        CHART_DIR,
        "--set",
        "bundledSecret.enabled=false",
        "--set",
        "podAnnotations.rolledAt=2026-12-20",
    )
    docs_off_ann = _docs_by_kind_name(rendered_off_ann)
    for name in ("rel", "ingestion"):
        ann = docs_off_ann[("Deployment", name)]["spec"]["template"]["metadata"][
            "annotations"
        ]
        assert ann == {"rolledAt": "2026-12-20"}


@requires_helm
def test_subchart_render_shares_secret_checksum(tmp_path: pathlib.Path) -> None:
    """When embedded as a subchart, backend/ingestion still share the exact secret checksum."""
    umbrella = tmp_path / "umbrella"
    (umbrella / "templates").mkdir(parents=True)
    (umbrella / "charts").mkdir(parents=True)
    (umbrella / "Chart.yaml").write_text(
        "apiVersion: v2\nname: umbrella\nversion: 0.1.0\n"
    )
    (umbrella / "values.yaml").write_text(
        "auto-ontology:\n"
        "  adminEmail: admin@example.com\n"
        "  adminPassword: bootstrap-password\n"
    )
    shutil.copytree(CHART_DIR, umbrella / "charts" / "auto-ontology")

    rendered = _helm_template(umbrella)
    docs = _docs_by_kind_name(rendered)
    secret_raw = _extract_source_section(rendered, "/templates/secret.yaml")
    expected_sha = hashlib.sha256(secret_raw.encode("utf-8")).hexdigest()
    backend_cs = docs[("Deployment", "rel")]["spec"]["template"]["metadata"][
        "annotations"
    ]["checksum/secret"]
    ingestion_cs = docs[("Deployment", "ingestion")]["spec"]["template"]["metadata"][
        "annotations"
    ]["checksum/secret"]
    assert backend_cs == ingestion_cs == expected_sha
