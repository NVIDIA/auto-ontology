# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Smoke tests for Python wheel packaging and the Docker Compose port bindings."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from zipfile import ZipFile

import pytest

ROOT = Path(__file__).resolve().parents[2]
PERMISSION_RESOURCE = "auto_ontology/server/users/access.json"


def test_wheel_contains_the_permission_resource(tmp_path: Path) -> None:
    subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(tmp_path)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    wheels = list(tmp_path.glob("*.whl"))
    assert len(wheels) == 1

    with ZipFile(wheels[0]) as wheel:
        packaged = wheel.read(PERMISSION_RESOURCE)

    source = (ROOT / "frontend" / "auth" / "access.json").read_bytes()
    assert packaged == source


@pytest.fixture(scope="module")
def compose_command() -> list[str]:
    command = ["docker", "compose"]
    try:
        subprocess.run([*command, "version"], cwd=ROOT, capture_output=True, check=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        pytest.skip("Docker Compose is unavailable")
    return command


@pytest.mark.parametrize("postgres_port", ["5432", "15432"])
def test_compose_publishes_only_the_web_app_beyond_loopback(
    compose_command: list[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    postgres_port: str,
) -> None:
    """The backend, ingestion service, pgAdmin and Postgres stay on 127.0.0.1.

    The backend trusts a forwarded user-id header and the ingestion service has no
    authentication, so publishing them on every interface exposes them to the
    network. Only the web app, which signs users in itself, is published on all
    interfaces.
    """
    monkeypatch.setenv("POSTGRES_PORT", postgres_port)
    # The compose file reads ``env_file: .env``; give it an empty one so the test
    # neither needs nor reads a developer's real ``.env``.
    (tmp_path / ".env").touch()
    result = subprocess.run(
        [
            *compose_command,
            "--project-directory",
            str(tmp_path),
            "--env-file",
            str(ROOT / ".env.example"),
            "-f",
            str(ROOT / "docker-compose.yml"),
            "config",
            "--format",
            "json",
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    services = json.loads(result.stdout)["services"]
    published = {
        name: [
            (port.get("host_ip"), str(port["published"]), int(port["target"]))
            for port in config["ports"]
        ]
        for name, config in services.items()
        if config.get("ports")
    }

    loopback = "127.0.0.1"
    assert published == {
        "auto-ontology": [(loopback, "3001", 3001)],
        "auto-ontology-frontend": [(None, "3000", 3000)],
        "ingestion-service": [(loopback, "3002", 3002)],
        "pgadmin": [(loopback, "5050", 80)],
        "postgres": [(loopback, postgres_port, 5432)],
    }
