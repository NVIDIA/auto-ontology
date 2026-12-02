# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Smoke tests for Python packaging and Docker Compose."""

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


@pytest.mark.parametrize(
    ("frontend_bind_address", "postgres_port"),
    [(None, "5432"), ("", "5432"), ("192.0.2.10", "15432"), ("2001:db8::10", "5432")],
    ids=["default", "empty", "frontend-ipv4-custom-postgres-port", "frontend-ipv6"],
)
def test_compose_host_port_bindings(
    compose_command: list[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    frontend_bind_address: str | None,
    postgres_port: str,
) -> None:
    bind_variable = "AUTO_ONTOLOGY_FRONTEND_BIND_ADDRESS"
    if frontend_bind_address is None:
        monkeypatch.delenv(bind_variable, raising=False)
    else:
        monkeypatch.setenv(bind_variable, frontend_bind_address)
    monkeypatch.setenv("POSTGRES_PORT", postgres_port)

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
    published_ports = {
        name: [
            (port.get("host_ip"), port["published"], port["target"])
            for port in config["ports"]
        ]
        for name, config in services.items()
        if config.get("ports")
    }

    loopback = "127.0.0.1"
    assert published_ports == {
        "auto-ontology": [(loopback, "3001", 3001)],
        "auto-ontology-frontend": [(frontend_bind_address or loopback, "3000", 3000)],
        "ingestion-service": [(loopback, "3002", 3002)],
        "pgadmin": [(loopback, "5050", 80)],
        "postgres": [(loopback, postgres_port, 5432)],
    }
