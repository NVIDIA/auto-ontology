# SPDX-FileCopyrightText: 2026 pasmud
# SPDX-License-Identifier: Apache-2.0

"""Tests for local authentication credential initialization."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from dev_tools import init_env

ROOT = Path(__file__).resolve().parents[2]
AUTH_SETTINGS = re.compile(
    r"^(AUTH_SECRET|AUTO_ONTOLOGY_ADMIN_PASSWORD)=(.*)$", re.MULTILINE
)


def _read_auth_settings(path: Path) -> dict[str, str]:
    return dict(AUTH_SETTINGS.findall(path.read_text(encoding="utf-8")))


def _run_init(project: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(ROOT / "dev_tools" / "init_env.py")],
        cwd=project,
        capture_output=True,
        text=True,
    )


@pytest.fixture
def local_project(tmp_path: Path) -> Path:
    shutil.copyfile(ROOT / ".env.example", tmp_path / ".env.example")
    return tmp_path


def test_template_requires_local_auth_credentials() -> None:
    assert _read_auth_settings(ROOT / ".env.example") == {
        "AUTH_SECRET": "",
        "AUTO_ONTOLOGY_ADMIN_PASSWORD": "",
    }


def test_init_creates_unique_credentials(local_project: Path) -> None:
    other_project = local_project / "other"
    other_project.mkdir()
    template = local_project / ".env.example"
    shutil.copyfile(template, other_project / ".env.example")

    generated = []
    for project in (local_project, other_project):
        result = _run_init(project)
        assert result.returncode == 0, result.stderr
        env_file = project / ".env"
        env_text = env_file.read_text(encoding="utf-8")
        assert AUTH_SETTINGS.sub(r"\1=", env_text) == template.read_text(
            encoding="utf-8"
        )

        settings = _read_auth_settings(env_file)
        assert re.fullmatch(r"[a-f0-9]{64}", settings["AUTH_SECRET"])
        assert re.fullmatch(r"[a-f0-9]{48}", settings["AUTO_ONTOLOGY_ADMIN_PASSWORD"])
        assert all(
            secret not in result.stdout + result.stderr for secret in settings.values()
        )
        if os.name != "nt":
            assert env_file.stat().st_mode & 0o777 == 0o600
        generated.append(settings)

    for key in generated[0]:
        assert generated[0][key] != generated[1][key]


def test_init_preserves_existing_env(local_project: Path) -> None:
    env_file = local_project / ".env"
    original = (
        b"AUTH_SECRET=keep-existing\r\nDEFAULT_MODELS_API_KEY=already-configured\r\n"
    )
    env_file.write_bytes(original)

    result = _run_init(local_project)

    assert result.returncode != 0
    assert ".env already exists" in result.stderr
    assert env_file.read_bytes() == original


def test_init_rejects_incomplete_template(local_project: Path) -> None:
    (local_project / ".env.example").write_text("AUTH_SECRET=\n", encoding="utf-8")

    result = _run_init(local_project)

    assert result.returncode != 0
    assert "AUTO_ONTOLOGY_ADMIN_PASSWORD" in result.stderr
    assert not (local_project / ".env").exists()


def test_init_discards_staged_env_when_publish_fails(
    local_project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_link(source: str, destination: Path) -> None:
        assert not destination.exists()
        settings = _read_auth_settings(Path(source))
        assert len(settings) == 2 and all(settings.values())
        raise OSError("publication failed")

    monkeypatch.chdir(local_project)
    monkeypatch.setattr(init_env.os, "link", fail_link)

    with pytest.raises(OSError, match="publication failed"):
        init_env.main()

    assert [entry.name for entry in local_project.iterdir()] == [".env.example"]
