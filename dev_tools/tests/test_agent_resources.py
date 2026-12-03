# SPDX-License-Identifier: Apache-2.0
"""Keep the independently deployable frontend's public agent resources in sync."""

from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
RESOURCES = ROOT / "frontend/public/agent-resources"


def test_gateway_spec_matches_public_contract() -> None:
    name = "auto-ontology-api.json"
    assert (RESOURCES / name).read_bytes() == (
        ROOT / "docs/openapi" / name
    ).read_bytes()


def test_skill_packages_contain_exact_source_files() -> None:
    skills = sorted((ROOT / "skills").glob("nvidia-ontology-*"))
    assert skills
    assert {archive.stem for archive in RESOURCES.glob("*.zip")} == {
        skill.name for skill in skills
    }
    for skill in skills:
        expected = {
            f"{skill.name}/{path.relative_to(skill).as_posix()}": path.read_bytes()
            for path in skill.rglob("*")
            if path.is_file()
        }
        with ZipFile(RESOURCES / f"{skill.name}.zip") as archive:
            members = archive.infolist()
            assert len(members) == len({member.filename for member in members})
            assert {
                member.filename: archive.read(member) for member in members
            } == expected
