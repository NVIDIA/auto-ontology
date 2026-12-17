# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import shutil
from pathlib import Path, PurePosixPath, PureWindowsPath

import pytest

from auto_ontology.unstructured import sources
from auto_ontology.unstructured.tests.conftest import git_cmd, init_repo


def test_python_regions_and_document_long_line_are_addressable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sources, "_MAX_CHARS", 75)
    code = tmp_path / "sales.py"
    code.write_bytes(
        b"from __future__ import annotations\r\n\r\n"
        b"class Subscription:\r\n"
        b"    @staticmethod\r\n"
        b"    def qualifies():\r\n"
        b"        return True\r\n"
        b"\r\nprint('must not run')\r\n"
    )
    doc = tmp_path / "manual.md"
    doc.write_text("é" * 170, encoding="utf-8")

    passages = sources.read_passages(tmp_path, [code, doc, code])
    manual = [p for p in passages if p.reference.kind == "document"]
    assert "".join(p.text for p in manual) == "é" * 170
    assert [p.reference.locator for p in manual] == [
        "L1-L1@0:75",
        "L1-L1@75:150",
        "L1-L1@150:170",
    ]
    sales = [p for p in passages if p.reference.source_id == "sales.py"]
    assert "".join(p.text for p in sales) == code.read_text().replace("\r\n", "\n")
    assert {p.language for p in sales} == {"python"}
    method = next(p for p in sales if "Subscription.qualifies" in p.symbols)
    assert "    @staticmethod\n    def qualifies():\n" in method.text
    assert method.reference.kind == "code" and method.reference.revision
    code.write_text("def qualifies():\n    return False\n", encoding="utf-8")
    updated = sources.read_passages(tmp_path, [code])[0]
    assert updated.reference.revision != method.reference.revision

    # Indented function within visible budget stays whole rather than splitting mid-body.
    monkeypatch.setattr(sources, "_MAX_CHARS", 300)
    body = "".join(f"{' ' * 12}x{i} = {i}\n" for i in range(24))
    deep = tmp_path / "deep.py"
    deep.write_text(f"class A:\n    def f(self):\n{body}        return 1\n", "utf-8")
    deep_p = sources.read_passages(tmp_path, [deep])
    assert len(deep.read_text()) > 300 and len(deep_p) == 1
    assert deep_p[0].text.rstrip().endswith("return 1")
    assert not any(n.startswith("A.f.") for n in deep_p[0].symbols)


def test_a_code_function_named_frontmatter_still_splits_when_oversized(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sources, "_MAX_CHARS", 100)
    code = tmp_path / "loader.py"
    code.write_text(f"def frontmatter():\n    # {'x' * 1000}\n    return 1\n", "utf-8")
    passages = sources.read_passages(tmp_path, [code])
    assert "".join(p.text for p in passages) == code.read_text()
    assert max(len(p.text) for p in passages) <= 2 * sources._MAX_CHARS


def test_markdown_frontmatter_sections_and_fence_edge_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sources, "_MAX_CHARS", 120)
    note_text = (
        "---\ntitle: Annual Contract Value\nowner: Finance\n---\n"
        "# Annual Contract Value\n\nACV is the yearly value of a contract.\n\n"
        "```python\n# Not a heading\n```\n\n## Exclusions\n\nSetup fees excluded.\n"
    )
    note = tmp_path / "acv.md"
    note.write_text(note_text, encoding="utf-8")
    passages = sources.read_passages(tmp_path, [note])
    assert "".join(p.text for p in passages) == note_text
    assert passages[0].section == sources.FRONTMATTER
    assert passages[0].text.startswith("---\n") and passages[0].text.endswith("---\n")
    assert [p.section for p in passages[1:]] == [
        "Annual Contract Value",
        "Annual Contract Value > Exclusions",
    ]
    assert passages[2].text.startswith("## Exclusions")
    assert all(p.symbol is None for p in passages)
    assert "acv.md § Annual Contract Value > Exclusions" in passages[2].retrieval_text

    edge = tmp_path / "edge.md"
    edge.write_text(
        "---  \n# owner comment\ntitle: Edge\n---\n"
        "# C#\n\n```python\n# hidden\n```python\n# still hidden\n```\n\n## Real\n\ntext\n",
        encoding="utf-8",
    )
    ep = sources.read_passages(tmp_path, [edge])
    assert ep[0].section == sources.FRONTMATTER
    assert sources.frontmatter(ep[0].text)[0] == {"title": "Edge"}
    assert sources.sections_in(ep[1]) == ["C#", "C# > Real"]


def test_tracked_sources_selects_present_and_filters_leniently(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    init_repo(
        root,
        {
            "docs/policy.md": "Policy.",
            "docs/terms.TXT": "Terms.",
            "docs/broken.py": "def broken(:\n    pass\n",
            "docs/big.md": "x" * 50,
            "deleted.py": "x = 1\n",
            "vendor/lib.py": "x = 1\n",
        },
    )
    (root / "docs" / "latin1.txt").write_bytes(b"caf\xe9")
    (root / "docs" / "link.md").symlink_to(root / "docs" / "policy.md")
    git_cmd(root, "add", ".")
    (root / "deleted.py").unlink()
    (root / "scratch.md").write_text("untracked", encoding="utf-8")

    warnings: list[str] = []
    paths = sources.tracked_sources(
        root, include=["docs/*"], exclude=["*/lib.py"], max_bytes=40, warnings=warnings
    )
    assert {p.name for p in paths} == {
        "policy.md",
        "terms.TXT",
        "latin1.txt",
        "broken.py",
    }
    passages = sources.read_passages(root, paths, warnings=warnings)
    expected_ids = {"docs/policy.md", "docs/terms.TXT", "docs/broken.py"}
    assert {p.reference.source_id for p in passages} == expected_ids
    assert [w.split(":")[0] for w in warnings] == [
        "Skipped docs/big.md",
        "Skipped docs/latin1.txt",
    ]
    with pytest.raises(ValueError, match="Could not decode"):
        sources.read_passages(root, [root / "docs" / "latin1.txt"])


def test_default_excludes_skip_caches_and_minified_bundles(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    rels = (
        "__pycache__/x.py app.min.js app.pack.js dist/app.pack.js app.bundle.js "
        "web/dist/app.bundle.js lib-min.js vendor/lib-min.js keep.py src/app.js"
    ).split()
    init_repo(root, dict.fromkeys(rels, "var x = 1;\n"))
    kept = {p.relative_to(root).as_posix() for p in sources.tracked_sources(root)}
    assert kept == {"keep.py", "src/app.js"}


def test_tracked_sources_skips_asset_and_data_grammars_by_default(
    tmp_path: Path,
) -> None:
    root = tmp_path / "repo"
    keep = {
        "app.py": "x = 1\n",
        "config.yaml": "k: v\n",
        "pyproject.toml": "[project]\nname = 'x'\n",
        "schema.sql": "CREATE TABLE t (id INT);\n",
        "Dockerfile": "FROM python:3.12\n",
        "Makefile": "all:\n\techo hi\n",
    }
    skip_names = (
        "a.json b.json style.css index.html rows.csv .env .gitignore pom.xml custom.mylock"
    ).split()
    init_repo(root, {**keep, **dict.fromkeys(skip_names, "{}\n")})
    warnings: list[str] = []
    selected = sources.tracked_sources(
        root, warnings=warnings, languages={".mylock": "mylock"}
    )
    assert {p.name for p in selected} == set(keep)
    assert [w for w in warnings if " json " in w] == [
        "Skipped 2 json files by default (use --include to index them)."
    ]
    assert any(" mylock " in w for w in warnings)
    included = sources.tracked_sources(root, include=["*.json", "style.css"])
    assert {p.name for p in included} == {"a.json", "b.json", "style.css"}
    assert len(sources.read_passages(root, [root / "a.json"])) == 1


def test_chunker_signature_and_language_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = sources.chunker_signature()
    monkeypatch.setattr(sources, "DEFAULT_EXCLUDES", ("*.custom",))
    assert sources.chunker_signature() == base
    assert sources.chunker_signature({".proj": "xml"}) != base
    a, b = (
        {".proj": "xml", "Jenkinsfile": "groovy"},
        {"Jenkinsfile": "groovy", ".proj": "xml"},
    )
    assert sources.chunker_signature(a) == sources.chunker_signature(b)
    monkeypatch.setattr(sources, "_MAX_CHARS", sources._MAX_CHARS + 100)
    assert sources.chunker_signature() != base
    parsed = sources.parse_language_overrides(
        [".PROJ=xml", "Jenkinsfile=groovy", ".c=c_sharp"]
    )
    assert parsed == {".proj": "xml", "Jenkinsfile": "groovy", ".c": "c_sharp"}


@pytest.mark.parametrize(
    "bad", ["xml", "=xml", ".proj=", ".=xml", "a/b.proj=xml", ".proj=a=b", ".proj=a b"]
)
def test_parse_language_overrides_rejects_invalid_specs(bad: str) -> None:
    with pytest.raises(ValueError, match="Invalid --language"):
        sources.parse_language_overrides([bad])


def test_a_language_override_wins_over_the_text_default(tmp_path: Path) -> None:
    (tmp_path / "rules.txt").write_text("def qualifies(days):\n    return days <= 90\n")
    overrides = sources.parse_language_overrides([".txt=python"])
    [p] = sources.read_passages(tmp_path, [tmp_path / "rules.txt"], languages=overrides)
    assert p.language == "python" and "qualifies" in p.symbols

    [plain] = sources.read_passages(tmp_path, [tmp_path / "rules.txt"])
    assert plain.language is None and plain.symbols == []


def test_tracked_sources_ignore_a_directory_replaced_by_a_symlink(
    tmp_path: Path,
) -> None:
    root = tmp_path / "repo"
    init_repo(root, {"docs/policy.md": "Policy.", "secrets/policy.md": "Secret."})
    shutil.rmtree(root / "docs")
    (root / "docs").symlink_to(root / "secrets")  # docs/policy.md -> secret text

    paths = sources.tracked_sources(root, exclude=["secrets/*"])
    assert paths == []


def test_inside_root_compares_names_exactly_even_on_windows() -> None:
    root = PureWindowsPath(r"C:\corpus\docs")
    # Windows path equality ignores case; a case-sensitive directory does not.
    assert PureWindowsPath(r"C:\corpus\Docs\a.md").is_relative_to(root)
    assert not sources.inside_root(PureWindowsPath(r"C:\corpus\Docs\a.md"), root)
    assert sources.inside_root(PureWindowsPath(r"C:\corpus\docs\a.md"), root)
    assert sources.inside_root(root, root)
    posix = PurePosixPath("/corpus")
    assert not sources.inside_root(PurePosixPath("/corpus-other/a.md"), posix)
    assert not sources.inside_root(PurePosixPath("/a.md"), posix)
