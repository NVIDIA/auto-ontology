# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from unittest.mock import Mock

import httpx
import openai
import pytest
import tree_sitter_language_pack

from auto_ontology.unstructured import extraction, ontology, retrieval, sources
from auto_ontology.unstructured.tests.conftest import (
    empty_extraction,
    git_cmd,
    git_commit,
    init_repo,
    patch_embed,
)

Run = Callable[[list[str]], int]


def _args(root: Path, out: Path, *extra: str) -> list[str]:
    return ["build", "--root", str(root), "--output", str(out), *extra]


def _inc(repo: Path, out: Path, *extra: str) -> list[str]:
    return _args(repo, out, "--git-tracked", "--incremental", *extra)


def _load(path: Path) -> ontology.Draft:
    return ontology.Draft.model_validate_json(path.read_bytes())


def _spy_reads(mp: pytest.MonkeyPatch, root: Path) -> list[str]:
    recorded: list[str] = []
    real, resolved = sources.read_passages, root.resolve(strict=True)

    def wrap(root_: Path, paths: list[Path], **kw: object) -> list[sources.Passage]:
        rel = [p.resolve(strict=True).relative_to(resolved).as_posix() for p in paths]
        recorded.extend(rel)
        return real(root_, paths, **kw)  # type: ignore[arg-type]

    mp.setattr(sources, "read_passages", wrap)
    return recorded


def test_incremental_skips_unchanged_and_tracks_changes(
    tmp_path: Path,
    models: tuple[Mock, Mock],
    _run: Run,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    invoke, embed = models
    repo, out = tmp_path / "repo", tmp_path / "draft.json"
    rev1, base = init_repo(repo), _inc(repo, out)

    assert _run(base) == 0
    err = capsys.readouterr().err
    assert "Files: read 4, reused 0" in err
    assert "Languages: python=2, markdown=1, text=1" in err
    draft = _load(out)
    assert draft.source_revision == rev1
    assert draft.chunker_signature == sources.chunker_signature()

    invoke.reset_mock()
    embed.reset_mock()
    reads = _spy_reads(monkeypatch, repo)
    for extra in (["--dry-run"], []):
        assert _run([*base, *extra]) == 0
        err = capsys.readouterr().err
        assert reads == []
        assert f"Files: read 0, reused 4 unchanged since {rev1[:7]}" in err
        assert "Languages: python=2, markdown=1, text=1" in err
        invoke.assert_not_called()
        embed.assert_not_called()

    (repo / "rules.py").write_text(
        "def qualifies(d: int) -> bool:\n    return d <= 60\n"
    )
    rev2 = git_commit(repo, "edit rules")
    assert _run(base) == 0
    err = capsys.readouterr().err
    assert reads == ["rules.py"]
    assert f"Files: read 1, reused 3 unchanged since {rev1[:7]}" in err
    assert _load(out).source_revision == rev2

    reads.clear()
    (repo / "policy.md").write_text("# Renewal Policy\n\nRenew every 60 days.\n")
    assert _run(base) == 0
    err = capsys.readouterr().err
    assert reads == ["policy.md"]
    assert f"Files: read 1, reused 3 unchanged since {rev2[:7]}" in err

    (repo / "notes.txt").unlink()
    rev3 = git_commit(repo, "delete notes and commit policy edit")
    (repo / "added.py").write_text("def discount(r: float) -> float:\n    return r\n")
    git_cmd(repo, "add", "added.py")
    (repo / "billing.py").write_text(
        "def invoice_total(a: int) -> int:\n    return a * 2\n"
    )
    reads.clear()
    assert _run(base) == 0
    capsys.readouterr()
    assert sorted(reads) == ["added.py", "billing.py", "policy.md"]
    inc = _load(out)
    assert inc.source_revision == rev3
    assert "notes.txt" not in {p.reference.source_id for p in inc.passages}

    full = tmp_path / "full.json"
    assert _run(_args(repo, full, "--git-tracked")) == 0
    assert inc.passages == _load(full).passages


@pytest.mark.parametrize(
    ("trigger", "expected_warning"),
    [
        ("unknown_revision", "0000000"),
        ("chunker_version", "Chunker configuration changed"),
        ("no_checkpoint", "no source revision checkpoint"),
    ],
)
def test_incremental_falls_back_to_full_read_with_warning(
    tmp_path: Path,
    models: tuple[Mock, Mock],
    _run: Run,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    trigger: str,
    expected_warning: str,
) -> None:
    invoke, embed = models
    repo, out = tmp_path / "repo", tmp_path / "draft.json"
    rev1, base = init_repo(repo), _inc(repo, out)
    assert _run(base) == 0
    capsys.readouterr()

    payload = json.loads(out.read_text(encoding="utf-8"))
    if trigger == "unknown_revision":
        payload["source_revision"] = "0" * 40
        out.write_text(json.dumps(payload), encoding="utf-8")
    elif trigger == "no_checkpoint":
        payload.pop("source_revision")
        payload.pop("chunker_signature")
        out.write_text(json.dumps(payload), encoding="utf-8")
        loaded = _load(out)
        assert loaded.source_revision is None and loaded.chunker_signature is None
    else:
        monkeypatch.setattr(sources, "CHUNKER_VERSION", sources.CHUNKER_VERSION + 1)

    invoke.reset_mock()
    embed.reset_mock()
    reads = _spy_reads(monkeypatch, repo)
    assert _run(base) == 0
    err = capsys.readouterr().err
    assert "warning:" in err and expected_warning in err
    assert sorted(reads) == ["billing.py", "notes.txt", "policy.md", "rules.py"]
    invoke.assert_not_called()
    embed.assert_not_called()
    updated = _load(out)
    assert updated.source_revision == rev1
    assert updated.chunker_signature == sources.chunker_signature()


def test_explicit_source_and_language_flag_with_incremental(
    tmp_path: Path,
    models: tuple[Mock, Mock],
    _run: Run,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo, out = tmp_path / "repo", tmp_path / "draft.json"
    init_repo(repo)
    (repo / "Rulefile").write_text("def custom_rule() -> int:\n    return 7\n")
    git_commit(repo, "add custom filename")
    extra = repo / "untracked.md"
    extra.write_text("Untracked document.\n")
    argv = _inc(repo, out, "--language", "Rulefile=python", str(extra))

    assert _run(argv) == 0
    assert "python=3" in capsys.readouterr().err
    rule = next(p for p in _load(out).passages if p.reference.source_id == "Rulefile")
    assert rule.language == "python" and "custom_rule" in rule.symbols

    reads = _spy_reads(monkeypatch, repo)
    assert _run(argv) == 0
    capsys.readouterr()
    assert reads == ["untracked.md"]

    reads.clear()
    assert _run(_inc(repo, out)) == 0
    err = capsys.readouterr().err
    assert "warning:" in err and "Chunker configuration changed" in err
    assert sorted(reads) == ["billing.py", "notes.txt", "policy.md", "rules.py"]


def test_grammars_command_downloads_explicit_and_detected(
    tmp_path: Path,
    _run: Run,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pack = Mock(cache_dir=Mock(return_value="/tmp/fake-cache"))
    pack_cls = Mock(default=Mock(return_value=pack))
    monkeypatch.setattr(tree_sitter_language_pack, "Pack", pack_cls)

    assert _run(["grammars", "rust", "python", "rust"]) == 0
    cap = capsys.readouterr()
    pack.download.assert_called_once_with(["python", "rust"])
    assert cap.out.strip() == "/tmp/fake-cache" and "python, rust" in cap.err

    pack.download.reset_mock()
    repo = tmp_path / "repo"
    init_repo(repo)
    (repo / "main.go").write_text("package main\nfunc main() {}\n")
    (repo / "Jenkinsfile").write_text("pipeline {}\n")
    git_commit(repo, "add go and jenkinsfile")
    cmd = ["grammars", "--all-detected", str(repo), "--language", "Jenkinsfile=groovy"]
    assert _run(cmd) == 0
    assert capsys.readouterr().out.strip() == "/tmp/fake-cache"
    pack.download.assert_called_once_with(["go", "groovy", "python"])
    assert _run(["grammars"]) == 1
    assert _run(["grammars", "python", "--all-detected", str(repo)]) == 1


def test_failed_extraction_embedding_and_invalid_inputs(
    tmp_path: Path,
    compiled: tuple[ontology.Draft, Mock],
    _run: Run,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    previous, embed = compiled
    out, src = tmp_path / "draft.json", tmp_path / "new.md"
    content = previous.model_dump_json()
    out.write_text(content, encoding="utf-8")
    src.write_text("Changed source.", encoding="utf-8")
    argv = _args(tmp_path, out, "--incremental", "--workers", "1", str(src))

    empty = Mock(return_value=empty_extraction())
    monkeypatch.setattr(extraction, "invoke_with_structured_output", empty)
    embed.side_effect = None
    embed.return_value = [None]
    assert _run(argv) == 1 and out.read_text(encoding="utf-8") == content

    embed.return_value = [[1, 0]]
    invoke = Mock(return_value=None)
    monkeypatch.setattr(extraction, "invoke_with_structured_output", invoke)
    assert _run(argv) == 2
    draft = _load(out)
    assert [r.source_id for r in draft.unextracted] == ["new.md"]
    assert draft.passages[0].vector == [1, 0]

    invoke.return_value = empty_extraction()
    embed.reset_mock()
    assert _run(argv) == 0
    invoke.assert_called()
    embed.assert_not_called()
    assert not _load(out).unextracted

    saved = out.read_text(encoding="utf-8")
    repo = tmp_path / "repo"
    init_repo(repo, {"a.md": "Text."})
    assert _run(_inc(repo, out, "--include", "doc/*")) == 1
    assert "No nonempty sources" in capsys.readouterr().err
    assert out.read_text(encoding="utf-8") == saved
    assert _run(_inc(repo, tmp_path / "missing" / "draft.json")) == 1


def test_cli_catches_openai_and_httpx_errors_cleanly(
    tmp_path: Path,
    models: tuple[Mock, Mock],
    _run: Run,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    doc, out = tmp_path / "a.md", tmp_path / "draft.json"
    doc.write_text("Active customer rule.\n")
    argv = _args(tmp_path, out, str(doc))

    err_mock = Mock(side_effect=openai.OpenAIError("auth failed\ncheck key"))
    patch_embed(monkeypatch, err_mock)
    assert _run(argv) == 1
    err = capsys.readouterr().err
    assert err.splitlines()[-1] == "auth failed check key" and "Traceback" not in err

    ok_mock = Mock(side_effect=lambda ts, *_: [[1.0, 0.0]] * len(ts))
    patch_embed(monkeypatch, ok_mock)
    assert _run(argv) == 0
    capsys.readouterr()
    conn_err = Mock(side_effect=httpx.ConnectError("connection refused"))
    monkeypatch.setattr(retrieval, "rerank_hits", conn_err)
    assert _run(["search", str(out), "customer"]) == 1
    err = capsys.readouterr().err
    assert err.strip() == "connection refused" and len(err.splitlines()) == 1


def test_incremental_rereads_a_file_restored_after_an_uncommitted_edit(
    tmp_path: Path,
    models: tuple[Mock, Mock],
    _run: Run,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo, out = tmp_path / "repo", tmp_path / "draft.json"
    init_repo(repo)
    committed = (repo / "rules.py").read_text()
    (repo / "rules.py").write_text(
        "def qualifies(d: int) -> bool:\n    return d <= 7\n"
    )
    assert _run(_inc(repo, out)) == 0

    (repo / "rules.py").write_text(committed)  # back to HEAD: no git diff
    reads = _spy_reads(monkeypatch, repo)
    assert _run(_inc(repo, out)) == 0
    assert reads == ["rules.py"]
    rules = [p for p in _load(out).passages if p.reference.source_id == "rules.py"]
    assert rules and all("<= 90" in p.text and "<= 7" not in p.text for p in rules)
