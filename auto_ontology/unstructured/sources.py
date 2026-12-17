# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read explicitly selected files into revisioned, line-addressable passages."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import subprocess
import tokenize
from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from fnmatch import fnmatchcase
from importlib import metadata
from pathlib import Path, PurePath

import yaml
from pydantic import BaseModel, Field

from auto_ontology.retrieval.evidence import Reference
from auto_ontology.unstructured.code import code_regions, language_for

# Bump when chunk boundaries or passage symbols change for the same input.
CHUNKER_VERSION = 5
_MAX_CHARS = 3000
MAX_FILE_BYTES = 1_000_000
MARKDOWN_SUFFIXES = {".md", ".markdown"}
_DOCUMENT_SUFFIXES = {".txt", *MARKDOWN_SUFFIXES}
_GRAMMAR_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
# Never indexed from a repository: dependencies, caches, and generated files,
# as in CodeCopilot's indexer. Matched like --exclude.
DEFAULT_EXCLUDES = tuple(
    ".git/* */.git/* node_modules/* */node_modules/* __pycache__/* */__pycache__/* "
    "*.min.js *.pack.js *.bundle.js *-min.js *.min.css *.lock *.log *.map "
    "package-lock.json */package-lock.json pnpm-lock.yaml */pnpm-lock.yaml".split()
)
# Asset, config, and tabular grammars skipped by default unless --include matches.
_DEFAULT_SKIPPED_LANGUAGES = frozenset(
    "css scss less html svg xml json jsonc csv tsv dotenv gitignore "
    "gitattributes editorconfig ini properties diff ssh_config".split()
)
_HEADING = re.compile(r"[ ]{0,3}(#{1,6})[ \t]+(.*?)(?:[ \t]+#+)?[ \t]*")
# CommonMark: backtick fence info strings cannot contain backticks.
_FENCE = re.compile(r"[ ]{0,3}(?:(`{3,})([^`\n]*)|(~{3,})([^\n]*))")
_FRONTMATTER_START = re.compile(r"---[ \t]*\n")
_FRONTMATTER_END = re.compile(r"^(?:---|\.\.\.)[ \t]*$", re.MULTILINE)
FRONTMATTER = "frontmatter"
# Bump when Passage.retrieval_text changes, so drafts re-embed their passages.
RETRIEVAL_TEXT_VERSION = 2


class Passage(BaseModel):
    reference: Reference
    text: str
    symbol: str | None = None
    section: str | None = None
    # Full heading paths covered by a Markdown passage, starting at its start.
    sections: list[str] = Field(default_factory=list)
    # Every definition in a code passage, qualified by its enclosing ones.
    symbols: list[str] = Field(default_factory=list)
    language: str | None = None

    @property
    def retrieval_text(self) -> str:
        label = self.reference.source_id
        # Every name a code passage defines, as CodeCopilot's chunk expansion
        # does, so keyword and vector search see constants beside a class.
        names = list(
            dict.fromkeys([*([self.symbol] if self.symbol else []), *self.symbols])
        )
        if names:
            label += f" ({', '.join(names[:16])})"
        if self.section:
            label += f" § {self.section}"
        return f"{label}\n{self.text}"


def inside_root(path: PurePath, root: PurePath) -> bool:
    """Whether resolved *path* is *root* or below it, comparing names exactly.

    Windows path comparison ignores case, but a directory there can be case
    sensitive, so ``Docs`` and ``docs`` may be different directories.
    """
    return path.parts[: len(root.parts)] == root.parts


def _code_budget() -> int:
    # Budgeted in visible characters, leaving room for indentation.
    return _MAX_CHARS * 2 // 3


def _package_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "unknown"


def chunker_signature(languages: Mapping[str, str] | None = None) -> str:
    """Digest of chunker settings, parser versions, and language overrides."""
    payload = [
        CHUNKER_VERSION,
        _MAX_CHARS,
        _code_budget(),
        _package_version("tree-sitter"),
        _package_version("tree-sitter-language-pack"),
        sorted((languages or {}).items()),
    ]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def parse_language_overrides(specs: Sequence[str]) -> dict[str, str]:
    """Parse ``EXT=LANG`` or ``NAME=LANG`` CLI overrides into a lookup mapping."""
    overrides: dict[str, str] = {}
    for spec in specs:
        key, sep, value = spec.partition("=")
        key, language = key.strip(), value.strip()
        if (
            not sep
            or not key
            or key == "."
            or "/" in key
            or "\\" in key
            or not _GRAMMAR_NAME.fullmatch(language)
        ):
            raise ValueError(
                f"Invalid --language value {spec!r}: expected EXT=LANG or NAME=LANG "
                "(for example .proj=xml or Jenkinsfile=groovy)."
            )
        overrides[key.lower() if key.startswith(".") else key] = language
    return overrides


def source_language(
    path: Path | str, overrides: Mapping[str, str] | None = None
) -> str | None:
    """The tree-sitter grammar for a code file; None for a document or unknown file."""
    p = Path(path)
    if overrides:
        for key in (p.name, p.suffix.lower()):
            if key in overrides:
                return overrides[key]
    return language_for(str(path))


def is_source(path: Path | str, overrides: Mapping[str, str] | None = None) -> bool:
    """Whether a file is a supported document or code file."""
    return (
        Path(path).suffix.lower() in _DOCUMENT_SUFFIXES
        or source_language(path, overrides) is not None
    )


def frontmatter(text: str) -> tuple[dict[str, object], int]:
    """Parse leading YAML frontmatter, returning it and the offset where it ends."""
    start = _FRONTMATTER_START.match(text)
    end = _FRONTMATTER_END.search(text, start.end()) if start else None
    if start is None or end is None:
        return {}, 0
    try:
        data = yaml.safe_load(text[start.end() : end.start()])
    except yaml.YAMLError:
        return {}, 0
    if not isinstance(data, dict):
        return {}, 0
    return {str(k): v for k, v in data.items()}, min(end.end() + 1, len(text))


def _line_starts(text: str) -> list[int]:
    return [0, *(match.end() for match in re.finditer("\n", text))]


def _markdown_structure(
    text: str, line_starts: list[int] | None = None, body: int = 0
) -> tuple[list[tuple[int, str]], list[tuple[int, int]]]:
    """List ATX heading paths and fenced-code spans after *body* in one pass."""
    starts = _line_starts(text) if line_starts is None else line_starts
    headings: list[tuple[int, str]] = []
    fences: list[tuple[int, int]] = []
    path: list[tuple[int, str]] = []
    fence: str | None = None
    fence_start = 0
    for line_start, line_end in zip(starts, [*starts[1:], len(text)], strict=True):
        if line_start < body:
            continue
        line = text[line_start:line_end].rstrip("\n")
        marker = _FENCE.fullmatch(line)
        if marker:
            token = marker.group(1) or marker.group(3)
            rest = marker.group(2) if marker.group(1) else marker.group(4)
            if fence is None:
                fence, fence_start = token, line_start
                continue
            # Only a bare fence of the same character, at least as long, closes.
            if token[0] == fence[0] and len(token) >= len(fence) and not rest.strip():
                fences.append((fence_start, line_end))
                fence = None
                continue
        heading = None if fence else _HEADING.fullmatch(line)
        if heading and heading.group(2):
            level = len(heading.group(1))
            while path and path[-1][0] >= level:
                path.pop()
            path.append((level, heading.group(2)))
            headings.append((line_start, " > ".join(title for _, title in path)))
    if fence is not None:
        fences.append((fence_start, len(text)))
    return headings, fences


def sections_in(passage: Passage) -> list[str]:
    """Heading paths a passage covers: where it starts, then each heading inside."""
    if "sections" in passage.model_fields_set:
        return list(passage.sections)
    inside = [path for _, path in _markdown_structure(passage.text)[0]]
    return list(
        dict.fromkeys([*([passage.section] if passage.section else []), *inside])
    )


def _chunks(text: str, start: int, stop: int, breaks: list[int]) -> Iterator[int]:
    """Yield chunk ends, cutting at a preferred break and otherwise at a newline."""
    while start < stop:
        end = stop
        if stop - start > _MAX_CHARS:
            limit = start + _MAX_CHARS
            index = bisect_right(breaks, limit) - 1
            if index >= 0 and breaks[index] > start + _MAX_CHARS // 4:
                end = breaks[index]
            else:
                newline = text.rfind("\n", start, limit)
                end = newline + 1 if newline >= start else limit
        yield end
        start = end


def _decode(raw: bytes, suffix: str) -> str:
    encoding = (
        tokenize.detect_encoding(io.BytesIO(raw).readline)[0]
        if suffix == ".py"
        else "utf-8-sig"
    )
    return raw.decode(encoding).replace("\r\n", "\n").replace("\r", "\n")


def read_passages(
    root: Path,
    paths: list[Path],
    *,
    warnings: list[str] | None = None,
    languages: Mapping[str, str] | None = None,
) -> list[Passage]:
    """Chunk documents and source code without importing or running any of it."""
    root = root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"Corpus root must be a directory: {root}")
    passages: list[Passage] = []
    for path in sorted({p.resolve(strict=True) for p in paths}):
        if not inside_root(path, root):
            raise ValueError(f"Source must be inside the corpus root: {path}")
        source_id = path.relative_to(root).as_posix()
        if not path.is_file():
            raise ValueError(f"Source must be a regular file: {source_id}")
        suffix = path.suffix.lower()
        markdown = suffix in MARKDOWN_SUFFIXES
        overridden = bool(languages) and (path.name in languages or suffix in languages)
        # An explicit --language override wins over the document default.
        language = (
            None
            if suffix in _DOCUMENT_SUFFIXES and not overridden
            else source_language(source_id, languages)
        )
        if suffix not in _DOCUMENT_SUFFIXES and language is None:
            raise ValueError(f"Unsupported source type: {source_id}")
        raw = path.read_bytes()
        revision = hashlib.sha256(raw).hexdigest()
        try:
            text = _decode(raw, suffix)
        except (SyntaxError, UnicodeDecodeError, LookupError) as exc:
            if warnings is None:
                raise ValueError(f"Could not decode {source_id}: {exc}") from exc
            warnings.append(f"Skipped {source_id}: it is not valid text ({exc}).")
            continue
        line_starts = _line_starts(text)
        regions: list[tuple[int, int, str | None, tuple[str, ...]]] = [
            (0, len(text), None, ())
        ]
        breaks: list[int] = []
        headings: list[tuple[int, str]] = []
        if language:
            try:
                regions = [
                    (r.start, r.end, r.symbol, r.symbols)
                    for r in code_regions(text, language, _code_budget())
                ]
            except Exception as exc:  # noqa: BLE001 - any grammar failure
                if warnings is None:
                    raise ValueError(
                        f"Could not parse {source_id} as {language}: {exc}"
                    ) from exc
                warnings.append(
                    f"Chunked {source_id} by lines: the {language} grammar "
                    f"is unavailable ({type(exc).__name__}: {exc})."
                )
        elif markdown:
            body = frontmatter(text)[1]
            regions = ([(0, body, FRONTMATTER, ())] if body else []) + [
                (body, len(text), None, ())
            ]
            headings, _ = _markdown_structure(text, line_starts, body)
            breaks = [offset for offset, _ in headings]

        for start, stop, label, symbols in regions:
            # Frontmatter and AST regions (except oversized leaves) stay whole.
            # A code symbol may also be named "frontmatter", hence `markdown`.
            whole = (markdown and label == FRONTMATTER) or (
                language is not None and stop - start <= 2 * _MAX_CHARS
            )
            for end in [stop] if whole else _chunks(text, start, stop, breaks):
                if (excerpt := text[start:end]).strip():
                    first = bisect_right(line_starts, start)
                    last = bisect_right(line_starts, end - 1)
                    section = label if markdown else None
                    if section is None and headings:
                        idx = bisect_right(breaks, start) - 1
                        section = headings[idx][1] if idx >= 0 else None
                    covered = (
                        []
                        if not markdown
                        else [FRONTMATTER]
                        if label == FRONTMATTER
                        else list(
                            dict.fromkeys(
                                [
                                    *([section] if section else []),
                                    *(
                                        headings[i][1]
                                        for i in range(
                                            bisect_left(breaks, start),
                                            bisect_left(breaks, end),
                                        )
                                    ),
                                ]
                            )
                        )
                    )
                    passages.append(
                        Passage(
                            reference=Reference(
                                "code" if language else "document",
                                source_id,
                                f"L{first}-L{last}@{start}:{end}",
                                revision,
                            ),
                            text=excerpt,
                            symbol=None if markdown else label,
                            section=section,
                            sections=covered,
                            symbols=list(symbols),
                            language=language,
                        )
                    )
                start = end
    return passages


def _git(root: Path, *args: str, error: str) -> bytes:
    try:
        return subprocess.run(
            ["git", "-C", str(root), *args], check=True, capture_output=True
        ).stdout
    except subprocess.CalledProcessError as exc:
        detail = exc.stderr.decode(errors="replace").strip()
        raise ValueError(f"{error}: {detail}") from exc


def tracked_sources(
    root: Path,
    *,
    include: Sequence[str] = (),
    exclude: Sequence[str] = (),
    max_bytes: int = MAX_FILE_BYTES,
    warnings: list[str] | None = None,
    languages: Mapping[str, str] | None = None,
) -> list[Path]:
    """Select supported Git-tracked files still present in the working tree."""
    exclude = (*DEFAULT_EXCLUDES, *exclude)
    stdout = _git(root, "ls-files", "-z", error="Could not list Git-tracked sources")
    resolved_root = root.resolve()
    selected: list[Path] = []
    skipped_by_language: Counter[str] = Counter()
    for name in stdout.split(b"\0"):
        relative = os.fsdecode(name)
        path = root / relative
        if (
            not name
            or not is_source(relative, languages)
            or path.is_symlink()
            or not path.is_file()
            # A symlinked parent directory would let a name that passed the
            # filters below read a different file than the one Git tracks.
            # Parts compare exactly, where Windows path equality ignores case.
            or path.resolve().parts != (resolved_root / relative).parts
            or (include and not any(fnmatchcase(relative, p) for p in include))
            or any(fnmatchcase(relative, pattern) for pattern in exclude)
        ):
            continue
        if not include and Path(relative).suffix.lower() not in _DOCUMENT_SUFFIXES:
            language = source_language(relative, languages)
            if language and (
                language in _DEFAULT_SKIPPED_LANGUAGES or language.endswith("lock")
            ):
                skipped_by_language[language] += 1
                continue
        if path.stat().st_size > max_bytes:
            if warnings is not None:
                warnings.append(f"Skipped {relative}: larger than {max_bytes} bytes.")
            continue
        selected.append(path)
    if warnings is not None:
        for language, count in sorted(skipped_by_language.items()):
            noun = "file" if count == 1 else "files"
            warnings.append(
                f"Skipped {count} {language} {noun} by default "
                "(use --include to index them)."
            )
    return selected


def git_revision(root: Path) -> str | None:
    """Return the HEAD commit hash of *root*, or None when HEAD cannot be resolved."""
    result = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True
    )
    return result.stdout.strip() or None if result.returncode == 0 else None


def changed_files(root: Path, since_revision: str) -> set[str]:
    """Return tracked paths relative to *root* changed since *since_revision*."""
    if not since_revision or since_revision.startswith("-"):
        raise ValueError(f"Invalid Git revision: {since_revision!r}")
    stdout = _git(
        root,
        "diff",
        "--name-only",
        "--relative",
        "-z",
        since_revision,
        "--",
        error=f"Could not diff Git changes since {since_revision}",
    )
    return {os.fsdecode(name) for name in stdout.split(b"\0") if name}
