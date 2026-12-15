# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build, search, and evaluate a local draft ontology backed by source evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

import httpx
import openai
import yaml

from auto_ontology.env import load_env

if TYPE_CHECKING:
    from auto_ontology.unstructured.sources import Passage

_MODES = ("vector", "keyword", "graph", "hybrid")


def _write_draft(output: Path, content: str) -> None:
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=output.parent, delete=False
    ) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(content)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)


def _say(message: str) -> None:
    print(message, file=sys.stderr)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m auto_ontology.unstructured", description=__doc__
    )
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="Draft terms and relationships")
    build.add_argument(
        "sources",
        nargs="*",
        type=Path,
        help="Selected Markdown, text, or source code files in any detected language",
    )
    build.add_argument("--root", type=Path, default=Path.cwd(), help="Corpus root")
    build.add_argument("--glossary", type=Path, help="Native Auto Ontology YAML export")
    build.add_argument(
        "--git-tracked",
        action="store_true",
        help="Include supported Git-tracked files under the root",
    )
    for flag, metavar, help_text in (
        (
            "--include",
            "GLOB",
            "Index only tracked paths matching a pattern (repeatable)",
        ),
        ("--exclude", "GLOB", "Skip tracked paths matching a pattern (repeatable)"),
        (
            "--language",
            "EXT=LANG",
            "Map a file suffix (e.g. .proj) or file name (e.g. Jenkinsfile) "
            "to a tree-sitter grammar (repeatable)",
        ),
    ):
        build.add_argument(
            flag, action="append", default=[], metavar=metavar, help=help_text
        )
    build.add_argument(
        "--max-file-bytes",
        type=int,
        default=1_000_000,
        help="Skip tracked files larger than this",
    )
    build.add_argument(
        "--incremental",
        action="store_true",
        help="Reuse unchanged passages from the existing output",
    )
    build.add_argument(
        "--workers", type=int, default=4, help="Concurrent extraction requests"
    )
    build.add_argument(
        "--dry-run",
        action="store_true",
        help="Report the model calls a build would make, then stop",
    )
    build.add_argument(
        "--output", type=Path, required=True, help="Draft index JSON path"
    )
    query = commands.add_parser("search", help="Retrieve source evidence")
    query.add_argument("draft", type=Path)
    query.add_argument("query")
    query.add_argument("--mode", choices=_MODES, default="hybrid")
    evaluate = commands.add_parser(
        "evaluate", help="Score retrieval modes on labeled questions"
    )
    evaluate.add_argument("draft", type=Path)
    evaluate.add_argument("cases", type=Path, help="YAML or JSON labeled questions")
    evaluate.add_argument(
        "--mode", dest="modes", action="append", choices=_MODES, help="Repeatable"
    )
    for sub in (query, evaluate):
        sub.add_argument("--limit", type=int, default=5)
        sub.add_argument("--no-rerank", action="store_true")
    grammars = commands.add_parser(
        "grammars",
        help="Download tree-sitter grammars for offline or container use",
    )
    grammars.add_argument(
        "languages",
        nargs="*",
        metavar="LANG",
        help="Grammar names to download (for example python go typescript)",
    )
    grammars.add_argument(
        "--all-detected",
        type=Path,
        metavar="ROOT",
        help="Download every grammar needed for Git-tracked files under ROOT",
    )
    grammars.add_argument(
        "--language",
        action="append",
        default=[],
        metavar="EXT=LANG",
        help="Map a file suffix or file name to a grammar for --all-detected (repeatable)",
    )
    return parser


def _passage_language(passage: Passage) -> str:
    if passage.language:
        return passage.language
    suffix = PurePosixPath(passage.reference.source_id).suffix.lower()
    return "markdown" if suffix in {".md", ".markdown"} else "text"


def _build(args: argparse.Namespace) -> int:
    from auto_ontology.server.model_interchange.schemas import AutoOntologyModelDocument
    from auto_ontology.unstructured import sources
    from auto_ontology.unstructured.extraction import compile_draft, plan_build
    from auto_ontology.unstructured.ontology import Draft

    if args.workers < 1 or args.max_file_bytes < 1:
        raise ValueError("--workers and --max-file-bytes must be positive.")
    languages = sources.parse_language_overrides(args.language)
    warnings: list[str] = []
    tracked_paths: list[Path] = []
    if args.git_tracked:
        tracked_paths = sources.tracked_sources(
            args.root,
            include=args.include,
            exclude=args.exclude,
            max_bytes=args.max_file_bytes,
            warnings=warnings,
            languages=languages,
        )
    elif args.include or args.exclude:
        raise ValueError("--include and --exclude select from --git-tracked files.")
    explicit_resolved = {p.resolve(strict=True) for p in args.sources}
    all_resolved = sorted(
        explicit_resolved | {p.resolve(strict=True) for p in tracked_paths}
    )
    inputs = set(all_resolved) | (
        {args.glossary.resolve(strict=True)} if args.glossary else set()
    )
    if args.output.resolve() in inputs:
        raise ValueError("The draft output must differ from every input file.")
    # Fail before any model call rather than after the work cannot be saved.
    if args.output.is_dir() or not args.output.parent.is_dir():
        raise ValueError(f"Cannot write the draft to {args.output}.")
    glossary = None
    if args.glossary:
        payload = yaml.safe_load(args.glossary.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or "semantic_layer" not in payload:
            raise ValueError("Expected a native Auto Ontology model YAML export.")
        glossary = AutoOntologyModelDocument.model_validate(
            payload
        ).semantic_layer.terms
    previous = (
        Draft.model_validate_json(args.output.read_bytes())
        if args.incremental and args.output.exists()
        else None
    )
    current_signature = sources.chunker_signature(languages)
    source_revision = sources.git_revision(args.root) if args.git_tracked else None

    changed: set[str] | None = None
    reused_revision: str | None = None
    if args.git_tracked and previous is not None:
        if previous.source_revision is None:
            warnings.append(
                "Previous draft has no source revision checkpoint; "
                "re-reading all files."
            )
        elif previous.chunker_signature != current_signature:
            warnings.append(
                "Chunker configuration changed since previous draft; "
                "re-reading all files."
            )
        else:
            try:
                changed = sources.changed_files(args.root, previous.source_revision)
                reused_revision = previous.source_revision
            except ValueError as exc:
                warnings.append(
                    f"Could not diff since {previous.source_revision[:7]}; "
                    f"re-reading all files ({exc})."
                )

    root = args.root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"Corpus root must be a directory: {root}")
    by_source: dict[str, list[Passage]] = defaultdict(list)
    if changed is not None and previous is not None:
        for p in previous.passages:
            by_source[p.reference.source_id].append(p)

    reused_sources: set[str] = set()
    to_read: list[Path] = []
    for path in all_resolved:
        sid = (
            path.relative_to(root).as_posix()
            if sources.inside_root(path, root)
            else None
        )
        # A git diff alone misses a file restored to HEAD after an uncommitted
        # edit was indexed, so reuse also requires the bytes the passages were
        # read from: each passage's revision is its file's SHA-256.
        if (
            changed is not None
            and path not in explicit_resolved
            and sid is not None
            and sid not in changed
            and sid in by_source
            and {p.reference.revision for p in by_source[sid]}
            == {hashlib.sha256(path.read_bytes()).hexdigest()}
        ):
            reused_sources.add(sid)
        else:
            if sid is not None:
                by_source.pop(sid, None)
            to_read.append(path)

    if to_read:
        for p in sources.read_passages(
            args.root, to_read, warnings=warnings, languages=languages
        ):
            by_source[p.reference.source_id].append(p)

    passages = [
        p
        for path in all_resolved
        for p in by_source.get(path.relative_to(root).as_posix(), ())
    ]
    for warning in warnings:
        _say(f"warning: {warning}")
    if not passages:
        # An empty selection, such as a mistyped --include, must not replace a draft.
        raise ValueError("No nonempty sources were selected.")

    since = f" unchanged since {reused_revision[:7]}" if reused_revision else ""
    _say(f"Files: read {len(to_read)}, reused {len(reused_sources)}{since}")
    counts = Counter(_passage_language(p) for p in passages)
    _say(
        "Languages: "
        + ", ".join(
            f"{k}={v}" for k, v in sorted(counts.items(), key=lambda x: (-x[1], x[0]))
        )
    )

    plan = plan_build(passages, previous)
    skipped = f", skip {plan.skipped}" if plan.skipped else ""
    _say(
        f"{plan.passages} passages: extract {plan.extract} "
        f"(reuse {plan.reuse_extraction}{skipped}), embed {plan.embed} "
        f"(reuse {plan.reuse_embedding})"
    )
    if args.dry_run:
        # The operator approves this exact selection before a live build.
        for source_id in dict.fromkeys(p.reference.source_id for p in passages):
            _say(f"  {source_id}")
        return 0
    from langchain_core.callbacks import get_usage_metadata_callback

    with get_usage_metadata_callback() as usage:
        draft = compile_draft(
            passages,
            glossary=glossary,
            previous=previous,
            workers=args.workers,
            source_revision=source_revision,
            chunker_signature=current_signature,
        )
    tok_in = sum(u.get("input_tokens", 0) for u in usage.usage_metadata.values())
    tok_out = sum(u.get("output_tokens", 0) for u in usage.usage_metadata.values())
    _say(
        f"Model usage: extraction calls={plan.extract} input_tokens={tok_in} "
        f"output_tokens={tok_out}; embedding inputs={plan.embed}"
    )
    _write_draft(args.output, draft.model_dump_json(indent=2))
    _say(
        f"Wrote {args.output}: {len(draft.terms)} terms, "
        f"{len(draft.relationships)} relationships"
    )
    partial = False
    if missing := draft.unembedded_terms:
        _say(
            f"error: {len(missing)} term names were not embedded. "
            "Run the build again with --incremental to embed only those."
        )
        partial = True
    if failed := draft.unextracted:
        for ref in failed:
            _say(f"error: extraction failed for {ref.source_id}:{ref.locator}")
        _say(
            f"{len(failed)} passages are searchable but contribute no statements. "
            "Run the build again with --incremental to retry only those."
        )
        partial = True
    return 2 if partial else 0


def _grammars(args: argparse.Namespace) -> int:
    from tree_sitter_language_pack import Pack

    from auto_ontology.unstructured import sources

    if bool(args.languages) == bool(args.all_detected):
        raise ValueError("Specify grammar names or --all-detected ROOT, not both.")
    if args.language and not args.all_detected:
        raise ValueError("--language applies only with --all-detected.")

    if args.all_detected:
        overrides = sources.parse_language_overrides(args.language)
        paths = sources.tracked_sources(args.all_detected, languages=overrides)
        requested = sorted(
            {
                lang
                for path in paths
                if (lang := sources.source_language(path, overrides)) is not None
            }
        )
    else:
        requested = sorted({name.strip() for name in args.languages if name.strip()})
        if not requested:
            raise ValueError("Specify at least one grammar name.")

    pack = Pack.default()
    if requested:
        pack.download(requested)
        _say(f"Downloaded {len(requested)} grammar(s): {', '.join(requested)}")
    else:
        _say("No code grammars detected.")
    print(pack.cache_dir())
    return 0


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    load_env()

    try:
        if args.command == "build":
            status = _build(args)
        elif args.command == "grammars":
            status = _grammars(args)
        elif args.command == "search":
            from auto_ontology.unstructured.ontology import Draft
            from auto_ontology.unstructured.retrieval import search

            draft = Draft.model_validate_json(args.draft.read_bytes())
            hits = search(
                draft,
                args.query,
                mode=args.mode,
                limit=args.limit,
                rerank=not args.no_rerank,
            )
            print(json.dumps([hit.model_dump(mode="json") for hit in hits], indent=2))
            status = 0
        else:
            from auto_ontology.unstructured.evaluation import Cases, evaluate
            from auto_ontology.unstructured.ontology import Draft

            draft = Draft.model_validate_json(args.draft.read_bytes())
            payload = yaml.safe_load(args.cases.read_text(encoding="utf-8"))
            cases = Cases.model_validate(
                {"cases": payload} if isinstance(payload, list) else payload
            )
            report = evaluate(
                draft,
                cases,
                modes=tuple(args.modes or _MODES),
                limit=args.limit,
                rerank=not args.no_rerank,
            )
            print(report.model_dump_json(indent=2))
            for target in report.unmatched:
                _say(f"warning: no passage matches the label {target.model_dump()}")
            status = 0
    except (
        ValueError,
        OSError,
        SyntaxError,
        RuntimeError,
        yaml.YAMLError,
        openai.OpenAIError,
        httpx.HTTPError,
    ) as exc:
        message = " ".join(str(exc).split()) or type(exc).__name__
        parser.exit(1, f"{message}\n")
    if status:
        sys.exit(status)


if __name__ == "__main__":
    main()
