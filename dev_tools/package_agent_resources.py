# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.10"
# dependencies = ["markdown-it-py==4.2.0", "Pygments==2.19.2"]
# ///
"""Refresh bundled resources with uv run dev_tools/package_agent_resources.py."""

import json
import posixpath
import re
from html import escape
from pathlib import Path
from urllib.parse import unquote
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from markdown_it import MarkdownIt
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexer import Lexer
from pygments.lexers import get_lexer_by_name, get_lexer_for_filename
from pygments.lexers.data import JsonLexer
from pygments.util import ClassNotFound

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "frontend/public/agent-resources"
OUT.mkdir(parents=True, exist_ok=True)
markdown = MarkdownIt("commonmark", {"html": False}).enable(["table", "strikethrough"])


def render_markdown(text: str, path: Path, files: set[str]) -> str:
    metadata = ""
    if text.startswith("---\n"):
        header, separator, body = text[4:].partition("\n---\n")
        if separator:
            metadata = f"<details><summary>元数据 / Metadata</summary><pre>{escape(header)}</pre></details>"
            text = body
    text = re.sub(r"<!--\s*SPDX-FileCopyrightText:.*?-->", "", text, flags=re.S)
    tokens = markdown.parse(re.sub(r"<br\s*/?>", "  \n", text, flags=re.I))
    for token in tokens:
        for child in token.children or []:
            if child.type == "link_open":
                href = child.attrs.pop("href", "")
                target = posixpath.normpath(
                    posixpath.join(path.parent.as_posix(), unquote(href))
                )
                if target in files:
                    child.attrs.update({"href": "#" + target, "data-open": target})
                else:
                    child.tag = "span"
                link_tag = child.tag
            elif child.type == "link_close":
                child.tag = link_tag
            elif child.type == "image":
                child.type = "text"
    return metadata + markdown.renderer.render(tokens, markdown.options, {})


def indent_json(source: str) -> str:
    # Keep scalar spellings, duplicate keys and key order intact.
    try:
        json.loads(source)
    except ValueError:
        return source
    tokens = re.findall(r'"(?:\\.|[^"\\])*"|[{}\[\],:]|[^\s{}\[\],:"]+', source)
    parts = []
    depth = 0
    previous = ""
    for token in tokens:
        if token in ("}", "]"):
            depth -= 1
        if previous and (
            (previous in ("{", "[") and token not in ("}", "]"))
            or previous == ","
            or (token in ("}", "]") and previous not in ("{", "["))
        ):
            parts.append("\n" + "  " * depth)
        elif previous == ":":
            parts.append(" ")
        parts.append(token)
        if token in ("{", "["):
            depth += 1
        previous = token
    return "".join(parts)


def render_code(content: str, lexer: Lexer) -> str:
    if isinstance(lexer, JsonLexer):
        content = indent_json(content)
    code = highlight(content, lexer, HtmlFormatter(nowrap=True))
    return f'<pre class="structured"><code>{code}</code></pre>'


def render_fence(content: str, language: str, _attributes: str) -> str:
    aliases = {
        "nodejs": "javascript",
        "node.js": "javascript",
        "node": "javascript",
        "shell": "bash",
    }
    name = language.lower()
    try:
        lexer = get_lexer_by_name(aliases.get(name, name))
    except ClassNotFound:
        return ""  # MarkdownIt escapes and renders an unhighlighted code block.
    return render_code(content, lexer)


markdown.options["highlight"] = render_fence


def render_file(content: str, path: Path, files: set[str]) -> str:
    if path.suffix.lower() == ".md":
        return render_markdown(content, path, files)
    try:
        lexer = get_lexer_for_filename(path.name.lower(), content)
    except ClassNotFound:
        return f"<pre><code>{escape(content)}</code></pre>"
    return render_code(content, lexer)


def file_tree(directory: Path, root: Path) -> str:
    items = []
    for path in sorted(
        directory.iterdir(), key=lambda p: (not p.is_dir(), p.name.casefold())
    ):
        name = escape(path.name)
        if path.is_dir():
            directory_key = escape(path.relative_to(root).as_posix())
            items.append(
                f'<li><details open data-directory="{directory_key}"><summary>{name}/</summary>{file_tree(path, root)}</details></li>'
            )
        else:
            key = escape(path.relative_to(root).as_posix())
            active = ' aria-current="true"' if key == "SKILL.md" else ""
            items.append(f'<li><button data-open="{key}"{active}>{name}</button></li>')
    return "<ul>" + "".join(items) + "</ul>"


def package_skill(folder: Path) -> None:
    paths = sorted(p.relative_to(folder) for p in folder.rglob("*") if p.is_file())
    files = {p.as_posix() for p in paths}
    panels = []
    with ZipFile(OUT / f"{folder.name}.zip", "w") as archive:
        for relative in paths:
            data = (folder / relative).read_bytes()
            archive.writestr(
                ZipInfo(f"{folder.name}/{relative.as_posix()}"),
                data,
                compress_type=ZIP_DEFLATED,
            )
            try:
                content = data.decode("utf-8")
            except UnicodeDecodeError:
                content = data.hex(" ")
            key = escape(relative.as_posix())
            body = render_file(content, relative, files)
            hidden = "" if key == "SKILL.md" else " hidden"
            panels.append(f'<article data-file="{key}"{hidden}>{body}</article>')
    (OUT / f"{folder.name}.html").write_text(
        '<!doctype html><!-- SPDX-License-Identifier: Apache-2.0 --><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
        f'<title>{folder.name}</title><link rel="stylesheet" href="skill-preview.css">'
        f'<nav aria-label="技能文件"><header>文件 · {len(paths)}</header>{file_tree(folder, folder)}</nav>'
        '<main><header id="filename" aria-live="polite">SKILL.md</header><section>'
        f'{"".join(panels)}</section></main><script src="skill-preview.js"></script></html>'
    )


for folder in sorted((ROOT / "skills").glob("nvidia-ontology-*")):
    package_skill(folder)
