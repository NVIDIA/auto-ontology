<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Draft an ontology from documents and code

This experimental CLI drafts business definitions and relationships from
Markdown, text, and source code, keeps the passage behind every proposal, and
suggests links to terms in an Auto Ontology glossary export. The draft is a
local JSON file for review; nothing is written to the glossary.

- **Documents** are split at Markdown headings, so each passage carries its
  heading path.
- **Code** in any language that
  [tree-sitter-language-pack](https://github.com/xberg-io/tree-sitter-language-pack)
  detects is split along its syntax tree with the cAST algorithm from NVIDIA's
  CodeCopilot indexer. Each passage names the definitions, constants, and fields
  it holds, such as `Client.send`.
- **Evidence** is cited by path, line range, and the SHA-256 of the file, and
  the model's quotes must appear verbatim in their passage.

## Build a draft

The build uses the configured reasoning model for extraction and the `EMBED_*`
and `RERANK_*` settings for NeMo Retriever (see the
[quickstart](../README.md#quickstart)). Only select files you can send to these
endpoints; the draft contains excerpts and embeddings of them.

```bash
uv run python -m auto_ontology.unstructured build --root /path/to/repository \
  --git-tracked --output draft.json --glossary model.yaml \
  --include 'docs/*' --include 'src/*' --exclude '*/tests/*'
```

- Pass files instead of `--git-tracked` to build from an explicit selection.
- `--glossary` takes a native model export from **Settings → Import / Export**.
  An unambiguous name or alias match sets `suggested_glossary_term_id`.
- `--include`/`--exclude` match paths relative to the root (`*` also matches
  `/`). `--language .proj=xml` maps a suffix or file name to a grammar.
- `--dry-run` lists the selected files, with the languages and model calls a
  build would make.
- The build prints the extraction model's token usage when it finishes.

If an extraction request fails, or term names cannot be embedded, the draft is
still written, the CLI names what failed, and it exits with status 2. Failed
passages stay searchable, terms without vectors still match by name, and the next
`--incremental` build retries only them. Any other failure exits with status 1
and leaves the previous draft unchanged.

### Update incrementally

Run the same command with `--incremental` after the repository changes. The
draft records the commit it was built from, so the CLI re-reads only files that
`git diff` reports as changed since then and reuses the extraction and
embedding of every unchanged passage. It falls back to reading every file, with
a warning, if that commit is unavailable or chunking settings changed.

Grammars download on first use. For offline or container use, fetch them ahead
of time:

```bash
uv run python -m auto_ontology.unstructured grammars --all-detected /path/to/repository
```

### Markdown notes

A Markdown file with YAML frontmatter or `[[links]]`, such as a note in an
Obsidian vault, becomes a concept without a model call. Its name is the
frontmatter `title` or the file name, `aliases` resolve links and extracted
mentions to it, other frontmatter fields become cited `attributes`, and each
`[[Target]]` becomes a `links_to` relationship.

## Find evidence

```bash
uv run python -m auto_ontology.unstructured search draft.json \
  "What is an Active Customer under the Renewal Policy?"
```

Hybrid search fuses NeMo embedding similarity, BM25 over text, paths, and code
identifiers, and graph retrieval, then reranks the shortlist with the NeMo
reranker. Graph retrieval follows
[HippoRAG](https://arxiv.org/abs/2405.14831): personalized PageRank from the
terms the query names or resembles, weighted toward rarer terms and run over the
extracted relationships plus synonymy edges between similar terms. Use `--mode`
to run one retriever alone. In Python, `search_context` returns the passages
together with their terms and relationships, and `Draft.read(reference)` opens
a cited passage at its recorded revision.

## Evaluate retrieval

Label the evidence each question needs by path and, optionally, AST `symbol`,
Markdown `section`, or a verbatim `quote`. Labels have no line numbers, so they
survive edits:

```yaml
cases:
  - question: What is an Active Customer under the Renewal Policy?
    relevant:
      - source_id: policy.md
        quote: Active Customer as an account
      - source_id: renewals.py
        symbol: qualifies_for_renewal
```

```bash
uv run python -m auto_ontology.unstructured evaluate draft.json cases.yaml --limit 5
```

Every mode is scored at the same cutoff, without and with the reranker: recall,
all-recall (every label found), precision, MRR, and nDCG, plus the first
relevant rank and missed labels per question. A label that matches no passage
is reported, since no retriever could find it.
[`examples/unstructured-ontology`](./examples/unstructured-ontology) is a small
labeled corpus of linked notes and code.

This workflow targets batch review of repository-sized corpora: the draft is
local JSON and search scans it in memory.

## References

- [HybridRAG](https://arxiv.org/html/2408.04948v1): vector and graph retrieval
  combined, with separate retrieval and generation evaluation.
- [HippoRAG](https://arxiv.org/abs/2405.14831): personalized PageRank over an
  extracted graph for multi-hop passage retrieval.
- [Microsoft GraphRAG](https://arxiv.org/abs/2404.16130): corpus-level
  summaries over extracted entities and relationships.
- [NVIDIA knowledge graph RAG](https://github.com/NVIDIA/GenerativeAIExamples/tree/main/community/knowledge_graph_rag):
  ontology-constrained extraction with graph and vector retrieval.
- [EA and NVIDIA, GTC 2026](https://www.nvidia.com/en-us/on-demand/session/gtc26-s82356/):
  AST-aware code retrieval with NeMo Retriever.
