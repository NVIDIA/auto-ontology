<!--
SPDX-License-Identifier: Apache-2.0
-->

# Auto Ontology Extended

**Four methods, one loop. Draft an ontology, map real sources to it, read public data into it, and let that data
correct it.**

This fork of [NVIDIA Auto Ontology](https://github.com/NVIDIA/auto-ontology) adds three methods to it. The first
domain is insurance, and the target ontology is Verum, an insurance ontology with 500+ concepts, 1,500+
relationships and 4,000+ data-quality and regulatory rules.

| Method | Name | What it does | In one line |
|---|---|---|---|
| A | **Auto Ontology** (upstream) | Drafts an ontology from schemas, metadata and query history, and serves it to agents through MCP, CLI and API | The fast first draft |
| B | **Concord** | Maps the tables, columns and code lists of a source onto a target ontology with two independent passes and two judges from different model families | Two passes agree, or a second judge decides |
| FF | **Forward feed** | Reads a published regulatory report into cells, links each cell to the ontology, and runs the ontology's rules on real figures | Real data meets the model |
| RF | **Reverse feed** | Puts a pinned ontology on the same cells, runs every rule and cross-template identity, and proves each fix with a before/after run | The data corrects the model |

The three new methods run on top of Method A. They use its stack, its vector store and its ingest. The
upstream README is kept in [docs/UPSTREAM-README.md](docs/UPSTREAM-README.md).

## Why combine them

An ontology that nobody tests against real data drifts away from the business it describes. Each method closes one
part of that gap:

- **A alone** gives a quick, generic draft. It knows the schema, not the domain.
- **A + Concord** puts a domain ontology under that draft. Each source column gets a mapping with a predicate, a
  confidence, a tier and a reason, and the gaps become proposals for new concepts.
- **Concord + FF** links every cell of a public regulatory template to an attribute. The ontology's rules then run
  on figures that real companies published.
- **FF + RF** turns each misfit into a tested proposal: a rule that fails on correct published figures is a defect in
  the model, not in the report.
- **All four** make a yearly loop. Every spring, insurers in the EU publish a new set of reports in one shared
  taxonomy. The loop reads them, tests the model, and returns patches that a person decides.

```mermaid
flowchart LR
  A["A · Auto Ontology<br/>draft from metadata"] --> B["Concord<br/>map sources to the ontology"]
  B --> F["FF<br/>read public reports into cells,<br/>link cells, run rules"]
  F --> R["RF<br/>project the model,<br/>run rules and identities"]
  R --> P["Tested patch<br/>before / after on the same cells"]
  P --> D{"A person decides"}
  D -->|accepted| O["Ontology release"]
  O --> B
  O --> F
```

## Method A: Auto Ontology (upstream)

NVIDIA's open library drafts an ontology from existing context, reconciles definitions across systems, and serves it
to any agent harness. NVIDIA reports first place on the BIRD-Interact and BEAVER text-to-SQL leaderboards. In this
fork it does three jobs. It compiles each source schema into terms. It holds the vector store that Concord's first
pass searches. It serves the mapped ontology to agents.

> **Highlight:** a working semantic layer from metadata alone, in one Docker Compose run.

Full upstream documentation: [docs/UPSTREAM-README.md](docs/UPSTREAM-README.md), [docs/architecture.md](docs/architecture.md),
[docs/mcp.md](docs/mcp.md).

## Method B: Concord

Concord maps a source onto a target ontology, and keeps the reason for every decision.

1. **Two passes.** Pass A searches the Auto Ontology vector store. Pass B uses BM25 over enriched text (expanded
   names, synonyms, a one-line definition for every term and column). Different retrievers find different
   candidates, so agreement removes retrieval error.
2. **Two judges.** A first judge (DeepSeek on OpenRouter) decides each column. Rows where the passes disagree go to a
   second judge from another model family (Claude), which sees the candidates shuffled and does not know which pass
   chose which.
3. **A checklist for every exact match:** the same set of things, the same granularity, the same code list. A row that
   fails one question becomes a related match.
4. **Tiers and statuses.** T1 = both passes agree with confidence; T2/T3 = a judge decided; T4 = a gap. Only
   high-confidence rows become certified mappings and rows of an SSSOM file.
5. **Extension channels.** Gaps become provisional attributes and terms (prefix `PROVISIONAL`), never silent edits to
   the ontology.
6. **Values, not only columns.** The same two passes map code lists, product-model clauses and the EIOPA Solvency II
   data point model (metrics, domains, templates).

Results on 12 insurance source schemas (Guidewire PolicyCenter, ClaimCenter, BillingCenter, ContactManager,
Explore and InsuranceNow, OMG P&C, Socotra, BriteCore, Oasis, Open Insurance Brasil, an insurance CDM), the WCIO
and IAIABC standards, and the EIOPA DPM:

- 1,577 certified mappings, 1,607 SSSOM rows, 15 provisional terms and 882 reporting-measure instances.
- 35,797 first-judge calls for about USD 4.60 on the nine largest sources.

> **Highlight:** two retrievers, two model families and a checklist must agree before a mapping is certified. Cheap
> enough to re-run on every release.

Recent additions:

- **Pass-A audit and fix.** An HNSW filter left the first pass with almost empty candidate pools on public cells.
  An iterative index scan fixes it, and `pass_a_audit.py` finds every run that the gap touched.
- **Re-embedding.** `reembed.py` rebuilds the vector store when an embedding model is retired, so stored and query
  vectors always come from the same model.
- **Attribute pass.** For data points mapped to an entity only, a judge picks the attribute, and a second judge
  checks it (`attribute_pass.py`): 26 of 147 such points got an attribute.
- **Cell-level regulatory mapping.** Every non-shaded cell of the public Solvency II templates has its own mapping,
  which the forward feed uses as its linkage.
- **No quota on any predicate.** Judges get no target share for exact matches; a quota made them drop real matches.
- **Conventions.** Four fixed rules settle recurring cases (a generic table against a role-specific term, a timestamp
  against a date, one verdict for the same field across sibling tables).
- **Apache Ossie export.** `ossie_export.py` writes a compiled model as Ossie documents.

Honest limit: a two-model proxy review measured tier-1 precision at 0.60 (both reviewers agree) to 0.79 (at least
one agrees). A person still reviews before anything is promoted.

## FF: the forward feed

FF reads a published Solvency and Financial Condition Report (SFCR) into cells, links the cells to the ontology with
Concord's cell-level mapping, and runs the ontology's rules on the real figures.

- **Five readers.** Two text readers that must agree, a font decoder, OCR, a row-label reader for annexes without
  codes, and a workbook reader. A cell where the readers disagree holds no value.
- **A missing input is "not evaluated", never "pass".** A blank cell of a published template is zero only when both
  readers saw its row.
- **Every misfit gets a class:** link gap, attribute gap, grain gap, rule wrong, rule ill-formed, or reader gap.

Results on the [100 public reports](extended/sfcr-top100.md):

- 86 of 100 annexes read (71 with the two text readers, 6 with row labels, 6 with OCR, 2 with the font decoder, 1
  workbook).
- 57,679 cells. 31,359 of them link to an ontology attribute.
- 1,577 of 1,831 hand-keyed gold cells (86%) read exactly, on ten reports.

> **Highlight:** one taxonomy across the EU turns 100 annual reports into a free, yearly test set for any insurance
> model.

Recent reader fixes: unit lines in six languages and a report-wide default unit; ratios printed without a percent
sign, read against their own numerator and denominator; sub-columns that belong to one line of business; OCR commas
read as decimal points; row codes printed under their label.

## RF: the reverse feed

RF starts from the ontology. It projects a pinned version onto the same cells, runs every rule and every
cross-template identity, and tests each proposed fix on a copy of the ontology: same cells, same projection, only the
model changes.

- **Proposals are patches.** Each one names its regulation, its evidence and its edits. `sfcr_fix.py` applies them
  to a copy and logs the old values. The real ontology is never edited.
- **Proof before decision.** A fix is accepted only when correct data passes, no row that passed gets worse, and
  the identities still hold.
- **Decisions stay with people.** A proposal marked `pending` stays out of a run with `--skip-pending`.

Results on 86 reports (21 solo, 65 group), with 45 tested proposals in three patches:

| Measure | Pinned ontology | With the patches |
|---|---:|---:|
| Rule checks that pass | 9,893 | 14,352 |
| Rule checks that fail on published figures | 4,101 | 29 |
| Rule checks that cannot run (an input has no value) | 7,241 | 1,621 |
| Ill-formed rules in the slice | 8 | 0 |

> **Highlight:** 4,101 false alarms down to 29, and every step of that drop has a before/after run behind it.

## The 100 public reports

The list of insurers, countries, report links and reading status is in
[extended/sfcr-top100.md](extended/sfcr-top100.md). Every link goes to the insurer's own site; this repository hosts
no report.

## Run it

1. **Method A.** Follow the upstream quickstart in [docs/UPSTREAM-README.md](docs/UPSTREAM-README.md#quickstart): set
   `.env`, then `docker compose up -d --build`.
2. **The extended methods** live in [`extended/`](extended/) and use this repository as their uv project. Set:

   | Variable | Use |
   |---|---|
   | `VERUM_INCUBATOR` | Path to a git checkout of the target ontology (Verum). The ontology is not part of this repository. |
   | `OPENROUTER_API_KEY` or `OPENROUTER_ENV_FILE` | Key for the first judge (DeepSeek on OpenRouter). Default file: `extended/.env.openrouter`. |
   | `VERUM_NAMESPACE` | IRI prefix of target terms in the SSSOM output (default `urn:verum:term:`). |
   | `SFCR_FETCH_AGENT` | User agent of the report downloader (default: an honest client name). |

3. Commands, from `extended/`:

   ```bash
   # Concord: one source end to end (both passes, judge, reconcile, second-judge packets)
   ./run_source.sh <source> 8
   # FF: download the roster, then read and link every report
   uv run --project .. --with pdfplumber python sfcr_fetch.py <roster.tsv> ...
   uv run --project .. --with pdfplumber python sfcr_top100.py <roster.tsv> <run.json> <slug> ...
   # RF: patch a copy (pending proposals left out), then project and run
   uv run --project .. python sfcr_fix.py <patch.yaml> out/patched.json out/patch-log.json --skip-pending
   uv run --project .. python sfcr_reverse.py <run.yaml> <slug> ...
   ```

   Each script starts with a usage block.

4. Tests, from `extended/`:

   ```bash
   uv run --project .. --with pytest --with duckdb --with pyyaml --with pdfplumber --with openpyxl \
     --with rank-bm25 python -m pytest tests -q
   ```

   Without the ontology checkout, the downloaded reports or a database, the tests that need them skip.

## File map

| Method | Files in `extended/` |
|---|---|
| Concord | `map_schema.py`, `map_values.py`, `map_standards.py`, `judge.py`, `second_judge.py`, `rejudge_shared.py`, `checklist.py`, `conventions.py`, `enrich.py`, `extend_verum.py`, `extension_candidates.py`, `draft_extension.py`, `attribute_pass.py`, `pass_a_audit.py`, `reembed.py`, `retrieval_recall.py`, `review_sample.py`, `programme_stats.py`, `run_source.sh`, `finish_source.sh`, `run_values.sh` |
| Source converters | `*_to_ddl.py` (Guidewire, OpenAPI, OMG P&C, Open Insurance Brasil, CDM, OED, typelists, standards), `productmodel_to_rows.py`, `dpm_units.py`, `dpm_measures.py`, `explore_measures.py` |
| Method A bridge | `verum_to_autoontology.py`, `ossie_export.py`, `import_mappings.py`, `replace_proposals.py`, `compile_stack.sh`, `docker-compose.yml`, `stacks/` |
| FF | `sfcr_fetch.py`, `sfcr_extract.py`, `sfcr_ocr.py`, `sfcr_labels.py`, `sfcr_xlsx.py`, `sfcr_triangle.py`, `sfcr_cells.py`, `sfcr_rules.py`, `sfcr_bindings.yaml`, `sfcr_measure.py`, `sfcr_methods.py`, `sfcr_batch.py`, `sfcr_top100.py`, `sfcr_report.py`, `sfcr_apply_review.py`, `ff_top100_report.py` |
| RF | `sfcr_reverse.py`, `sfcr_projection.yaml`, `sfcr_fix.py`, `sfcr_fix_compare.py`, `sfcr_reverse_package.py`, `sfcr_reverse_ste.py`, `rf_top100_projection.py`, `rf_top100_summary.py` |
| Reports | `report_schema.py`, `report_values.py`, `report_mapping.py`, `build_report.py`, `mapping_tables.py`, `report/` |

## Models

| Use | Model | Where |
|---|---|---|
| Compile and embeddings (Method A) | NVIDIA Nemotron | NVIDIA API, set in `.env` |
| Concord first judge, checklist, enrichment | DeepSeek | OpenRouter |
| Concord second judge, review proxies | Claude | Run as agent sessions, not called by these scripts |

## What is not in this repository

- The Verum ontology itself. The methods read it from `VERUM_INCUBATOR`.
- Vendor data dictionaries and specifications. The converters read them from your own copy.
- The downloaded reports and all run output (git ignores `extended/out/`).

## License, notice, security

Apache License 2.0: [LICENSE](LICENSE). This covers the whole repository, including the code in `extended/`; each new
file carries `SPDX-License-Identifier: Apache-2.0`. NVIDIA's notice and disclaimer, security policy and third-party notices
apply to the upstream code: [docs/UPSTREAM-README.md](docs/UPSTREAM-README.md#notice-and-disclaimer),
[SECURITY.md](SECURITY.md), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
