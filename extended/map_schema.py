# ABOUTME: Maps a source schema (PolicyCenter 10, OMG P&C) onto Verum in two stages: tables -> terms, then columns -> attributes.
# ABOUTME: Pass A retrieves with Auto-Ontology's embeddings; pass B with BM25 over enriched text. judge.py or sub-agents judge.
# SPDX-License-Identifier: Apache-2.0
"""Usage (from nvidia-verum/):

    uv run --project .. --env-file .env --env-file .env.verum \\
        python map_schema.py <source> <command> <pass a|b> [slices]

Sources: policycenter, omg-pc (see SOURCES). Commands:
    stage1-export N   write table packets for N judges     -> out/<source>/pass-<p>/stage1/packets/
    stage2-export N   write column packets (needs stage-1 decisions) -> .../stage2/packets/
    assemble          merge decisions into mapping.tsv (columns) and tables.tsv
    reconcile         (no pass) compare the passes into out/<source>/mapping.tsv
Judges write JSON lines to .../stage<k>/decisions/slice-NN.jsonl.
"""

from __future__ import annotations

import csv
import glob
import json
import math
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from map_standards import PROPOSAL_FILTER, Candidate, MappingDecision, _description, _pg, retrieve, slices

DOMAINS = Path("out/verum-domains.json")
VERUM_ENRICHED = Path("out/verum-enriched.json")
MAX_PACKET_COLUMNS = 160
SHORTLIST_TERMS = 30       # stage-1 candidates per table
PER_COLUMN = 12            # stage-2 hits per column added to the table pool
SECOND_CHANCE = 30         # wider per-column pool for a second look at weak decisions
KNN_WIDE = PER_COLUMN + SECOND_CHANCE


def _policycenter_codes() -> dict[str, list[str]]:
    from policycenter_to_ddl import typelist_codes

    return typelist_codes(Path("../../GW/Policycenter/modules/configuration"))


@dataclass(frozen=True)
class Source:
    """Everything that differs between mapped schemas: names, compiled clone, and what judges are told."""

    name: str
    standard: str
    app_db: str
    label: str
    about: str
    buckets: tuple[str, ...]
    exact_rule: str
    unmodelled: str
    codes: Callable[[], dict[str, list[str]]] = dict
    # Very wide tables judged on a sample: these tables keep every sample_every-th column in stage 2.
    sampled: frozenset[str] = frozenset()
    sample_every: int = 1

    @property
    def out(self) -> Path:
        return Path("out") / self.name


SOURCES = {
    "policycenter": Source(
        name="policycenter", standard="guidewire_pc", app_db="auto_ontology_gwpc", label="Guidewire PolicyCenter 10",
        about="""PolicyCenter is a policy administration system: accounts, submissions, policy periods and transactions, product
model and coverages per line of business, rating, underwriting, forms, producers, workflow. It holds no claims or
billing ledgers of its own. Verum also covers claims, billing, reinsurance, investment and regulation.""",
        buckets=(
            "policy-and-transactions", "account-and-party", "product-and-coverage", "rating-and-pricing", "underwriting",
            "location-and-risk-object", "billing-and-payment-integration", "claims-integration", "forms-documents-notes",
            "producer-and-commission", "workflow-activity-admin", "platform-and-system",
        ),
        exact_rule="Use it only when the evidence shows the same concept; there is no target share for any predicate.",
        unmodelled="""PolicyCenter areas the ontology may not model in detail:
product-model patterns, rating worksheets and rate tables, line-specific coverage terms (ChoiceTerm/DirectTerm),
effective-dated versioning, workflow and system configuration.""",
        codes=_policycenter_codes,
    ),
    "claimcenter": Source(
        name="claimcenter", standard="guidewire_cc", app_db="auto_ontology_gwcc", label="Guidewire ClaimCenter Cloud API (202603)",
        about="""ClaimCenter is Guidewire's claims system. This schema is derived from its Cloud API: claims, exposures,
incidents (vehicle, property, injury, trip), claim contacts and roles, reserves, payments, checks, recoveries and
subrogation, matters (litigation), service requests to vendors, documents, notes and activities, plus the policy
snapshot attached to a claim and admin entities (users, groups, authority limits). Each table has its API as subject area.""",
        buckets=(),
        exact_rule="Use it only when the evidence shows the same concept; there is no target share for any predicate.",
        unmodelled="""ClaimCenter areas the ontology may not model in detail:
API plumbing (search criteria, validation results), user and group administration, authority-limit profiles,
vendor service-request workflow, localized values.""",
    ),
    "billingcenter": Source(
        name="billingcenter", standard="guidewire_bc", app_db="auto_ontology_gwbc", label="Guidewire BillingCenter Cloud API (202603)",
        about="""BillingCenter is Guidewire's billing system. This schema is derived from its Cloud API: billing accounts, policy
periods as billed, charges and charge patterns, invoices and invoice streams, payment plans, direct-bill and agency-bill
payments, promises and suspense payments, disbursements and write-offs, delinquency plans and processes, producers and
producer codes with commission plans and statements, plus admin entities (users, groups, authority limits).
Each table has its API as subject area.""",
        buckets=(),
        exact_rule="Use it only when the evidence shows the same concept; there is no target share for any predicate.",
        unmodelled="""BillingCenter areas the ontology may not model in detail:
agency-bill cycles and promises, invoice streams and item ordering, payment allocation plans, "modifying" request
variants of payment entities, API search objects, user and group administration.""",
    ),
    "contactmanager": Source(
        name="contactmanager", standard="guidewire_ab", app_db="auto_ontology_gwab", label="Guidewire ContactManager 10",
        about="""ContactManager is Guidewire's shared address book behind ClaimCenter, PolicyCenter and BillingCenter: contacts
(persons, companies, places, vendors such as doctors, attorneys, repair shops, inspectors), their addresses, official
ids, bank accounts and EFT data, contact-to-contact relationships, tags and category scores, vendor reviews and
evaluations, specialist services, documents, notes and interactions, plus users, groups and regions. Subtype fields
(person, company, vendor kinds) live in their supertype's table. Each table has its entity as subject area.""",
        buckets=(),
        exact_rule="Use it only when the evidence shows the same concept; there is no target share for any predicate.",
        unmodelled="""ContactManager areas the ontology may not model in detail:
generic party/contact layer (Verum models roles such as Customer and ThirdParty), contact details (phones, emails,
official ids), vendor review scoring, contact tagging, user and group administration.""",
        codes=lambda: __import__("policycenter_to_ddl").typelist_codes(Path("../../GW/guidewireTraining/modules/configuration")),
    ),
    "explore": Source(
        name="explore", standard="guidewire_ex", app_db="auto_ontology_gwex", label="Guidewire Explore analytics models",
        about="""Guidewire Explore is the analytics layer over PolicyCenter, ClaimCenter and BillingCenter: star-schema dimension
tables (efr_dim_*: account, policy period and policy info, coverage, claim, exposure, claimant, producer, organisation,
region, underwriting company, billing account, charge, disbursement, month) and fact tables (efr_fact_*: premium and loss
inception-to-date and calendar-year, profitability, retention, AR aging, receivable balance, cash balancing, commissions,
claim and exposure status activity), plus flattened model tables (gw_efc_*, gw_efp_*: claims, exposures, activities,
submissions, underwriting issues) and Predict business-impact tables (bim_*). Each column comment gives the business
label shown in the report model, whether it is an attribute or a measure, and its description. Measures are amounts and
counts aggregated over the dimensions. Each table has its Explore product (Billing, Claims, Policy, Predict BIM) as
subject area.""",
        buckets=(),
        exact_rule="Use it only when the evidence shows the same concept; there is no target share for any predicate.",
        unmodelled="""Explore areas the ontology may not model in detail:
reporting-period measures (inception-to-date and calendar-year, current versus prior), status-activity and inventory
snapshots, elapsed-time measures (hours or days between workflow steps), report-model flattening of dimensions.""",
    ),
    "insurancenow": Source(
        name="insurancenow", standard="guidewire_in", app_db="auto_ontology_gwin", label="Guidewire InsuranceNow Cloud API (2026.1)",
        about="""InsuranceNow is Guidewire's all-in-one suite for small and mid-size carriers (policy, billing and claims in one
system, from a different design lineage than PolicyCenter). This schema is derived from its Cloud API models: applications
and quotes, policies and basic policy info, lines and risks, coverages and coverage items (product options, limits,
deductibles and exclusion forms kept as many specific fields), buildings, vehicles, drivers and locations, parties and
addresses, accounts receivable (pay plans, receipts, statements), claims, claimants, payments and providers, tasks,
documents and notes, plus product and admin configuration. Request, response, list and copy variants were folded into
one table per entity. Each table has its API as subject area.""",
        buckets=(),
        exact_rule="Use it only when the evidence shows the same concept; there is no target share for any predicate.",
        unmodelled="""InsuranceNow areas the ontology may not model in detail:
product-specific coverage options, limits and exclusion forms stored as individual fields, rating and underwriting
report data (credit, MVR, CLUE), UI and workflow configuration, task and queue administration.""",
        sampled=frozenset({"gwin_coverage", "gwin_line", "gwin_coverage_item", "gwin_glclass", "gwin_building"}),
        sample_every=5,
    ),
    "socotra": Source(
        name="socotra", standard="socotra", app_db="auto_ontology_sct", label="Socotra insurance core platform API (2026.34)",
        about="""Socotra is a cloud-native insurance core platform. This schema is derived from its current OpenAPI and its legacy
Swagger API: accounts, quotes and policies with terms, segments and transactions, exposures and perils, charges and
premium, installments, invoices, payments, credits and disbursements, delinquency, documents, contacts and producers,
FNOL and claims, plus product and tenant configuration and platform plumbing (auth, users, plugins, aux data). Request,
response, create, update and other operation variants were folded into one table per entity; event payloads and
migration schemas were left out. Each table has its API (Core API or Legacy API) as subject area.""",
        buckets=(),
        exact_rule="Use it only when the evidence shows the same concept; there is no target share for any predicate.",
        unmodelled="""Socotra areas the ontology may not model in detail:
product configuration (product, exposure and peril definitions, data extensions), tenant and platform administration,
plugins, aux data, auth and users, segment and transaction versioning, locators.""",
    ),
    "britecore": Source(
        name="britecore", standard="britecore", app_db="auto_ontology_brc", label="BriteCore core, claims and data APIs",
        about="""BriteCore is a cloud core suite for P&C carriers. This schema is derived from three of its APIs: the core API
(policies, quotes, risks, items and sublines, named insureds, agencies and agents, payments, mortgagees, vehicles,
drivers and watercraft templates, claim transactions and estimations), the claims API (claims, parties and roles,
exposures and their statuses, injuries and diagnosis codes, faults, coverages and limits, audit logs, folders) and the
data API (datasets). Per-operation request and response payloads were left out; definitions and models became tables.
Each table has its API as subject area.""",
        buckets=(),
        exact_rule="Use it only when the evidence shows the same concept; there is no target share for any predicate.",
        unmodelled="""BriteCore areas the ontology may not model in detail:
claims-workflow reference lists (exposure status, change reasons, user roles), audit logs, document folders, dataset
commands, quote-wizard plugins.""",
    ),
    "omg-pc": Source(
        name="omg-pc", standard="omg_pc", app_db="auto_ontology_omgpc", label="OMG P&C logical data model 1.0",
        about="""The OMG Property and Casualty data model is an industry-standard logical model: party, account and agreement,
policy, claim, assessment, roles, insurable objects, money and events, product and coverage reference. Supertype and
subtype entities are separate tables (a subtype table often has only its key). Each table has an OMG subject area.""",
        buckets=(),
        exact_rule="Use it only when the evidence shows the same concept; there is no target share for any predicate.",
        unmodelled="""OMG areas the ontology may model differently: generic
party-role and relationship tables, money and event subtypes, effective-dated key parts (Begin Date, Effective Date).""",
    ),
    "oasis": Source(
        name="oasis", standard="oasis", app_db="auto_ontology_oasis",
        label="Oasis LMF Open Exposure Data 5.0.0 and Open Results Data 1.0.0",
        about="""Oasis LMF is an open-source catastrophe modelling framework. Open Exposure Data (OED) is its exposure input format:
one account file (policy terms, limits and deductibles by coverage, layers), one location file (address, values, occupancy,
construction and vulnerability modifiers), and reinsurance info and scope files. Open Results Data (ORD) is its output
format: event and period loss tables, average loss and exceedance probability tables. Code lists are separate tables.""",
        buckets=("OED exposure", "OED reinsurance", "ORD results"),
        exact_rule="Use it only when the evidence shows the same concept; there is no target share for any predicate.",
        unmodelled="""Oasis areas the ontology may not model in detail:
catastrophe-model grain (event, period, sample and summary level results), peril codes that are bitmask values
(sums of powers of two), exceedance probability curves (OEP, AEP, TVaR), per-coverage deductible and limit field families,
vulnerability and secondary-modifier fields.""",
    ),
    "cdm": Source(
        name="cdm", standard="cdm_pc", app_db="auto_ontology_cdm", label="Microsoft CDM Property and Casualty Data Model 1.0.1",
        about="""The Microsoft Common Data Model Property and Casualty model is a Dataverse (Dynamics 365) schema for insurers:
policies and transactions, coverages, exclusions and causes of loss with their catalogues, claims and revisions, insured
assets (auto, home, generic, location), accounts, contacts, agents and agencies, payments, documents and licences.
Each table has a group (Policy, Coverage, Claim, Asset, Party, Reference) as subject area.""",
        buckets=(),
        exact_rule="Use it only when the evidence shows the same concept; there is no target share for any predicate.",
        unmodelled="""CDM areas the ontology may not model in detail:
Dynamics system columns (created and modified stamps, state and status codes, import sequence, time-zone fields, base
currency twins), option sets kept as code tables, catalogue and line-of-business bridge entities.""",
    ),
    "opin": Source(
        name="opin", standard="opin", app_db="auto_ontology_opin",
        label="Open Insurance Brasil API specifications (phase 1 products, phase 2 customer data)",
        about="""Open Insurance Brasil is the Brazilian open insurance programme run under SUSEP regulation. This schema is derived
from its OpenAPI specifications: the phase 1 product and coverage catalogues (auto, home, life, pension, capitalization
titles, liability, rural, transport, guarantees and more) and the phase 2 customer, policy, premium and claim data APIs.
Envelope, error and consent schemas were left out. Each table has its API specification as subject area.""",
        buckets=(),
        exact_rule="Use it only when the evidence shows the same concept; there is no target share for any predicate.",
        unmodelled="""Open Insurance Brasil areas the ontology may not model in detail:
Brazilian regulatory structures (SUSEP process numbers, CPF and CNPJ identifiers, capitalization titles, PGBL and VGBL
pension plans), consent, pagination and other API plumbing, code tables made from enum values.""",
    ),
}


def stage1_rules(source: Source) -> str:
    bucket = f"\nAlso give the table one bucket: {', '.join(source.buckets)}." if source.buckets else ""
    return f"""You match one {source.label} database table onto an insurance ontology (Verum).
{source.about}

Answer with up to 3 candidate terms, each with a SKOS predicate, or none:
- skos:exactMatch: same concept, same extension. Rare.
- skos:broadMatch: the term is broader than the table (e.g. table PersonalAutoLine -> term PolicyLine-like term).
- skos:narrowMatch: the term is narrower than the table.
- skos:relatedMatch: associated, partial overlap.
Pick none when no term fits: a gap is a result. Do not match on a shared word alone.
Confidence = honest belief the match survives expert review (0.85+ name and meaning agree; 0.60-0.84 right area;
0.30-0.59 mostly the name; below 0.30 a guess).{bucket}"""


def stage2_rules(source: Source) -> str:
    return f"""You map columns of one {source.label} table onto attributes of an insurance ontology (Verum).
For each column pick at most ONE candidate attribute (by index) and a SKOS predicate:
- skos:exactMatch: the same concept with the same extension. {source.exact_rule}
- skos:broadMatch: the candidate is broader than the column.
- skos:narrowMatch: the candidate is narrower than the column.
- skos:relatedMatch: associated, partial overlap, not substitutable.
- NONE: no candidate fits. A gap is a result, not a failure.
Construct class: C1 direct attribute; C2 derived value (a calculation over attributes); C3 relational construct
(a query, not an attribute); C4 role-dependent; C5 absent concept.
If the column is too thin to tell what it means, answer NONE with not_observed=true.
Confidence = your honest belief the mapping survives expert review: 0.85-1.00 name, definition and type all agree;
0.60-0.84 right area, some doubt; 0.30-0.59 plausible, mostly on the name; 0.01-0.29 a guess.
A confident wrong answer costs more than an honest gap. {source.unmodelled}"""


PASS_B_EXTRA = """This pass follows the mapping framework (mapping-framework/MAPPING-SPEC.md): the shortlist is
retrieval (BM25 over names, synonyms and definitions), not judgement, and can be wrong. Pick only from the
candidates shown; when none fits, answer NONE and say what concept is missing. Never use the internet.
Report evidence as a comma list of: name, definition, format, shortlist."""


@dataclass
class Column:
    key: str
    table: str
    column: str
    field: str
    kind: str
    type: str
    target: str
    description: str
    compiled: str = ""


@dataclass
class Table:
    name: str
    entity: str
    description: str
    columns: list[Column] = field(default_factory=list)
    compiled_terms: list[str] = field(default_factory=list)
    bucket: str = ""


def business(row: dict[str, str]) -> bool:
    """Columns worth judging: not platform bookkeeping, not keys, not foreign keys (those are relationships),
    not the currency half of a money amount (judged with its amount)."""
    return row["platform"] != "yes" and row["kind"] not in ("key", "foreign key", "money currency")


def load_tables(rows: list[dict[str, str]], codes: dict[str, list[str]]) -> list[Table]:
    tables: dict[str, Table] = {}
    for r in rows:
        t = tables.setdefault(
            r["table"], Table(r["table"], r["entity"], r["entity_description"], bucket=r.get("subject_area", ""))
        )
        if not business(r):
            continue
        desc = r["description"]
        if r["kind"] == "type key" and r["target"]:
            values = codes.get(r["target"], [])
            desc = f"Typelist {r['target']}: {', '.join(values[:12])}{' ...' if len(values) > 12 else ''}. {desc}".strip()
        t.columns.append(
            Column(f"{r['table']}.{r['column']}", r["table"], r["column"], r["source_id"], r["kind"], r["type"],
                   r["target"], desc)
        )
    return list(tables.values())


def table_text(t: Table, source: Source) -> str:
    cols = ", ".join(c.field.split(".")[-1] for c in t.columns[:40])
    more = f" (+{len(t.columns) - 40} more)" if len(t.columns) > 40 else ""
    parts = [f"{source.label} table {t.name} (entity {t.entity}). {t.description}".strip(), f"Business columns: {cols or 'none'}{more}"]
    if t.bucket:
        parts.append(f"Subject area: {t.bucket}")
    if t.compiled_terms:
        parts.append(f"Auto-Ontology compiled it as: {'; '.join(t.compiled_terms)}")
    return "\n".join(parts)


def column_text(c: Column, t: Table) -> str:
    parts = [f"{c.key} (field {c.field}, {c.kind}, {c.type}). {c.description}".strip(),
             f"Table {t.entity}: {t.description[:200]}"]
    if c.compiled:
        parts.append(f"Auto-Ontology compiled it as {c.compiled}")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Pass B retrieval: the mapping framework's IDF-weighted word overlap (mapping-framework/scripts/candidates.py)
# ---------------------------------------------------------------------------


def tokens(text: str) -> list[str]:
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text or "")
    text = re.sub(r"[^A-Za-z0-9]+", " ", text)
    return [w.lower() for w in text.split() if len(w) > 2]


class BM25:
    """Okapi BM25 over tokenised documents; scores are normalised so the best hit is 1.0."""

    def __init__(self, docs: list[str], k1: float = 1.2, b: float = 0.75) -> None:
        self.docs = [Counter(tokens(d)) for d in docs]
        self.lengths = [sum(c.values()) for c in self.docs]
        self.avg = (sum(self.lengths) / len(self.lengths)) if self.lengths else 1.0
        df = Counter(w for c in self.docs for w in c)
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}
        self.index: dict[str, list[int]] = defaultdict(list)
        for i, c in enumerate(self.docs):
            for w in c:
                self.index[w].append(i)
        self.k1, self.b = k1, b

    def rank(self, text: str, top: int) -> list[tuple[int, float]]:
        scores: dict[int, float] = defaultdict(float)
        for w in set(tokens(text)):
            idf = self.idf.get(w)
            if idf is None:
                continue
            for i in self.index[w]:
                tf = self.docs[i][w]
                norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg)
                scores[i] += idf * tf * (self.k1 + 1) / (tf + norm)
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])[:top]
        best = ranked[0][1] if ranked else 1.0
        return [(i, sc / best) for i, sc in ranked]


def load_enriched(path: Path) -> dict[str, dict]:
    return json.loads(path.read_text()) if path.exists() else {}


def enriched_text(key: str, base: str, enriched: dict[str, dict]) -> str:
    """Retrieval text: the base text plus the cached expansion, synonyms and definition when they exist."""
    e = enriched.get(key)
    if not e:
        return base
    extra = [e.get("expanded", ""), " ".join(e.get("synonyms", [])), e.get("definition", "")]
    return " ".join([base] + [x for x in extra if x])


# ---------------------------------------------------------------------------
# Verum targets on :3011
# ---------------------------------------------------------------------------


def verum_targets() -> tuple[dict[str, str], list[Candidate]]:
    """Term descriptions and every Verum attribute, without imported proposals."""
    with _pg("auto_ontology_verum") as conn:
        terms = dict(conn.execute("select name, coalesce(description, '') from term").fetchall())
        rows = conn.execute(
            "select langchain_metadata->>'term_name', langchain_metadata->>'name', content from vdb.semantic_layer "
            "where label = 'ColumnAttribute' and " + PROPOSAL_FILTER
        ).fetchall()
    return terms, [Candidate(t, n, _description(c), 0.0) for t, n, c in rows]


def domain_label(term: str, domains: dict[str, list[str]]) -> str:
    chain, dom = domains.get(term, ["", ""])
    return f"{chain}/{dom.removeprefix('domain-')}" if chain else ""


def write_targets_csv(terms: dict[str, str], attrs: list[Candidate], domains: dict[str, list[str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["target_id", "kind", "domain", "entity", "attribute", "description"])
        for name, desc in sorted(terms.items()):
            w.writerow([name, "entity", domain_label(name, domains), name, "", desc[:400]])
        for a in sorted(attrs, key=lambda a: a.label):
            w.writerow([a.label, "attribute", domain_label(a.term, domains), a.term, a.attribute, a.description])


# ---------------------------------------------------------------------------
# Packets
# ---------------------------------------------------------------------------


def write_slices(items: list, n: int, folder: Path, rules: str) -> None:
    (folder / "packets").mkdir(parents=True, exist_ok=True)
    (folder / "decisions").mkdir(exist_ok=True)
    for old in glob.glob(str(folder / "packets" / "slice-*.json")):
        Path(old).unlink()
    for i, part in enumerate(slices(items, n), 1):
        (folder / "packets" / f"slice-{i:02d}.json").write_text(json.dumps(part, indent=1))
    (folder / "rules.txt").write_text(rules)
    print(f"{len(items)} packets in {n} slices -> {folder / 'packets'}")


def read_decisions(folder: Path) -> dict[str, dict]:
    out = {}
    for path in sorted(glob.glob(str(folder / "decisions" / "*.jsonl"))):
        for line in Path(path).read_text().splitlines():
            if line.strip():
                item = json.loads(line)
                out[item["key"]] = item
    return out


def term_line(i: int, name: str, terms: dict[str, str], domains: dict[str, list[str]]) -> str:
    return f"[{i}] {name} ({domain_label(name, domains)}): {terms.get(name, '')[:220]}"


def stage1_candidates(tables: list[Table], pass_: str, terms: dict[str, str], source: Source) -> list[list[str]]:
    """Up to 20 Verum term names per table."""
    if pass_ == "a":
        from dataclasses import replace

        from auto_ontology.utils.embedding import embed_texts, get_embed_params

        params = replace(get_embed_params(), inference_batch_size=32, nim_http_max_concurrent=8)
        vectors = embed_texts([table_text(t, source) for t in tables], params, "query")
        return [[c.term for c in hits] for hits in retrieve(vectors, k=20, label="Term")]
    enriched = load_enriched(VERUM_ENRICHED)
    names = sorted(terms)
    index = BM25([enriched_text(n, f"{n} {terms[n][:300]}", enriched) for n in names])
    cols = load_enriched(source.out / "columns-enriched.json")
    return [[names[i] for i, _ in index.rank(enriched_text(t.name, f"{t.entity} {t.entity} {t.description}", cols), SHORTLIST_TERMS)]
            for t in tables]


def column_query(c: Column, enriched: dict[str, dict]) -> str:
    return enriched_text(c.key, f"{c.field.split('.')[-1]} {c.description}", enriched)


def stage2_candidates(
    t: Table, matched: list[str], pass_: str, attrs: list[Candidate], index: BM25 | None,
    knn: dict[str, list[Candidate]], per_column: int = PER_COLUMN, enriched: dict[str, dict] | None = None,
) -> list[Candidate]:
    """All attributes of the matched terms, plus each column's own top hits, best first, no repeats.
    A table with no matched term still gets a pool from its columns' own hits."""
    pool: dict[str, Candidate] = {}
    for a in attrs:
        if a.term in matched:
            pool.setdefault(a.label, a)
    for c in t.columns:
        if pass_ == "a":
            hits = knn.get(c.key, [])[:per_column]
        else:
            hits = [attrs[i] for i, _ in index.rank(column_query(c, enriched or {}), per_column)]
        for h in hits:
            pool.setdefault(h.label, h)
    return sorted(pool.values(), key=lambda a: (a.term not in matched, a.label))


def second_chance_pool(
    t: Table, attrs: list[Candidate], index: BM25 | None, per_column: int = SECOND_CHANCE, exclude: set[str] = frozenset(),
    knn: dict[str, list[Candidate]] | None = None, enriched: dict[str, dict] | None = None,
) -> dict[str, list[str]]:
    """Per column, the next *per_column* candidates beyond the table pool, as candidate lines."""
    out = {}
    for c in t.columns:
        if knn is not None:
            hits = knn.get(c.key, [])
        else:
            hits = [attrs[i] for i, _ in index.rank(column_query(c, enriched or {}), per_column + len(exclude))]
        extra = [a for a in hits if a.label not in exclude][:per_column]
        if extra:
            out[c.key] = [f"[{i}] {a.label}: {a.description[:160]}" for i, a in enumerate(extra)]
    return out


def resolve_match(m: dict, candidates: list[str], known: set[str] | None = None) -> str | None:
    """A judge's match: a shortlist index, or (pass B, after searching the target list) a term name."""
    if m.get("predicate") == "NONE":
        return None
    i = m.get("target")
    if isinstance(i, int) and 0 <= i < len(candidates):
        return candidates[i]
    name = m.get("term")
    return name if known and name in known else None


def matched_terms(decision: dict, candidates: list[str], known: set[str] | None = None) -> list[str]:
    out = []
    for m in decision.get("matches") or []:
        name = resolve_match(m, candidates, known)
        if name and name not in out:
            out.append(name)
    return out


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def _load(source: Source) -> tuple[list[Table], dict[str, str], list[Candidate], dict[str, list[str]]]:
    with open(source.out / "columns.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    tables = load_tables(rows, source.codes())
    attach_compiled(tables, source.app_db)
    terms, attrs = verum_targets()
    return tables, terms, attrs, json.loads(DOMAINS.read_text())


def attach_compiled(tables: list[Table], app_db: str) -> None:
    """Auto-Ontology's own compile of the source on its clone (*app_db*): term per table, attribute per column."""
    by_key = {c.key: c for t in tables for c in t.columns}
    per_table: dict[str, Counter] = defaultdict(Counter)
    with _pg(app_db) as conn:
        for tbl, col, attr, desc, term in conn.execute(
            """select t.name, c.name, a.name, a.description, a.term_name
               from catalog_column c join catalog_table t on t.id = c.table_id
               join column__has_attribute h on h.column_id = c.id
               join column_attribute a on a.id = h.attribute_id"""
        ):
            per_table[tbl][term] += 1
            c = by_key.get(f"{tbl}.{col}")
            if c and not c.compiled:
                c.compiled = f"attribute '{attr}' of term '{term}': {desc or ''}".strip()
        descriptions = dict(conn.execute("select name, coalesce(description, '') from term").fetchall())
    for t in tables:
        t.compiled_terms = [f"{n} - {descriptions.get(n, '')[:160]}" for n, _ in per_table[t.name].most_common(2)]


def _rules(text: str, source: Source, pass_: str) -> str:
    extra = PASS_B_EXTRA.format(targets=(source.out / "pass-b/targets.csv").resolve())
    return text + ("\n\n" + extra if pass_ == "b" else "")


def stage1_export(source: Source, pass_: str, n: int) -> None:
    tables, terms, attrs, domains = _load(source)
    folder = source.out / f"pass-{pass_}" / "stage1"
    if pass_ == "b":
        write_targets_csv(terms, attrs, domains, source.out / "pass-b" / "targets.csv")
    candidates = stage1_candidates(tables, pass_, terms, source)
    packets = [
        {"key": t.name, "element": table_text(t, source),
         "candidates": [term_line(i, c, terms, domains) for i, c in enumerate(cands)]}
        for t, cands in zip(tables, candidates)
    ]
    (folder).mkdir(parents=True, exist_ok=True)
    (folder / "candidates.json").write_text(json.dumps({t.name: c for t, c in zip(tables, candidates)}))
    write_slices(packets, n, folder, _rules(stage1_rules(source), source, pass_))


def sample_columns(packets: list[dict], tables: set[str] | frozenset[str], every: int) -> list[dict]:
    """Packets of the named tables keep every *every*-th column (deterministic); other packets are unchanged."""
    out = []
    for p in packets:
        if p["table"] in tables and every > 1:
            note = f"\n(This table is sampled: every {every}th column is judged.)"
            p = {**p, "context": p["context"] + note, "columns": p["columns"][::every]}
        out.append(p)
    return out


def split_wide(packets: list[dict], max_columns: int) -> list[dict]:
    """A table wider than *max_columns* becomes several packets with the same table, context and candidates."""
    out = []
    for p in packets:
        cols = p["columns"]
        parts = [cols[i:i + max_columns] for i in range(0, len(cols), max_columns)] or [cols]
        for k, part in enumerate(parts, 1):
            note = f"\n(Columns part {k} of {len(parts)} of this table.)" if len(parts) > 1 else ""
            out.append({**p, "context": p["context"] + note, "columns": part})
    return out


def stage2_export(source: Source, pass_: str, n: int) -> None:
    tables, terms, attrs, domains = _load(source)
    base = source.out / f"pass-{pass_}"
    cands1 = json.loads((base / "stage1" / "candidates.json").read_text())
    decisions = read_decisions(base / "stage1")
    # Every table with columns is judged; a table with no stage-1 term gets candidates from its columns alone.
    todo = [(t, matched_terms(decisions.get(t.name, {}), cands1.get(t.name, []), set(terms))) for t in tables if t.columns]
    knn: dict[str, list[Candidate]] = {}
    index = None
    enriched = load_enriched(source.out / "columns-enriched.json")
    if pass_ == "a":
        from dataclasses import replace

        from auto_ontology.utils.embedding import embed_texts, get_embed_params

        cols = [(c, t) for t, _ in todo for c in t.columns]
        params = replace(get_embed_params(), inference_batch_size=32, nim_http_max_concurrent=8)
        vectors = embed_texts([column_text(c, t) for c, t in cols], params, "query")
        for (c, _), hits in zip(cols, retrieve(vectors, k=KNN_WIDE)):
            knn[c.key] = hits
    else:
        verum = load_enriched(VERUM_ENRICHED)
        index = BM25([enriched_text(a.label, f"{a.term} {a.attribute} {a.description[:200]}", verum) for a in attrs])
    packets, pools = [], {}
    for t, matched in todo:
        pool = stage2_candidates(t, matched, pass_, attrs, index, knn, enriched=enriched)
        pools[t.name] = [a.label for a in pool]
        labels = {a.label for a in pool}
        second = second_chance_pool(t, attrs, index, exclude=labels, enriched=enriched,
                                    knn={k: v[PER_COLUMN:] for k, v in knn.items()} if pass_ == "a" else None)
        note = f"Matched Verum terms: {', '.join(matched)}" if matched else \
            "This table matched no Verum term in stage 1; the candidates come from column retrieval only."
        packets.append({
            "table": t.name,
            "context": table_text(t, source).split("\n")[0] + "\n" + note,
            "candidates": [f"[{i}] {a.label}: {a.description[:160]}" for i, a in enumerate(pool)],
            "columns": [{"key": c.key, "element": column_text(c, t).split("\n", 1)[0]
                         + ("\n" + column_text(c, t).split("\n")[-1] if c.compiled else "")} for c in t.columns],
            "second_chance": second,
        })
    folder = base / "stage2"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "candidates.json").write_text(json.dumps(pools))
    # Balance slices by column count, not table count; split very wide tables so no packet outgrows a judge.
    packets = split_wide(sample_columns(packets, source.sampled, source.sample_every), MAX_PACKET_COLUMNS)
    packets.sort(key=lambda p: -len(p["columns"]))
    bins: list[list[dict]] = [[] for _ in range(n)]
    loads = [0] * n
    for p in packets:
        i = loads.index(min(loads))
        bins[i].append(p)
        loads[i] += len(p["columns"])
    (folder / "packets").mkdir(parents=True, exist_ok=True)
    (folder / "decisions").mkdir(exist_ok=True)
    for old in glob.glob(str(folder / "packets" / "slice-*.json")):
        Path(old).unlink()
    for i, part in enumerate(bins, 1):
        (folder / "packets" / f"slice-{i:02d}.json").write_text(json.dumps(part, indent=1))
    (folder / "rules.txt").write_text(_rules(stage2_rules(source), source, pass_))
    print(f"{len(packets)} tables, {sum(loads)} columns in {n} slices (columns per slice {min(loads)}-{max(loads)})")


def assemble(source: Source, pass_: str) -> None:
    tables, terms, attrs, domains = _load(source)
    base = source.out / f"pass-{pass_}"
    cands1 = json.loads((base / "stage1" / "candidates.json").read_text())
    d1 = read_decisions(base / "stage1")
    with open(base / "tables.tsv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["table", "entity", "bucket", "terms", "predicates", "confidences", "justification"])
        for t in tables:
            d = d1.get(t.name, {})
            ms = [(m, resolve_match(m, cands1.get(t.name, []), set(terms))) for m in d.get("matches") or []]
            ms = [(m, name) for m, name in ms if name]
            w.writerow([t.name, t.entity, t.bucket or d.get("bucket", ""), ";".join(name for _, name in ms),
                        ";".join(m["predicate"] for m, _ in ms), ";".join(f"{m.get('confidence', 0):.2f}" for m, _ in ms),
                        str(d.get("justification", "")).replace("\t", " ").replace("\n", " ")])
    pools = json.loads((base / "stage2" / "candidates.json").read_text()) if (base / "stage2" / "candidates.json").exists() else {}
    d2 = read_decisions(base / "stage2")
    labels = {a.label for a in attrs}
    rows, invalid = [], 0
    for t in tables:
        pool = pools.get(t.name)
        for c in t.columns:
            d = d2.get(c.key)
            if pool is None:
                predicate, target, conf, cls, why = "NONE", "", 0.0, "C5", "Table has no matching Verum term (stage 1)."
            elif d is None:
                continue
            else:
                try:
                    md = MappingDecision(**{k: d[k] for k in MappingDecision.model_fields if k in d})
                except ValueError:
                    invalid += 1
                    continue
                in_pool = md.target is not None and 0 <= md.target < len(pool)
                # Pass B judges may name a target found by searching the full target list.
                target = pool[md.target] if in_pool else d.get("target_label") if d.get("target_label") in labels else ""
                ok = bool(target) and md.predicate != "NONE"
                predicate = md.predicate if ok else "NONE"
                target = target if ok else ""
                conf = 0.0 if (md.not_observed and not ok) else md.confidence
                cls = md.construct_class
                why = ("NOT OBSERVED: " if md.not_observed and not ok else "") + md.justification
            rows.append({
                "standard": source.standard, "subject_id": c.field, "subject_label": c.key,
                "predicate_id": predicate, "object_label": target, "confidence": f"{conf:.2f}",
                "construct_class": cls, "domain": domain_label(target.split(".")[0], domains) if target else "",
                "table": t.name, "kind": c.kind, "evidence": d.get("evidence", "") if d else "",
                "justification": why.replace("\t", " ").replace("\n", " "),
                "shortlist_rank": str(d.get("shortlist_rank") or "") if d and target else "",
                "second_chance": "yes" if d and "second-chance" in str(d.get("evidence", "")) and target else "",
            })
    with open(base / "mapping.tsv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    judged = sum(1 for t in tables if t.name in pools for _ in t.columns)
    mapped = sum(r["predicate_id"] != "NONE" for r in rows)
    print(f"pass {pass_}: tables decided {len(d1)}/{len(tables)}; columns {len(rows)} rows ({judged} judged, "
          f"{judged - sum(1 for r in rows if r['table'] in pools)} missing, {invalid} invalid); mapped {mapped}")
    print("predicates", Counter(r["predicate_id"] for r in rows).most_common())


def agreement(a: dict[str, str] | None, b: dict[str, str] | None) -> str:
    """How the two passes relate on one column."""
    am = bool(a) and a["predicate_id"] != "NONE"
    bm = bool(b) and b["predicate_id"] != "NONE"
    if am and bm:
        if a["object_label"] == b["object_label"]:
            return "agree-target"
        if a["object_label"].split(".")[0] == b["object_label"].split(".")[0]:
            return "agree-entity"
        return "disagree"
    if am:
        return "a-only"
    if bm:
        return "b-only"
    return "agree-none"


DIRECTIONAL = ("skos:narrowMatch", "skos:broadMatch")


def guard_predicate(pick: dict[str, str], other: dict[str, str] | None) -> tuple[str, str]:
    """exactMatch survives only when both passes chose the same target with exactMatch; otherwise it is downgraded
    to the direction a pass gave, else to relatedMatch. Other predicates are kept."""
    p = pick["predicate_id"]
    if p != "skos:exactMatch":
        return p, "kept"
    if other and other["predicate_id"] == "skos:exactMatch" and other["object_label"] == pick["object_label"]:
        return p, "kept"
    if other and other["predicate_id"] in DIRECTIONAL and other["object_label"] == pick["object_label"]:
        return other["predicate_id"], "downgraded-direction"
    return "skos:relatedMatch", "downgraded-related"


def reconcile(source: Source) -> None:
    """One row per judged column: both passes side by side, an agreement label, and the proposal to import."""
    passes = {}
    for p in ("a", "b"):
        with open(source.out / f"pass-{p}" / "mapping.tsv", encoding="utf-8") as fh:
            passes[p] = {r["subject_label"]: r for r in csv.DictReader(fh, delimiter="\t")}
    keys = sorted(set(passes["a"]) | set(passes["b"]))
    rows = []
    for k in keys:
        a, b = passes["a"].get(k), passes["b"].get(k)
        label = agreement(a, b)
        pick = a if label in ("agree-target", "agree-entity", "disagree", "a-only") else b if label == "b-only" else (a or b)
        other = b if pick is a else a
        note = {
            "agree-target": "Both passes agree.",
            "agree-entity": f"Pass B chose another attribute of the same term: {other['object_label'] if other else ''}.",
            "disagree": f"Pass B disagrees: {other['object_label'] if other else ''}.",
            "a-only": "Only pass A (Auto-Ontology retrieval) mapped this.",
            "b-only": "Only pass B (mapping framework) mapped this.",
            "agree-none": "Neither pass found a target.",
        }[label]
        row = dict(pick)
        row["predicate_id"], row["guard_action"] = guard_predicate(pick, other)
        row["agreement"] = label
        row["a_target"] = a["object_label"] if a else ""
        row["a_confidence"] = a["confidence"] if a else ""
        row["b_target"] = b["object_label"] if b else ""
        row["b_confidence"] = b["confidence"] if b else ""
        row["justification"] = f"{note} {pick['justification']}".strip()
        rows.append(row)
    with open(source.out / "mapping.tsv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print(Counter(r["agreement"] for r in rows).most_common())


if __name__ == "__main__":
    source, command = SOURCES[sys.argv[1]], sys.argv[2]
    if command == "reconcile":
        reconcile(source)
    elif command == "stage1-export":
        stage1_export(source, sys.argv[3], int(sys.argv[4]))
    elif command == "stage2-export":
        stage2_export(source, sys.argv[3], int(sys.argv[4]))
    elif command == "assemble":
        assemble(source, sys.argv[3])
