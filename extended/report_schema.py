# ABOUTME: Analyses a source -> Verum mapping: Verum coverage by domain, source gaps by table bucket, pass agreement.
# ABOUTME: Writes out/<source>/report/analysis.json, rows.json and index.html (from report/schema.html).
# SPDX-License-Identifier: Apache-2.0
"""Usage (from nvidia-verum/, after map_schema.py <source> reconcile):

    uv run --project .. --env-file .env python report_schema.py <source>
"""

from __future__ import annotations

import csv
import html
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from map_schema import DOMAINS, SOURCES
from report_mapping import confidence_band

# Verum domains a policy administration system is expected to touch.
POLICY_ADMIN_DOMAINS = {
    "primary/product", "primary/underwriting", "primary/contract", "primary/party", "primary/distribution",
    "primary/agency-management", "primary/exposure", "primary/risk", "primary/customer-service",
}


def read_tsv(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def domain_of(term: str, domains: dict[str, list[str]]) -> str:
    chain, dom = domains.get(term, ["", ""])
    return f"{chain}/{dom.removeprefix('domain-')}" if chain else "unknown"


def table_terms(rows: list[dict[str, str]]) -> dict[str, list[str]]:
    return {r["table"]: [t for t in r["terms"].split(";") if t] for r in rows}


def verum_coverage(
    term_attrs: dict[str, int], domains: dict[str, list[str]], tables_a: dict[str, list[str]],
    tables_b: dict[str, list[str]], mapped: list[dict[str, str]],
) -> dict[str, dict]:
    """Per Verum domain: terms matched by a table, terms and attributes reached by a column."""
    by_table = set().union(*tables_a.values(), *tables_b.values())
    attr_hits: dict[str, set[str]] = defaultdict(set)
    for r in mapped:
        for target in {r["a_target"], r["b_target"]} - {""}:
            term, _, attr = target.partition(".")
            attr_hits[term].add(attr)
    out: dict[str, dict] = defaultdict(lambda: Counter())
    for term, n_attrs in term_attrs.items():
        c = out[domain_of(term, domains)]
        c["terms"] += 1
        c["attributes"] += n_attrs
        c["terms_matched_by_table"] += term in by_table
        c["terms_reached_by_column"] += bool(attr_hits.get(term))
        c["attributes_reached"] += len(attr_hits.get(term, ()))
    return {k: dict(v) for k, v in sorted(out.items())}


NOTES = [
    "Schema only: there are no PolicyCenter rows, so nothing was profiled. Matches rest on names, descriptions and types.",
    "Auto-Ontology's ingestion does not read Postgres column comments, so its own compile saw column names only. The judges saw the full dictionary descriptions.",
    "Platform bookkeeping columns (present on at least a quarter of tables, e.g. ID, PublicID, CreateTime, BranchValue) and foreign-key columns were counted but not mapped as attributes.",
    "A column is only judged in pass A or B if that pass first matched its table to a Verum term. Columns of unmatched tables count as gaps.",
    "Pass B's word-overlap shortlist was weak on this source; its judges found many terms by searching the full target list instead.",
    "Judges were Claude Sonnet sub-agents. Several wrote their decisions through small helper scripts and reused one reason for repeated slot columns; one slice set unlisted columns to no match with a table-level reason.",
    "Agreement between the passes is not correctness. Nothing here has had a human review; every proposal on :3011 is pending approval.",
    "PolicyCenter is policy administration. Low coverage of claims, billing, reinsurance, investment and regulatory domains is expected, not a defect.",
]


OMG_NOTES = [
    "Schema only: the OMG model has no rows, so nothing was profiled. Matches rest on names, the OMG definitions and types.",
    "Auto-Ontology's ingestion does not read Postgres column comments, so its own compile saw column names only. The judges saw the full OMG definitions.",
    "Foreign-key columns and surrogate *_Identifier keys were counted but not mapped as attributes; natural key parts (codes, begin and effective dates) were judged.",
    "Many OMG tables are subtypes that hold only their key (for example Person under Party). They can match a Verum term but have no columns to map.",
    "A column is only judged in pass A or B if that pass first matched its table to a Verum term. Columns of unmatched tables count as gaps.",
    "Buckets are OMG's own subject areas; an entity in several areas is counted under the first.",
    "Judges were Claude Sonnet sub-agents on the Claude subscription. Agreement between the passes is not correctness; every proposal on :3011 is pending approval.",
]


@dataclass(frozen=True)
class Report:
    """Page copy for one source. Step text may use {compiled_terms}, {compiled_attributes} and {verum_terms}."""

    title: str
    short: str
    source_line: str
    steps: list[str]
    focus: frozenset[str]
    focus_label: str
    bucket_note: str
    notes: list[str]
    reach_note: list[str] = field(default_factory=list)


_COMMON_STEPS = [
    "<b>Pass A, Auto-Ontology method.</b> For each table, vector search over Verum's embeddings on <code>:3011</code> found 20 candidate terms. Claude Sonnet sub-agents picked up to three terms per table. For tables with a match, each column was judged against the attributes of those terms plus its 8 nearest attributes.",
    "<b>Pass B, mapping framework method.</b> The same two stages, run blind to pass A, with the framework's word-overlap shortlist, the MAPPING-SPEC rules, and judges allowed to search the full Verum target list.",
    "<b>Reconcile.</b> The two passes were compared column by column.",
    "<b>Import.</b> Every column that either pass mapped was added to <code>:3011</code> as a pending attribute on its Verum term, with the agreement in its description. Nothing is certified.",
]

REPORTS = {
    "policycenter": Report(
        title="PolicyCenter on Verum", short="PolicyCenter",
        source_line="Schema only, no rows. Source: Guidewire PolicyCenter 10.0.3 data dictionary, converted to Postgres and run through NVIDIA Auto-Ontology. Built 13 Nov 2026.",
        steps=[
            "<b>Convert.</b> The PolicyCenter data dictionary (567 table pages) became a Postgres database, <code>guidewire_pc</code>: real primary and foreign keys, dictionary descriptions as column comments, typelist codes in the comments.",
            "<b>Auto-Ontology ingest and compile.</b> A separate clone on <code>:3013</code> ingested the database and ran Auto-Ontology's own semantic compile with Nemotron ({compiled_terms} terms, {compiled_attributes} attributes). The same database was connected to the Verum clone on <code>:3011</code> with compile off, so Verum's {verum_terms} terms stay as they were.",
            *_COMMON_STEPS,
        ],
        focus=frozenset(POLICY_ADMIN_DOMAINS), focus_label="Policy-admin",
        bucket_note="Each table was given a bucket by the pass A judges. Columns counted here exclude platform bookkeeping and foreign keys.",
        notes=NOTES,
    ),
    "claimcenter": Report(
        title="ClaimCenter on Verum", short="ClaimCenter",
        source_line="Schema only, no rows. Source: Guidewire ClaimCenter Cloud API OpenAPI specs (202603: Claim, Common, Admin and Composite APIs), converted to Postgres and run through NVIDIA Auto-Ontology. Built 17 Nov 2026.",
        steps=[
            "<b>Convert.</b> The ClaimCenter Cloud API specs became a Postgres database, <code>guidewire_cc</code>: one table per business entity after dropping API packaging and folding country and subtype variants, references as foreign keys, typelists as coded columns, money as amount plus currency, and every API field description as a column comment.",
            "<b>Auto-Ontology ingest and compile.</b> A separate clone on <code>:3015</code> ingested the database and ran Auto-Ontology's own semantic compile with Nemotron ({compiled_terms} terms, {compiled_attributes} attributes). The same database was connected to the Verum clone on <code>:3011</code> with compile off, so Verum's {verum_terms} terms stay as they were.",
            *_COMMON_STEPS,
        ],
        focus=frozenset({"primary/claim", "primary/party", "primary/contract", "primary/financial", "primary/risk",
                         "primary/exposure", "primary/fraud-detection", "primary/customer-service"}),
        focus_label="Claims core",
        reach_note=[
            "<b>Claims is where ClaimCenter lands.</b> 29 of Verum's 43 claim terms are reached by at least one column, the best domain coverage of any source mapped so far. The low attribute bars elsewhere are expected: ClaimCenter has 1,168 business columns against Verum's 9,240 attributes, and it does not model underwriting, product, reinsurance or regulatory reporting.",
            "<b>Much of the API is plumbing.</b> Search criteria, validation results, request contexts, localized values, roles, permissions, queues and holiday calendars have no business meaning for Verum. Most of the 56 unmatched tables are of this kind, and both passes rejected them.",
            "<b>Real gaps in Verum.</b> Both passes found no Verum term for a postal Address (cc_address and cc_claimaddress, 25 columns each), Document and its content, Phone number, ICD medical diagnosis codes, financial transaction line items, check recurrence and check sets, concurrent employment (workers' comp wages), and travel claims (trip segments and accommodation). Verum also has no contact details on its party terms: email, phone and tax identifiers were judged gaps throughout.",
        ],
        bucket_note="Buckets are the Cloud API each entity comes from. Columns counted here exclude foreign keys, ids and the currency half of money amounts.",
        notes=[
            "Schema only, and from the API rather than the database: the API exposes business fields and hides most physical bookkeeping, so this is a cleaner, smaller view than PolicyCenter's physical schema.",
            "Auto-Ontology's ingestion does not read Postgres column comments, so its own compile saw column names only. The judges saw the full API field descriptions.",
            "Arrays of entities (a claim's exposures, contacts and so on) are relationships held by the child entity, so they have no column of their own.",
            "Typelist columns name their typelist, but the API specs carry no code values, so judges did not see the codes.",
            "The rules say more than 10% exact matches means the judge is wrong. Several judges downgraded borderline exact matches to stay under that line (at least 12 columns, some with justifications still worded as exact), and one slice kept 17% exact. Read the predicate split as shaped by that rule.",
            "A column is only judged in pass A or B if that pass first matched its table to a Verum term. Columns of unmatched tables count as gaps.",
            "Judges were Claude Sonnet sub-agents on the Claude subscription. Agreement between the passes is not correctness; every proposal on :3011 is pending approval.",
        ],
    ),
    "billingcenter": Report(
        title="BillingCenter on Verum", short="BillingCenter",
        source_line="Schema only, no rows. Source: Guidewire BillingCenter Cloud API OpenAPI specs (202603: Billing, Common, Admin and Composite APIs), converted to Postgres and run through NVIDIA Auto-Ontology. Built 17 Nov 2026.",
        steps=[
            "<b>Convert.</b> The BillingCenter Cloud API specs became a Postgres database, <code>guidewire_bc</code>, with the same converter as ClaimCenter: one table per business entity after dropping API packaging and folding variants, references as foreign keys, typelists as coded columns, money as amount plus currency, and every API field description as a column comment.",
            "<b>Auto-Ontology ingest and compile.</b> A separate clone on <code>:3016</code> ingested the database and ran Auto-Ontology's own semantic compile with Nemotron ({compiled_terms} terms, {compiled_attributes} attributes). The same database was connected to the Verum clone on <code>:3011</code> with compile off, so Verum's {verum_terms} terms stay as they were.",
            *_COMMON_STEPS,
        ],
        focus=frozenset({"primary/financial", "primary/contract", "primary/agency-management", "primary/distribution",
                         "primary/party", "primary/customer-service"}),
        focus_label="Billing core",
        reach_note=[
            "<b>Financial and contract are where BillingCenter lands.</b> 11 of Verum's 17 financial terms and 10 contract terms are reached by a column. The most-used targets are CustomerPayment, Policy, CommissionTransaction, Customer, Invoice and PremiumInstalment. Low bars in claims, underwriting and reinsurance are expected: BillingCenter does not hold them.",
            "<b>Much of the API is administration.</b> Users, groups, roles, queues, holidays, localized values and search objects make up most of the Admin API's 50 tables. Both passes rejected them.",
            "<b>Real gaps in Verum.</b> Both passes found no Verum term for the agency-bill process (agency bill plans, agency cycle processes and promises, suspense promise items), charge patterns (how a premium is split into billable charges), unapplied funds, delinquency plan events and reasons, invoice item ordering, policy rewrites, and item-level financial events and reversals. Phone numbers, notes and documents are missing here too, as in ClaimCenter.",
        ],
        bucket_note="Buckets are the Cloud API each entity comes from. Columns counted here exclude foreign keys, ids and the currency half of money amounts.",
        notes=[
            "Schema only, and from the API rather than the database: the API exposes business fields and hides most physical bookkeeping.",
            "Auto-Ontology's ingestion does not read Postgres column comments, so its own compile saw column names only. The judges saw the full API field descriptions.",
            "Arrays of entities are relationships held by the child entity, so they have no column of their own. Typelist columns name their typelist but the specs carry no code values.",
            "Column judges were told to pick the predicate the evidence supports and not to adjust predicates to the 10% exact line (ClaimCenter's judges had trimmed exact matches to fit it). Exact matches here are 34 of 309 mapped columns (11%).",
            "The API has request-variant entities (Modifying* payment and promise objects) that repeat the fields of the entity they change; they map to the same Verum targets and inflate many-to-one counts.",
            "A column is only judged in pass A or B if that pass first matched its table to a Verum term. Columns of unmatched tables count as gaps.",
            "Judges were Claude Sonnet sub-agents on the Claude subscription. Agreement between the passes is not correctness; every proposal on :3011 is pending approval.",
        ],
    ),
    "contactmanager": Report(
        title="ContactManager on Verum", short="ContactManager",
        source_line="Schema only, no rows. Source: Guidewire ContactManager 10 entity metadata (.eti and .etx files, TrainingApp), converted to Postgres and run through NVIDIA Auto-Ontology. Built 17 Nov 2026.",
        steps=[
            "<b>Convert.</b> The ContactManager entity metadata became a Postgres database, <code>guidewire_ab</code>: one table per persistent entity, subtype and extension fields folded into their supertype's table as in Guidewire's own physical model, typelist codes in the column comments. 146 Guidewire platform tables (statistics, upgrade, bulk load, leases, queues, messaging) were left out, leaving 55 business tables.",
            "<b>Auto-Ontology ingest and compile.</b> A separate clone on <code>:3017</code> ingested the database and ran Auto-Ontology's own semantic compile with Nemotron ({compiled_terms} terms, {compiled_attributes} attributes). The same database was connected to the Verum clone on <code>:3011</code> with compile off, so Verum's {verum_terms} terms stay as they were.",
            *_COMMON_STEPS,
        ],
        focus=frozenset({"primary/party", "primary/customer-service", "primary/claim", "primary/agency-management",
                         "primary/distribution"}),
        focus_label="Party core",
        reach_note=[
            "<b>The low numbers are the finding.</b> ContactManager is a party model, and Verum has no generic party: it models roles (Customer, ThirdParty, Insured, ServiceProvider, ClaimExpert). So the central contact table (abcontact, the supertype of every person, company, place and vendor) only maps loosely to ServiceProvider or Customer, and 74 of its 98 business columns have no Verum attribute (both passes agree), and the platform contact table adds 38 more: emails, home, work, cell and fax phones, tax ID and tax status, gender, marital status, former name, licence number and state, dependants, occupation, employee number, preferred currency.",
            "<b>What does map</b> is where ContactManager touches a process Verum models: addresses to RiskLocation, notes and history to ClaimDiary, activities to ClaimActivity, interactions to CustomerInteraction, legal cases to LitigationRecord, vendor evaluations to AgencyReview, EFT data to PaymentInstruction, documents to PolicyDocument.",
            "<b>Real gaps in Verum.</b> Both passes found no Verum term for party-to-party relationships (abcontactcontact), bank accounts, official ids (tax and registration numbers), organisations, specialist services offered by vendors, contact tags and category scores, and exchange rates. Users, groups, roles, queues, holidays and business-week calendars are administration and should stay out.",
        ],
        bucket_note="Buckets are the ContactManager entity each table belongs to. Columns counted here exclude foreign keys and ids.",
        notes=[
            "Schema only, from entity metadata: no rows, no profiling. Matches rest on names, Guidewire's field descriptions, typelist codes and types.",
            "Auto-Ontology's ingestion does not read Postgres column comments, so its own compile saw column names only. The judges saw the descriptions and typelist codes.",
            "Subtypes (person, company, place, vendor kinds such as doctor, attorney, repair shop) share their supertype's table, so one ContactManager table often spans several Verum role terms.",
            "146 platform tables were left out by name pattern before conversion; they have no business meaning and are counted, not mapped.",
            "Column judges were told to pick the predicate the evidence supports and not to adjust predicates to the 10% exact line.",
            "A column is only judged in pass A or B if that pass first matched its table to a Verum term. Columns of unmatched tables count as gaps.",
            "Judges were Claude Sonnet sub-agents on the Claude subscription. Agreement between the passes is not correctness; every proposal on :3011 is pending approval.",
        ],
    ),
    "explore": Report(
        title="Explore on Verum", short="Explore",
        source_line="Schema only, no rows. Source: Guidewire Explore model data dictionaries (20 analytics models for Billing, Claims, Policy and Predict BIM, published June 2026), converted to Postgres and run through NVIDIA Auto-Ontology. Built 18 Nov 2026.",
        steps=[
            "<b>Convert.</b> The 20 Explore model dictionaries became a Postgres database, <code>guidewire_ex</code>: model columns grouped by their physical source table, one table per source table, with the business label, attribute-or-measure and description in each column comment. Formula columns (computed in the report model, no physical source) and report parameters were left out, and swapped table and column fields in the Billing dictionaries were corrected.",
            "<b>Auto-Ontology ingest and compile.</b> A separate clone on <code>:3018</code> ingested the database and ran Auto-Ontology's own semantic compile with Nemotron ({compiled_terms} terms, {compiled_attributes} attributes). The same database was connected to the Verum clone on <code>:3011</code> with compile off, so Verum's {verum_terms} terms stay as they were.",
            *_COMMON_STEPS,
        ],
        focus=frozenset({"primary/analytics", "primary/financial", "primary/claim", "primary/contract",
                         "primary/underwriting", "primary/agency-management"}),
        focus_label="Analytics core",
        reach_note=[
            "<b>More of Explore maps than of any vendor schema so far</b> (703 of 1,263 columns, both passes agreeing on 395), because Explore's columns carry business labels and descriptions written for report users. That is a property of the source, not a better method.",
            "<b>But Verum's analytics domain is barely touched:</b> 4 of its 22 analytics terms, 8 attributes. Explore's measures land on transactional terms instead (ClaimFile, ClaimReserveMovement, LossEvent, ClaimRecovery, WrittenPremium), mostly as related matches. Verum models the record-level facts and a few snapshots (KPISnapshot, ProfitabilitySegment, LossRatioAnalysis), but not the reporting grain Explore is built on: month-, quarter-, year- and inception-to-date measures, current versus prior period, and monthly status-activity counts.",
            "<b>What maps well:</b> claims (26 of 43 claim terms reached at column level, 84 attributes: claim, exposure, reserve movements, recoveries, catastrophe, handler), underwriting (17 terms: submissions, referrals, underwriting activity) and the policy contract.",
            "<b>Real gaps in Verum.</b> Both passes found nothing for workflow cycle-time measures (days and hours from draft to quote, bound and issued, and the conversion rates between them), claim segmentation (segment, tier, strategy), the underwriting company, branch and organisation dimensions, estimated and EBUR premium, and commission advances and agent outstanding reserves on the billing side.",
        ],
        bucket_note="Buckets are the Explore product each table belongs to. Columns counted here are all model columns with a physical source.",
        notes=[
            "Schema only, from the published model dictionaries: no rows, no profiling. Matches rest on column names, Explore's business labels and descriptions, and types.",
            "Auto-Ontology's ingestion does not read Postgres column comments, so its own compile saw physical column names only (often prefixed, such as cf_ for measures). The judges saw the business labels and descriptions.",
            "Explore columns carry business labels written for report users, which makes them easier to match than vendor schema columns. A higher match rate here reflects that, not a better method.",
            "Formula columns (210 in the dictionaries) were left out: they are computed inside the report model and have no physical source column.",
            "Column judges were told to pick the predicate the evidence supports and not to adjust predicates to the 10% exact line in the rules. Four of 16 still downgraded exact matches near that line (13, 3, 19 and 10 columns). Asked again, three judges restored 31 and kept 4 on stated evidence; the fourth gave a reason of extension for its 10 (for example incurred net of recoveries versus paid plus reserve) and was not asked again. Exact matches are therefore well above 10% here: 146 of the 703 mapped columns (21%), consistent with a source whose columns carry business labels.",
            "A column is only judged in pass A or B if that pass first matched its table to a Verum term. Columns of unmatched tables count as gaps.",
            "Judges were Claude Sonnet sub-agents on the Claude subscription. Agreement between the passes is not correctness; every proposal on :3011 is pending approval.",
        ],
    ),
    "insurancenow": Report(
        title="InsuranceNow on Verum", short="InsuranceNow",
        source_line="Schema only, no rows. Source: Guidewire InsuranceNow Cloud API OpenAPI models (2026.1, 640 schemas), converted to Postgres and run through NVIDIA Auto-Ontology. Built 18 Nov 2026.",
        steps=[
            "<b>Convert.</b> The InsuranceNow Cloud API models became a Postgres database, <code>guidewire_in</code>, with a converter for plain OpenAPI models: one table per entity after folding request, response, data, reference and copy variants of the same model, inline objects flattened one level, references to another entity as foreign keys, enum values in the column comments, and every field description as a column comment. List, error and search-criteria schemas were left out; 640 schemas became 519 tables.",
            "<b>Auto-Ontology ingest and compile.</b> A separate clone on <code>:3019</code> ingested the database and ran Auto-Ontology's own semantic compile with Nemotron ({compiled_terms} terms, {compiled_attributes} attributes). The same database was connected to the Verum clone on <code>:3011</code> with compile off, so Verum's {verum_terms} terms stay as they were.",
            *_COMMON_STEPS,
        ],
        focus=frozenset({"primary/contract", "primary/product", "primary/underwriting", "primary/claim", "primary/financial", "primary/party"}),
        focus_label="Suite core",
        reach_note=[
            "<b>Read the totals with the sampling in mind.</b> Five product-option tables (coverage, line, coverage item, GL class, building) hold 3,964 of InsuranceNow's 8,666 business columns. By decision they were judged on a 20% sample (every 5th column, 794 judged); the other 4,702 columns were judged in full. So 1,390 mapped columns come from 5,496 judged, not from 8,666, and the 3,170 unsampled columns count as gaps in the domain table below.",
            "<b>The sampled product options land on one attribute.</b> 295 of the 794 sampled option columns map, and 118 of those to Coverage.limitAmount, with Coverage.deductible, PolicyCoverage.deductible and Exclusion.perilExcluded next. InsuranceNow stores each product's limits, deductibles and exclusion forms as separate fields, and Verum has a single generic slot for each: the same missing coverage catalogue the PolicyCenter product model showed.",
            "<b>Claims and the policy contract map well.</b> 28 of 43 claim terms are reached at column level (110 attributes: claim file, payments, loss event, claimants), 19 of 35 contract terms (102 attributes), and 8 of 9 risk terms, through locations, insured items and occupancy.",
            "<b>Real gaps in Verum.</b> Both passes found no term for third-party data reports (MVR driving records, CLUE prior-loss reports, insurance and credit scores, BCEGS building-code grades, geographic hazard scores for flood, wildfire, hail and crime), driver profiles, licences and violations, and bank accounts. Templates, tasks, queues and UI configuration were also unmatched and should stay out.",
        ],
        bucket_note="Buckets are the API each table comes from. Columns counted here exclude foreign keys and ids.",
        notes=[
            "Schema only, from the published API specification: no rows, no profiling. Matches rest on names, the API's field descriptions, enum values and types.",
            "Auto-Ontology's ingestion does not read Postgres column comments, so its own compile saw column names only. The judges saw the descriptions and enum values.",
            "InsuranceNow keeps much of its product model as fields: coverage options, limits and exclusion forms for each product appear as individual columns. The five widest tables were judged on a deterministic 20% sample (every 5th column); their unsampled columns appear as gaps.",
            "The rules set no target share for any predicate, exact matches included; judges were told to pick the predicate the evidence supports.",
            "A column is only judged in pass A or B if that pass first matched its table to a Verum term. Columns of unmatched tables count as gaps.",
            "Judges were Claude Sonnet sub-agents on the Claude subscription. Agreement between the passes is not correctness; every proposal on :3011 is pending approval.",
        ],
    ),
    "socotra": Report(
        title="Socotra on Verum", short="Socotra",
        source_line="Schema only, no rows. Source: Socotra platform OpenAPI (2026.34) and legacy Swagger API models (1,089 schemas), converted to Postgres and run through NVIDIA Auto-Ontology. Built 18 Nov 2026.",
        steps=[
            "<b>Convert.</b> The Socotra API models (current OpenAPI and legacy Swagger) became a Postgres database, <code>socotra</code>, with a converter for plain OpenAPI models: one table per entity after folding request, response, data, reference and copy variants of the same model, inline objects flattened one level, references to another entity as foreign keys, enum values in the column comments, and every field description as a column comment. Event payloads, migration, list and error schemas were left out; 1,089 schemas became 708 tables.",
            "<b>Auto-Ontology ingest and compile.</b> A separate clone on <code>:3020</code> ingested the database and ran Auto-Ontology's own semantic compile with Nemotron ({compiled_terms} terms, {compiled_attributes} attributes). The same database was connected to the Verum clone on <code>:3011</code> with compile off, so Verum's {verum_terms} terms stay as they were.",
            *_COMMON_STEPS,
        ],
        focus=frozenset({"primary/contract", "primary/product", "primary/financial", "primary/claim", "primary/party", "primary/agency-management"}),
        focus_label="Core platform",
        reach_note=[
            "<b>Socotra's policy and billing core maps well.</b> 1,209 of 3,843 columns map (694 agreed by both passes), mostly onto the contract and financial domains: Invoice, Policy, Quote, CustomerPayment, PremiumInstalment, and the policy transactions Verum models one by one (endorsement, cancellation, reinstatement, renewal, lapse). 17 of 35 contract terms and 13 of 17 financial terms are reached at column level.",
            "<b>Exact matches are 45% of mapped columns</b> (541 of 1,209), the highest of any source, because this run had no target share and most of Socotra's mapped fields are identifiers, dates and amounts with a direct Verum counterpart (invoice id, quote id, cancellation date, due date). Treat the exact share as a property of the source plus the rule change, not of a better method.",
            "<b>Most unmatched tables are platform plumbing</b> (tenants, roles, credentials, aux data, anonymization, plugins, workflow jobs, delta files) and should stay out. The legacy Swagger API maps better (185 of 325 tables in both passes) than the current OpenAPI (104 of 383), which carries most of that plumbing.",
            "<b>Real gaps in Verum.</b> Both passes found no term for Socotra's finer billing mechanics: credit distribution and shortfall credits, write-off targets, excluded debits, charge reversals, billing holds and billing plans, delinquency events and the invoice lifecycle. Product configuration (exposure and peril definitions, data extensions) lands only loosely on InsuredPeril and InsuranceProduct, as with the PolicyCenter product model.",
        ],
        bucket_note="Buckets are the API each table comes from (Core API is the current OpenAPI, Legacy API the Swagger 2 API). Columns counted here exclude foreign keys and ids.",
        notes=[
            "Schema only, from the published API specification: no rows, no profiling. Matches rest on names, the API's field descriptions, enum values and types.",
            "Auto-Ontology's ingestion does not read Postgres column comments, so its own compile saw column names only. The judges saw the descriptions and enum values.",
            "Socotra's product-specific data (exposure and peril fields) lives in configurable data extensions, not in the API models, so the schema shows the platform frame rather than any one product.",
            "The rules set no target share for any predicate, exact matches included; judges were told to pick the predicate the evidence supports.",
            "A column is only judged in pass A or B if that pass first matched its table to a Verum term. Columns of unmatched tables count as gaps.",
            "Judges were Claude Sonnet sub-agents on the Claude subscription. Agreement between the passes is not correctness; every proposal on :3011 is pending approval.",
        ],
    ),
    "britecore": Report(
        title="BriteCore on Verum", short="BriteCore",
        source_line="Schema only, no rows. Source: BriteCore core 2.0.0, claims v1 and data 0.1 API models (467 schemas), converted to Postgres and run through NVIDIA Auto-Ontology. Built 18 Nov 2026.",
        steps=[
            "<b>Convert.</b> The BriteCore core, claims and data API models became a Postgres database, <code>britecore</code>, with a converter for plain OpenAPI models: one table per entity after folding request, response, data, reference and copy variants of the same model, inline objects flattened one level, references to another entity as foreign keys, enum values in the column comments, and every field description as a column comment. Per-operation request and response payloads of the core API (295 schemas) were left out; 467 schemas became 157 tables.",
            "<b>Auto-Ontology ingest and compile.</b> A separate clone on <code>:3021</code> ingested the database and ran Auto-Ontology's own semantic compile with Nemotron ({compiled_terms} terms, {compiled_attributes} attributes). The same database was connected to the Verum clone on <code>:3011</code> with compile off, so Verum's {verum_terms} terms stay as they were.",
            *_COMMON_STEPS,
        ],
        focus=frozenset({"primary/contract", "primary/product", "primary/claim", "primary/party", "primary/financial", "primary/agency-management"}),
        focus_label="Core suite",
        reach_note=[
            "<b>BriteCore splits into two halves.</b> The core API (32 tables) maps well: 24 to 28 of its tables find a Verum term and 261 columns map, onto Policy, Coverage, RiskObject, InsuredItem, RiskLocation, Customer and Intermediary. The claims API (119 tables) maps less than half (44 tables in both passes), because most of its tables are small reference lists.",
            "<b>Claims reference lists have nowhere to go.</b> Claim status, claim type, exposure status, status-change reasons, fault types, injury types, injured body parts, injury nature and diagnosis codes are each a table of codes. Verum has no code-list construct (the value stage for PolicyCenter showed the same), so these become gaps rather than value domains.",
            "<b>What maps well on claims:</b> 20 of 43 claim terms are reached at column level (99 attributes): claims, payments, reserves and reserve movements, handlers, activities, third parties.",
            "<b>Real gaps in Verum.</b> Both passes found no term for injury and medical detail (body part, nature of injury, diagnosis codes), mortgagees, contact phones and emails (the party layer again, now a fifth source), document folders and attachments, audit logs, and BriteCore's configurable enum groups and values.",
        ],
        bucket_note="Buckets are the API each table comes from. Columns counted here exclude foreign keys and ids.",
        notes=[
            "Schema only, from the published API specification: no rows, no profiling. Matches rest on names, the API's field descriptions, enum values and types.",
            "Auto-Ontology's ingestion does not read Postgres column comments, so its own compile saw column names only. The judges saw the descriptions and enum values.",
            "Most of the core API is operation payloads, which were left out, so BriteCore's policy side is thinner here than its claims side.",
            "The rules set no target share for any predicate, exact matches included; judges were told to pick the predicate the evidence supports.",
            "A column is only judged in pass A or B if that pass first matched its table to a Verum term. Columns of unmatched tables count as gaps.",
            "Judges were Claude Sonnet sub-agents on the Claude subscription. Agreement between the passes is not correctness; every proposal on :3011 is pending approval.",
        ],
    ),
    "omg-pc": Report(
        title="OMG P&C on Verum", short="OMG P&C",
        source_line="Schema only, no rows. Source: OMG Property and Casualty logical data model 1.0 (SQL Server DDL and XMI definitions), converted to Postgres and run through NVIDIA Auto-Ontology. Built 17 Nov 2026.",
        steps=[
            "<b>Convert.</b> The OMG SQL Server DDL (199 tables) became a Postgres database, <code>omg_pc</code>: real primary and foreign keys, and every entity and attribute definition from the OMG XMI as table and column comments.",
            "<b>Auto-Ontology ingest and compile.</b> A separate clone on <code>:3014</code> ingested the database and ran Auto-Ontology's own semantic compile with Nemotron ({compiled_terms} terms, {compiled_attributes} attributes). The same database was connected to the Verum clone on <code>:3011</code> with compile off, so Verum's {verum_terms} terms stay as they were.",
            *_COMMON_STEPS,
        ],
        focus=frozenset(POLICY_ADMIN_DOMAINS - {"primary/customer-service"} | {"primary/claim", "primary/financial"}),
        focus_label="P&C core",
        bucket_note="Buckets are OMG's own subject areas. Columns counted here exclude foreign keys and surrogate identifiers.",
        notes=OMG_NOTES,
        reach_note=[
            "<b>Why the numbers are low.</b> Attribute reach is capped by the source, not only by Verum. OMG has 204 business columns against Verum's 9,240 attributes, so even a perfect mapping would reach about 2%. 133 of 199 OMG tables have no business columns at all: they are supertype/subtype tables holding only keys (Person under Party, Fee under Money). They can match a Verum term but give no column to map.",
            "<b>Verum covers more than OMG.</b> About half of Verum's terms sit in domains OMG does not model: reinsurance, regulatory, compliance, analytics, model governance, fraud, investment. Of the P&amp;C-core terms nothing reached, 18 are life and health products and 18 are London-market or EU-distribution constructs (coverholders, line slips, PRIIPs KIDs). OMG cannot reach them by design.",
            "<b>The two models are cut differently.</b> OMG is generic: one Party with roles, one Agreement, Money and Event supertypes. Verum is role- and process-specific: Customer, ThirdParty and Insured rather than Party; ClaimNotification, ClaimReserveMovement and ClaimClosure rather than a generic claim event. A generic OMG table often maps only as broad or related to several specific Verum terms.",
            "<b>Real gaps in Verum.</b> Both passes independently found no Verum term for: Account; Line of Business and Insurance Class; internal organisation (organisation unit, department, branch and regional office, staff position and assignment); Household; Party Relationship; Communication Identity; generic Person and Organization; Company as the insuring entity; Product License; Coverage Limit Type. Existing terms also lack common attributes, e.g. Customer has no middle name, gender or birthplace, and RiskObject has no vehicle make, model or year. See the extension candidates for the full list.",
        ],
    ),
}


def build_page(report: Report, counts: dict[str, int], analysis: dict, rows: list[dict]) -> str:
    page = {"title": report.title, "short": report.short, "source_line": report.source_line,
            "steps": [s.format(**{k: f"{v:,}" for k, v in counts.items()}) for s in report.steps],
            "focus_label": report.focus_label, "bucket_note": report.bucket_note, "reach_note": report.reach_note}
    data = {"analysis": analysis, "rows": rows, "focus": sorted(report.focus), "notes": report.notes, "page": page}
    html_page = Path("report/schema.html").read_text().replace("__TITLE__", html.escape(report.title))
    return html_page.replace("__DATA__", json.dumps(data).replace("</", "<\\/"))


def main(name: str) -> None:
    import psycopg  # noqa: F401  (imported for the connection helper below)

    from map_standards import PROPOSAL_FILTER, _pg

    report, out = REPORTS[name], SOURCES[name].out
    domains = json.loads(DOMAINS.read_text())
    with _pg(SOURCES[name].app_db) as conn:
        counts = {"compiled_terms": conn.execute("select count(*) from term").fetchone()[0],
                  "compiled_attributes": conn.execute("select count(*) from column_attribute").fetchone()[0]}
    with _pg("auto_ontology_verum") as conn:
        term_attrs = dict(conn.execute(
            "select langchain_metadata->>'term_name', count(*) from vdb.semantic_layer where label = 'ColumnAttribute' and "
            + PROPOSAL_FILTER + " group by 1"
        ).fetchall())
        for (name,) in conn.execute("select name from term").fetchall():
            term_attrs.setdefault(name, 0)
    with open(out / "columns.csv", encoding="utf-8") as fh:
        lineage = list(csv.DictReader(fh))
    ta, tb = read_tsv(out / "pass-a" / "tables.tsv"), read_tsv(out / "pass-b" / "tables.tsv")
    tables_a, tables_b = table_terms(ta), table_terms(tb)
    bucket = {r["table"]: r["bucket"] or "unbucketed" for r in ta}
    rows = read_tsv(out / "mapping.tsv")
    mapped = [r for r in rows if r["agreement"] != "agree-none"]
    business_by_table = Counter(
        r["table"] for r in lineage if r["platform"] != "yes" and r["kind"] not in ("key", "foreign key")
    )

    per_bucket: dict[str, Counter] = defaultdict(Counter)
    for t in bucket:
        c = per_bucket[bucket[t]]
        c["tables"] += 1
        c["business_columns"] += business_by_table[t]
        c["tables_matched_a"] += bool(tables_a.get(t))
        c["tables_matched_b"] += bool(tables_b.get(t))
        c["tables_matched_both"] += bool(tables_a.get(t)) and bool(tables_b.get(t))
    for r in mapped:
        per_bucket[bucket.get(r["table"], "unbucketed")]["columns_mapped"] += 1

    unmatched = sorted(
        ({"table": t, "entity": next((r["entity"] for r in ta if r["table"] == t), ""), "bucket": bucket[t],
          "business_columns": business_by_table[t]}
         for t in bucket if not tables_a.get(t) and not tables_b.get(t) and bucket[t] != "platform-and-system"),
        key=lambda x: -x["business_columns"],
    )
    cov = verum_coverage(term_attrs, domains, tables_a, tables_b, mapped)
    hit_terms = Counter(r["object_label"].split(".")[0] for r in mapped if r["object_label"])
    focus_terms_missed = sorted(
        t for t in term_attrs
        if domain_of(t, domains) in report.focus
        and t not in set().union(*tables_a.values(), *tables_b.values()) and not hit_terms.get(t)
    )
    analysis = {
        "source": {
            "tables": len(bucket),
            "columns": len(lineage),
            "platform_columns": sum(r["platform"] == "yes" for r in lineage),
            "platform_names": sorted({r["source_name"] for r in lineage if r["platform"] == "yes"}),
            "foreign_keys": sum(r["kind"] == "foreign key" and r["platform"] != "yes" for r in lineage),
            "business_columns": sum(business_by_table.values()),
            "tables_matched": {"a": sum(bool(v) for v in tables_a.values()), "b": sum(bool(v) for v in tables_b.values()),
                               "both": sum(bool(tables_a.get(t)) and bool(tables_b.get(t)) for t in bucket),
                               "either": sum(bool(tables_a.get(t)) or bool(tables_b.get(t)) for t in bucket)},
            "per_bucket": {k: dict(v) for k, v in sorted(per_bucket.items(), key=lambda kv: -kv[1]["tables"])},
            "unmatched_tables": unmatched[:40],
        },
        "passes": {p: {"mapped": sum(bool(r[f"{p}_target"]) for r in rows)} for p in ("a", "b")},
        "agreement": Counter(r["agreement"] for r in rows).most_common(),
        "predicates": Counter(r["predicate_id"] for r in mapped).most_common(),
        "construct_classes": Counter(r["construct_class"] for r in rows).most_common(),
        "confidence_bands": Counter(confidence_band(float(r["confidence"] or 0)) for r in mapped).most_common(),
        "verum": {
            "terms": len(term_attrs),
            "attributes": sum(term_attrs.values()),
            "by_domain": cov,
            "top_terms": hit_terms.most_common(20),
            "focus_terms_missed": focus_terms_missed,
        },
    }
    counts["verum_terms"] = len(term_attrs)
    rep = out / "report"
    rep.mkdir(parents=True, exist_ok=True)
    (rep / "analysis.json").write_text(json.dumps(analysis, indent=1))
    keep = ("subject_label", "subject_id", "table", "kind", "predicate_id", "object_label", "confidence",
            "construct_class", "domain", "agreement", "a_target", "a_confidence", "b_target", "b_confidence", "justification")
    slim = [{k: r.get(k, "") for k in keep} for r in rows]
    (rep / "rows.json").write_text(json.dumps(slim))
    (rep / "index.html").write_text(build_page(report, counts, analysis, slim))
    print(json.dumps({k: analysis[k] for k in ("agreement", "predicates")}, indent=1))
    print("tables matched", analysis["source"]["tables_matched"])


if __name__ == "__main__":
    main(sys.argv[1])
