// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/** A Term, ColumnAttribute or SqlAttribute; `term_id` is the Term whose page shows an attribute. */
export type EnrichedNode = { id: string; name: string | null; term_id?: string | null };

export type EnrichedTable = {
	id: string;
	name: string | null;
	schema_id: string | null;
	database_id: string | null;
};

export type EnrichedColumn = EnrichedTable & { table_id: string | null; table_name: string | null };

/** The pages a Supplement's digest enriched, each list ordered by name. */
export type SupplementEnrichment = {
	supplement_id: string;
	terms: EnrichedNode[];
	column_attributes: EnrichedNode[];
	sql_attributes: EnrichedNode[];
	tables: EnrichedTable[];
	columns: EnrichedColumn[];
};

export type EnrichmentLink = { label: string; href: string };
export type EnrichmentGroup = { title: string; links: EnrichmentLink[] };

export type SupplementLinksProps = {
	name: string;
	groups: EnrichmentGroup[];
	/** Undefined while that is not known. */
	digested: boolean | undefined;
};
