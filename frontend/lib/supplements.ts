// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { SupplementEnrichment } from '@/api/settings';
import type { SupplementNote } from '@/types/terms';

type SupplementText = { name: string; description: string };

/**
 * What a save writes over `current`: the string fields of `body` among `name`
 * and `description`, and empty digests when the text the compile digests,
 * `name: description`, changes, so every database's next semantic compile
 * digests the new text. Saving the same text keeps the digests.
 */
export const supplementEdit = (
	current: SupplementText,
	body: Record<string, unknown>,
): Partial<SupplementText> & { digests?: Record<string, never> } => {
	const edit: Partial<SupplementText> = {};
	if (typeof body.name === 'string') edit.name = body.name;
	if (typeof body.description === 'string') edit.description = body.description;
	const next = { ...current, ...edit };
	const changed = next.name !== current.name || next.description !== current.description;
	return changed ? { ...edit, digests: {} } : edit;
};

/**
 * The notes as a "Notes from Supplements" card shows them: each headed by its
 * Supplement, and by the table it is on when it is a Term's note.
 */
export const supplementNoteItems = (notes: SupplementNote[]): { label: string; text: string }[] =>
	notes.map((note) => ({
		label: [note.supplement_name ?? 'Deleted Supplement', note.table_name]
			.filter(Boolean)
			.join(' · '),
		text: note.text,
	}));

export type EnrichmentLink = { label: string; href: string };
export type EnrichmentGroup = { title: string; links: EnrichmentLink[] };

const focusUrl = (page: string, focusId: string): string =>
	`${page}?focus=${encodeURIComponent(focusId)}`;

/** A catalog node's page; null when its chain of ids has a gap, rather than an ancestor's page. */
const catalogPath = (...ids: (string | null | undefined)[]): string | null =>
	ids.some((id) => id == null || id === '') ? null : focusUrl('/data', ids.join('|'));

/** An attribute's page, a section of its Term's. */
const attributePath = (
	param: string,
	termId: string | null | undefined,
	attrId: string,
): string | null =>
	termId == null || termId === ''
		? null
		: `${focusUrl('/terms', termId)}&${param}=${encodeURIComponent(attrId)}`;

const group = (
	title: string,
	items: { name: string | null; href: string | null }[],
): EnrichmentGroup[] => {
	const links = items.flatMap(({ name, href }) =>
		href == null ? [] : [{ label: name ?? '(unnamed)', href }],
	);
	return links.length > 0 ? [{ title, links }] : [];
};

/** The pages a Supplement's digest enriched, grouped by kind; empty groups are left out. */
export const enrichmentLinks = (enrichment: SupplementEnrichment | undefined): EnrichmentGroup[] =>
	enrichment == null
		? []
		: [
				...group(
					'Terms',
					enrichment.terms.map((t) => ({ name: t.name, href: focusUrl('/terms', t.id) })),
				),
				...group(
					'Column Attributes',
					enrichment.column_attributes.map((a) => ({
						name: a.name,
						href: attributePath('colAttr', a.term_id, a.id),
					})),
				),
				...group(
					'SQL Attributes',
					enrichment.sql_attributes.map((a) => ({
						name: a.name,
						href: attributePath('sqlAttr', a.term_id, a.id),
					})),
				),
				...group(
					'Tables',
					enrichment.tables.map((t) => ({
						name: t.name,
						href: catalogPath(t.database_id, t.schema_id, t.id),
					})),
				),
				...group(
					'Columns',
					enrichment.columns.map((c) => ({
						name: c.table_name && c.name ? `${c.table_name}.${c.name}` : c.name,
						href: catalogPath(c.database_id, c.schema_id, c.table_id, c.id),
					})),
				),
			];
