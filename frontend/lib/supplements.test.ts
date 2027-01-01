// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from 'vitest';
import type { SupplementEnrichment } from '@/types/supplements';
import {
	SUPPLEMENTS_PAGE,
	enrichmentLinks,
	sqlAttributeOriginItems,
	supplementEdit,
	supplementNoteItems,
} from './supplements';

const current = { name: 'High', description: 'A paid tier.' };

describe('supplementEdit', () => {
	it('clears the digests when the description changes', () => {
		expect(supplementEdit(current, { description: 'A paid tier above Low.' })).toEqual({
			description: 'A paid tier above Low.',
			digests: {},
		});
	});

	it('clears the digests when the name changes', () => {
		expect(supplementEdit(current, { name: 'Highest' })).toEqual({
			name: 'Highest',
			digests: {},
		});
	});

	it('keeps the digests when the same text is saved again', () => {
		expect(supplementEdit(current, { ...current })).toEqual(current);
	});

	it('ignores fields that are not strings', () => {
		expect(supplementEdit(current, { name: 3, description: null })).toEqual({});
	});
});

describe('supplementNoteItems', () => {
	it('heads each note with its Supplement and table, and keys it by its id', () => {
		expect(
			supplementNoteItems([
				{
					id: 'n1',
					supplement_id: 's1',
					supplement_name: 'High',
					table_name: 'zones',
					text: 'Paid.',
				},
				{ id: 'n2', supplement_id: 's2', supplement_name: null, text: 'Gone.' },
				{
					id: 'n3',
					supplement_id: 's1',
					supplement_name: 'High',
					column_name: 'SeatsDesired',
					text: 'Per tier.',
				},
			]),
		).toEqual([
			{ id: 'n1', label: 'High · zones', text: 'Paid.' },
			{ id: 'n2', label: 'Deleted Supplement', text: 'Gone.' },
			{ id: 'n3', label: 'High · SeatsDesired', text: 'Per tier.' },
		]);
	});

	it('removes a note by its id', async () => {
		const removed: string[] = [];
		const [item] = supplementNoteItems(
			[{ id: 'n1', supplement_id: 's1', supplement_name: 'High', text: 'Paid.' }],
			async (noteId) => {
				removed.push(noteId);
				return null;
			},
		);

		expect(await item.onRemove?.()).toBeNull();
		expect(removed).toEqual(['n1']);
	});
});

describe('sqlAttributeOriginItems', () => {
	it('links the Supplement a SQL attribute was drafted from', () => {
		expect(sqlAttributeOriginItems({ id: 's1', name: 'Tiers' })).toEqual([
			{ label: 'Supplement', text: 'Tiers', href: SUPPLEMENTS_PAGE },
		]);
	});

	it('names a deleted Supplement without a link', () => {
		expect(sqlAttributeOriginItems({ id: 's1', name: null })).toEqual([
			{ label: 'Supplement', text: 'Deleted Supplement' },
		]);
	});

	it('has nothing for an attribute no Supplement drafted', () => {
		expect(sqlAttributeOriginItems(null)).toEqual([]);
		expect(sqlAttributeOriginItems(undefined)).toEqual([]);
	});
});

describe('enrichmentLinks', () => {
	const enrichment: SupplementEnrichment = {
		supplement_id: 's1',
		terms: [{ id: 't 1', name: 'Seats' }],
		column_attributes: [
			{ id: 'a1', name: 'High Seats', term_id: 't 1' },
			{ id: 'a2', name: 'Unowned', term_id: null },
		],
		sql_attributes: [{ id: 'q1', name: 'Paid Seats', term_id: 't 1' }],
		tables: [{ id: 'tb', name: 'balance', schema_id: 'sc', database_id: 'db' }],
		columns: [
			{
				id: 'c1',
				name: 'High',
				table_id: 'tb',
				table_name: 'balance',
				schema_id: 'sc',
				database_id: null,
			},
		],
	};

	it('links each enriched page and leaves out what has no page', () => {
		expect(enrichmentLinks(enrichment)).toEqual([
			{ title: 'Terms', links: [{ label: 'Seats', href: '/terms?focus=t%201' }] },
			{
				title: 'Column Attributes',
				links: [{ label: 'High Seats', href: '/terms?focus=t%201&colAttr=a1' }],
			},
			{
				title: 'SQL Attributes',
				links: [{ label: 'Paid Seats', href: '/terms?focus=t%201&sqlAttr=q1' }],
			},
			{ title: 'Tables', links: [{ label: 'balance', href: '/data?focus=db%7Csc%7Ctb' }] },
		]);
	});

	it('has nothing for a Supplement no compile digested', () => {
		expect(enrichmentLinks(undefined)).toEqual([]);
	});
});
