// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from 'vitest';
import type { SupplementEnrichment } from '@/api/settings';
import { enrichmentLinks, supplementEdit, supplementNoteItems } from './supplements';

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
	it('heads each note with its Supplement and table', () => {
		expect(
			supplementNoteItems([
				{
					supplement_id: 's1',
					supplement_name: 'High',
					table_name: 'zones',
					text: 'Paid.',
				},
				{ supplement_id: 's2', supplement_name: null, text: 'Gone.' },
			]),
		).toEqual([
			{ label: 'High · zones', text: 'Paid.' },
			{ label: 'Deleted Supplement', text: 'Gone.' },
		]);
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
