// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from 'vitest';
import { buildSelectableDatabaseItems, resolvePickerNames } from './selectableDatabases';

describe('buildSelectableDatabaseItems', () => {
	it('includes undiscovered saved schemas as unavailable so they stay removable', () => {
		const items = buildSelectableDatabaseItems(['Sales'], ['legacy'], ['legacy']);

		expect(items).toEqual([
			{ name: 'Sales', available: true },
			{ name: 'legacy', available: false },
		]);
	});

	it('keeps an undiscovered saved schema visible after it is unchecked until saved', () => {
		const items = buildSelectableDatabaseItems(['Sales'], [], ['legacy']);

		expect(items).toEqual([
			{ name: 'Sales', available: true },
			{ name: 'legacy', available: false },
		]);
	});

	it('still lists undiscovered saved schemas when discovery returns nothing', () => {
		const items = buildSelectableDatabaseItems([], ['legacy'], ['legacy']);

		expect(items).toEqual([{ name: 'legacy', available: false }]);
	});

	it('deduplicates discovered, selected, and saved names without marking discovered ones unavailable', () => {
		const items = buildSelectableDatabaseItems(
			['dbo', 'sales', 'dbo'],
			['sales', 'legacy', 'legacy'],
			['dbo', 'legacy'],
		);

		expect(items).toEqual([
			{ name: 'dbo', available: true },
			{ name: 'sales', available: true },
			{ name: 'legacy', available: false },
		]);
	});
});

describe('resolvePickerNames', () => {
	it('maps saved Databricks lowercase schema onto discovered casing without an unavailable row', () => {
		const matches = { sales: ['Sales'] };
		const selected = resolvePickerNames(['sales'], matches);
		const saved = resolvePickerNames(['sales'], matches);

		expect(selected).toEqual(['Sales']);
		expect(buildSelectableDatabaseItems(['Sales', 'Billing'], selected, saved)).toEqual([
			{ name: 'Sales', available: true },
			{ name: 'Billing', available: true },
		]);
		// Unchecking Sales does not resurrect a phantom "sales (unavailable)" row.
		expect(buildSelectableDatabaseItems(['Sales', 'Billing'], [], saved)).toEqual([
			{ name: 'Sales', available: true },
			{ name: 'Billing', available: true },
		]);
	});

	it('keeps all folded matches and unresolved entries without duplicates', () => {
		expect(
			resolvePickerNames(['Sales', 'sales', 'legacy', 'constructor'], {
				Sales: ['SALES', 'sales'],
			}),
		).toEqual(['SALES', 'sales', 'legacy', 'constructor']);
		expect(resolvePickerNames(['Sales'], {})).toEqual(['Sales']);
	});
});
