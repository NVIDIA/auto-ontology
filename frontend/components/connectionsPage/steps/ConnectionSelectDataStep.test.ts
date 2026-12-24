// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from 'vitest';
import { buildSelectableDatabaseItems } from './selectableDatabases';

describe('buildSelectableDatabaseItems', () => {
	it('includes undiscovered saved schemas as unavailable so they stay removable', () => {
		const items = buildSelectableDatabaseItems(['dbo'], ['legacy'], ['legacy']);

		expect(items).toEqual([
			{ name: 'dbo', available: true },
			{ name: 'legacy', available: false },
		]);
	});

	it('keeps an undiscovered saved schema visible after it is unchecked until saved', () => {
		const items = buildSelectableDatabaseItems(['dbo'], [], ['legacy']);

		expect(items).toEqual([
			{ name: 'dbo', available: true },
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
