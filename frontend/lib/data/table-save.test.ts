// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from 'vitest';
import type { Table } from '../../types/datasources';
import { mergeSaved, partialTableEdit, shownTables } from './table-save';

const tag = (id: string) => ({ id, name: id });

const table = (id: string, extra: Partial<Table> = {}): Table => ({
	id,
	name: id,
	database_name: 'db',
	schema_name: 'public',
	columns_count: 3,
	columns: [],
	table_type: null,
	...extra,
});

describe('partialTableEdit', () => {
	it('keeps the tags a failed save got to and the fields it wrote', () => {
		expect(
			partialTableEdit({
				error: true,
				tags: [tag('A'), tag('B')],
				applied: { description: 'new' },
			}),
		).toEqual({ description: 'new', tags: [tag('A'), tag('B')] });
	});

	it('is null when the failure reported nothing', () => {
		expect(partialTableEdit({ error: true, message: 'nope' })).toBeNull();
	});
});

describe('shownTables', () => {
	// Save [A], then save [A, B, C] where B lands and C fails.
	const afterPartialFailure = () => {
		let saved = mergeSaved({}, { t1: { tags: [tag('A')] } }, {});
		saved = mergeSaved(
			saved,
			{},
			{
				t1: partialTableEdit({ error: true, tags: [tag('A'), tag('B')] }) ?? {},
			},
		);
		return saved;
	};

	it('shows the partial result for a table read outside the tree', () => {
		const shown = shownTables([], [table('t1')], afterPartialFailure());
		expect(shown[0].tags).toEqual([tag('A'), tag('B')]);
	});

	it('shows the fields a failed save wrote for a table read outside the tree', () => {
		const saved = mergeSaved(
			{},
			{},
			{
				t1: partialTableEdit({ error: true, applied: { description: 'new' } }) ?? {},
			},
		);
		expect(shownTables([], [table('t1', { description: 'old' })], saved)[0].description).toBe(
			'new',
		);
	});

	it('uses a tree table as it is, whatever an older overlay says', () => {
		// The tree was patched with [A, B]; the overlay still holds the earlier [A].
		const inTree = table('t1', { tags: [tag('A'), tag('B')] });
		const shown = shownTables([inTree], [], { t1: { tags: [tag('A')] } });
		expect(shown[0].tags).toEqual([tag('A'), tag('B')]);
	});
});
