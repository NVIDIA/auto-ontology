// SPDX-FileCopyrightText: Copyright (c) 2026 workdd
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from 'vitest';
import type { TableSemanticFk } from '@/types/exploration';
import {
	NOT_MEASURED,
	formatContainment,
	formatDistance,
	formatJoinVerified,
	semanticFkRows,
} from './semanticFk';

const fk = (overrides: Partial<TableSemanticFk> = {}): TableSemanticFk => ({
	source_table_id: 'orders',
	source_table_name: 'orders',
	source_schema_name: 'public',
	source_column_id: 'orders.customer_id',
	source_column_name: 'customer_id',
	target_table_id: 'customers',
	target_table_name: 'customers',
	target_schema_name: 'public',
	target_column_id: 'customers.id',
	target_column_name: 'id',
	column_attribute_id: 'attr-customer-id',
	use_in_join_paths: true,
	method: 'value_confirmed',
	containment: 0.984,
	vector_distance: 0.2134,
	join_verified: true,
	rationale: 'customer_id holds customer ids',
	data_backed: true,
	...overrides,
});

describe('semanticFkRows', () => {
	it('reads an edge leaving the table as outgoing, this side first', () => {
		const [row] = semanticFkRows('orders', [fk()]);
		expect(row.direction).toBe('outgoing');
		expect(row.here).toBe('public.orders.customer_id');
		expect(row.there).toBe('public.customers.id');
	});

	it('reads the same edge from the referenced table as incoming', () => {
		const [row] = semanticFkRows('customers', [fk()]);
		expect(row.direction).toBe('incoming');
		expect(row.here).toBe('public.customers.id');
		expect(row.there).toBe('public.orders.customer_id');
	});

	it('lists a self-reference once, as outgoing', () => {
		const self = fk({
			source_table_id: 'dept',
			target_table_id: 'dept',
			source_table_name: 'dept',
			target_table_name: 'dept',
			source_column_name: 'parent_dept_cd',
			target_column_name: 'dept_cd',
		});
		const rows = semanticFkRows('dept', [self]);
		expect(rows).toHaveLength(1);
		expect(rows[0].direction).toBe('outgoing');
	});

	it('keeps the server order', () => {
		const rows = semanticFkRows('orders', [
			fk(),
			fk({ source_table_id: 'payments', source_column_id: 'payments.order_id' }),
		]);
		expect(rows.map((row) => row.direction)).toEqual(['outgoing', 'incoming']);
	});

	it('shows an edge made before methods were recorded as unknown and not data-backed', () => {
		const [row] = semanticFkRows('orders', [
			fk({
				method: null,
				containment: null,
				vector_distance: null,
				join_verified: null,
				rationale: null,
				data_backed: false,
			}),
		]);
		expect(row.method).toBe('unknown');
		expect(row.methodHint).toMatch(/before the method was recorded/);
		expect(row.dataBacked).toBe(false);
		expect([row.containment, row.distance, row.joinVerified]).toEqual([
			NOT_MEASURED,
			NOT_MEASURED,
			NOT_MEASURED,
		]);
		expect(row.rationale).toBeNull();
	});

	it('keeps an unverified pick unverified even when the join returned a row', () => {
		const [row] = semanticFkRows('orders', [fk({ method: 'llm_pick', data_backed: false })]);
		expect(row.dataBacked).toBe(false);
		expect(row.joinVerified).toBe('Yes');
		expect(row.methodHint).toMatch(/not checked against the values/);
	});

	it('treats a blank rationale as none', () => {
		const [row] = semanticFkRows('orders', [fk({ rationale: '   ' })]);
		expect(row.rationale).toBeNull();
	});

	it('leaves out a missing schema name instead of printing an empty part', () => {
		const [row] = semanticFkRows('orders', [fk({ source_schema_name: null })]);
		expect(row.here).toBe('orders.customer_id');
	});
});

it('keys an edge to each column that owns the attribute apart', () => {
	const rows = semanticFkRows('orders', [
		fk(),
		fk({ target_column_id: 'customers_archive.id', target_table_name: 'customers_archive' }),
	]);
	expect(new Set(rows.map((row) => row.key)).size).toBe(2);
});

describe('formatters', () => {
	it('rounds containment to a whole percent', () => {
		expect(formatContainment(0.984)).toBe('98%');
		expect(formatContainment(1)).toBe('100%');
		expect(formatContainment(0)).toBe('0%');
	});

	it('prints distance to two decimals', () => {
		expect(formatDistance(0.2134)).toBe('0.21');
		expect(formatDistance(0)).toBe('0.00');
	});

	it('says whether the join returned a row', () => {
		expect(formatJoinVerified(true)).toBe('Yes');
		expect(formatJoinVerified(false)).toBe('No');
		expect(formatJoinVerified(null)).toBe(NOT_MEASURED);
	});
});
