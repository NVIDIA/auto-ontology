// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from 'vitest';
import { ConnectionType } from '../../../enums/connection';
import {
	buildSelectableDatabaseItems,
	normalizeConnectionType,
	preservesFieldWhitespace,
	resolvePickerNames,
} from './selectableDatabases';

describe('buildSelectableDatabaseItems', () => {
	it('omits unavailable rows by default so non-SQL-Server connectors stay unchanged', () => {
		const items = buildSelectableDatabaseItems(['Sales'], ['sales'], ['sales']);

		expect(items).toEqual([{ name: 'Sales', available: true }]);
	});

	it('includes undiscovered saved schemas as unavailable when enabled', () => {
		const items = buildSelectableDatabaseItems(['dbo'], ['legacy'], ['legacy'], true);

		expect(items).toEqual([
			{ name: 'dbo', available: true },
			{ name: 'legacy', available: false },
		]);
	});

	it('keeps an undiscovered saved schema visible after it is unchecked until saved', () => {
		const items = buildSelectableDatabaseItems(['dbo'], [], ['legacy'], true);

		expect(items).toEqual([
			{ name: 'dbo', available: true },
			{ name: 'legacy', available: false },
		]);
	});

	it('still lists undiscovered saved schemas when discovery returns nothing', () => {
		const items = buildSelectableDatabaseItems([], ['legacy'], ['legacy'], true);

		expect(items).toEqual([{ name: 'legacy', available: false }]);
	});

	it('deduplicates discovered, selected, and saved names without marking discovered ones unavailable', () => {
		const items = buildSelectableDatabaseItems(
			['dbo', 'sales', 'dbo'],
			['sales', 'legacy', 'legacy'],
			['dbo', 'legacy'],
			true,
		);

		expect(items).toEqual([
			{ name: 'dbo', available: true },
			{ name: 'sales', available: true },
			{ name: 'legacy', available: false },
		]);
	});
});

describe('SQL Server schema picker', () => {
	it('checks the discovered spelling without creating a second unavailable row', () => {
		const matches = { Sales: ['sales'] };
		const selected = resolvePickerNames(['Sales'], matches);
		const saved = resolvePickerNames(['Sales'], matches);
		expect(selected).toEqual(['sales']);
		expect(buildSelectableDatabaseItems(['sales'], selected, saved, true)).toEqual([
			{ name: 'sales', available: true },
		]);
		expect(buildSelectableDatabaseItems(['sales'], [], saved, true)).toEqual([
			{ name: 'sales', available: true },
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

describe('SQL Server edit form helpers', () => {
	it('normalizes sqlserver and padded/uppercase aliases onto ConnectionType.MSSQL', () => {
		expect(normalizeConnectionType('sqlserver')).toBe(ConnectionType.MSSQL);
		expect(normalizeConnectionType(' SQLSERVER ')).toBe(ConnectionType.MSSQL);
		expect(normalizeConnectionType('MSSQL')).toBe(ConnectionType.MSSQL);
		expect(normalizeConnectionType('databricks')).toBe(ConnectionType.DATABRICKS);
	});

	it('preserves password whitespace only for SQL Server passwords', () => {
		expect(preservesFieldWhitespace(ConnectionType.MSSQL, 'password')).toBe(true);
		expect(preservesFieldWhitespace(ConnectionType.MSSQL, 'host')).toBe(false);
		expect(preservesFieldWhitespace(ConnectionType.POSTGRESQL, 'password')).toBe(false);
	});
});
