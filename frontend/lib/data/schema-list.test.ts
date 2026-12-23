// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from 'vitest';
import type { Schema } from '../../types/datasources';
import { schemasToCsv, searchSchemas } from './schema-list';

const schema = (name: string, extra: Partial<Schema> = {}): Schema => ({
	id: name,
	schema_name: name,
	tables_count: 2,
	tables: [],
	...extra,
});

const schemas = [schema('Sales'), schema('hr'), schema('=cmd')];

describe('searchSchemas', () => {
	it('matches the name ignoring case and surrounding space', () => {
		expect(searchSchemas(schemas, ' SAL').map((s) => s.schema_name)).toEqual(['Sales']);
	});

	it('returns every schema for a blank query', () => {
		expect(searchSchemas(schemas, ' ')).toEqual(schemas);
	});
});

describe('schemasToCsv', () => {
	it('writes name, owner and table count, guarding formula-like names', () => {
		const csv = schemasToCsv(
			[schema('Sales', { owner_id: 'u1', created: '2021-11-26T00:00:00Z' }), schema('=cmd')],
			[{ id: 'u1', name: 'Ada' } as never],
		);
		expect(csv.split('\r\n')).toEqual([
			'"Name","Owner","Tables","Added"',
			'"Sales","Ada","2","2021-11-26T00:00:00Z"',
			'"\'=cmd","Unassigned","2",""',
		]);
	});
});
