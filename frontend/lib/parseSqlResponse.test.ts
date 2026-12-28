// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from 'vitest';

import { parseSqlResponse } from './parseSqlResponse';

describe('parseSqlResponse', () => {
	it('reads the rows the backend sends for a query result', () => {
		expect(parseSqlResponse('["[{\\"city\\":\\"Marlow\\",\\"tickets\\":3}]"]')).toEqual({
			columns: ['city', 'tickets'],
			rows: [{ city: 'Marlow', tickets: '3' }],
		});
	});

	it.each(['["[]"]', '[]'])('reads %s as a table with no rows', (payload) => {
		expect(parseSqlResponse(payload)).toEqual({ columns: [], rows: [] });
	});

	it.each(['', 'The query failed.', '{"error":"timeout"}', '[1, 2]'])(
		'does not take %j for a table',
		(payload) => {
			expect(parseSqlResponse(payload)).toBeNull();
		},
	);
});
