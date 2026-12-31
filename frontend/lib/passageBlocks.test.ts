// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from 'vitest';
import { passageBlocks } from './passageBlocks';

describe('passageBlocks', () => {
	it('cuts a table out of the text around it', () => {
		const passage =
			'Store hours\n\n| Store | Opens |\n| --- | :-: |\n| Lethbridge | 09:00 |\n\nClosed on holidays.';
		expect(passageBlocks(passage)).toEqual([
			{ type: 'text', text: 'Store hours' },
			{ type: 'table', header: ['Store', 'Opens'], rows: [['Lethbridge', '09:00']] },
			{ type: 'text', text: 'Closed on holidays.' },
		]);
	});

	it('leaves text that is not a table as it was written', () => {
		const passage = '  *Keep* <b>this</b>\n\na | b\n---\n- item';
		expect(passageBlocks(passage)).toEqual([{ type: 'text', text: passage }]);
	});

	it('keeps an escaped pipe in its cell, and every cell of an uneven row', () => {
		const passage = '| A | B |\n|---|---|\n| x \\| y | |\n| 1 |\n| 1 | 2 | 3 |';
		expect(passageBlocks(passage)).toEqual([
			{
				type: 'table',
				header: ['A', 'B'],
				rows: [
					['x | y', ''],
					['1', ''],
					['1', '2', '3'],
				],
			},
		]);
	});

	it('reads two tables, and one without outer pipes', () => {
		const passage = 'A | B\n--- | ---\n1 | 2\n\n| C |\n|---|\n| 3 |';
		expect(passageBlocks(passage).map((block) => block.type)).toEqual(['table', 'table']);
	});
});
