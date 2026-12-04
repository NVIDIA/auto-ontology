// SPDX-FileCopyrightText: Copyright (c) 2026, andersonlin
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { expect, it } from 'vitest';
import { describeCleanup, filesForDraftCleanup } from './database-uploads';

it('only offers draft uploads and the currently reused version on cancel', () => {
	const first = `.uploads/${'a'.repeat(64)}/orders.db`;
	const second = `.uploads/${'b'.repeat(64)}/orders.db`;
	const uploads = [first];
	expect(filesForDraftCleanup(uploads, second, second)).toEqual([first, second]);
	expect(filesForDraftCleanup(uploads, first, first)).toEqual([first]);
	expect(filesForDraftCleanup(uploads, second, 'shared/orders.db')).toEqual([first]);
	expect(filesForDraftCleanup([], second, '')).toEqual([]);
	expect(filesForDraftCleanup([], '', first)).toEqual([]);
	expect(uploads).toEqual([first]);
});

it('identifies each cleanup outcome even when versions share a filename', () => {
	const path = (digest: string) => `.uploads/${digest.repeat(64)}/same.db`;
	const message = describeCleanup({
		removed: [path('a')],
		already_missing: [path('b')],
		in_use: [path('c')],
		failed: [path('d')],
	});
	for (const [label, digest] of [
		['Files removed', 'a'],
		['Already removed', 'b'],
		['Files in use were kept', 'c'],
		['Could not remove', 'd'],
	]) {
		expect(message).toContain(`${label}: 1 — same.db (version ${digest.repeat(8)})`);
	}
});
