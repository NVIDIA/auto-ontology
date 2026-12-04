// SPDX-FileCopyrightText: Copyright (c) 2026, andersonlin
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { afterEach, expect, it, vi } from 'vitest';
import {
	readRetainedFilePreferences,
	sortOptions,
	writeRetainedFilePreferences,
} from './retained-file-preferences';

afterEach(() => vi.unstubAllGlobals());

it('restores only the view preferences saved for the same account', () => {
	const entries = new Map<string, string>();
	vi.stubGlobal('window', {
		localStorage: {
			getItem: (key: string) => entries.get(key) ?? null,
			setItem: (key: string, value: string) => entries.set(key, value),
		},
	});
	const defaults = readRetainedFilePreferences('first');
	const view = { filters: { name: '订单', kind: 'sqlite' }, sort: sortOptions[5] };
	writeRetainedFilePreferences('first', view);
	expect(readRetainedFilePreferences('first')).toEqual(view);
	expect(readRetainedFilePreferences('second')).toEqual(defaults);
	writeRetainedFilePreferences('first', defaults);
	expect(readRetainedFilePreferences('first')).toEqual(defaults);
});

it('ignores obsolete filter or sort values and any saved file selection', () => {
	const saved = {
		name: 'sales',
		kind: 'unknown',
		sortField: 'path',
		sortDirection: 1,
		checked: ['old.db'],
	};
	vi.stubGlobal('window', { localStorage: { getItem: () => JSON.stringify(saved) } });
	expect(readRetainedFilePreferences('first')).toEqual({
		filters: { name: 'sales', kind: '' },
		sort: sortOptions[0],
	});
});

it('keeps the list usable when stored data is corrupt or browser storage is blocked', () => {
	const defaults = readRetainedFilePreferences(undefined);
	vi.stubGlobal('window', { localStorage: { getItem: () => '{' } });
	expect(readRetainedFilePreferences('first')).toEqual(defaults);
	vi.stubGlobal('window', {
		get localStorage() {
			throw new Error('Unavailable');
		},
	});
	expect(readRetainedFilePreferences('first')).toEqual(defaults);
	expect(() => writeRetainedFilePreferences('first', defaults)).not.toThrow();
});
