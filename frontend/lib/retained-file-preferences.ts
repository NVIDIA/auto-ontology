// SPDX-FileCopyrightText: Copyright (c) 2026, andersonlin
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { ConnectionType } from '../enums/connection';

export const sortOptions = [
	{ field: 'modified_at', direction: -1, label: 'Modified time (newest first)' },
	{ field: 'modified_at', direction: 1, label: 'Modified time (oldest first)' },
	{ field: 'name', direction: 1, label: 'Filename (ascending)' },
	{ field: 'name', direction: -1, label: 'Filename (descending)' },
	{ field: 'size', direction: 1, label: 'File size (smallest first)' },
	{ field: 'size', direction: -1, label: 'File size (largest first)' },
] as const;

const storageKey = (userId: string) => `auto_ontology.retainedFiles.view.${userId}`;

type Preferences = {
	filters: { name: string; kind: string };
	sort: (typeof sortOptions)[number];
};

export const defaultRetainedFilePreferences: Preferences = {
	filters: { name: '', kind: '' },
	sort: sortOptions[0],
};

export const readRetainedFilePreferences = (userId: string | undefined): Preferences => {
	if (!userId || typeof window === 'undefined') return defaultRetainedFilePreferences;
	try {
		const raw = window.localStorage.getItem(storageKey(userId));
		if (!raw) return defaultRetainedFilePreferences;
		const saved: Record<string, unknown> | null = JSON.parse(raw);
		return {
			filters: {
				name: typeof saved?.name === 'string' ? saved.name : '',
				kind:
					saved?.kind === ConnectionType.DUCKDB || saved?.kind === ConnectionType.SQLITE
						? saved.kind
						: '',
			},
			sort:
				sortOptions.find(
					(option) =>
						option.field === saved?.sortField &&
						option.direction === saved?.sortDirection,
				) ?? defaultRetainedFilePreferences.sort,
		};
	} catch {
		return defaultRetainedFilePreferences;
	}
};

export const writeRetainedFilePreferences = (
	userId: string | undefined,
	{ filters, sort }: Preferences,
) => {
	if (!userId || typeof window === 'undefined') return;
	try {
		window.localStorage.setItem(
			storageKey(userId),
			JSON.stringify({
				name: filters.name,
				kind: filters.kind,
				sortField: sort.field,
				sortDirection: sort.direction,
			}),
		);
	} catch {
		// The current dialog still works when browser storage is unavailable.
	}
};
