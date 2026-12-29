// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useEffect, useSyncExternalStore } from 'react';
import { useSession } from '@/auth/auth-client';
import { GLOBAL_SEARCH_MIN_QUERY_LENGTH } from '@/constants/search';
import { clearQueuedDiscoverySearches } from '@/lib/queuedDiscoverySearch';
import type { DiscoveryFilters } from '@/types/discovery';
import type { RecentSearch } from '@/types/search';

/** The design's list shows eight rows; older searches fall off the end. */
export const RECENT_SEARCHES_LIMIT = 8;

const STORAGE_PREFIX = 'auto_ontology.recentSearches';

// The history belongs to whoever is signed in: another account on the same browser profile must
// not read it, so it is stored under the user's id, and is neither read nor written without one.
let ownerId: string | null = null;
const storageKey = (): string | null => (ownerId === null ? null : `${STORAGE_PREFIX}.${ownerId}`);

const EMPTY: readonly RecentSearch[] = [];

// `useSyncExternalStore` needs a stable snapshot between changes, so the parsed
// list is cached against the raw string it came from.
let cachedRaw: string | null = null;
let cachedList: readonly RecentSearch[] = EMPTY;
const listeners = new Set<() => void>();

const isStringArrayOrNull = (value: unknown): boolean =>
	value === null || (Array.isArray(value) && value.every((item) => typeof item === 'string'));

const isObjectOrNull = (value: unknown): boolean =>
	value === null || (typeof value === 'object' && !Array.isArray(value));

// Stored text is not trusted: the list renders these filters, so a malformed shape is dropped here
// rather than thrown on while drawing.
const isDiscoveryFilters = (value: unknown): value is DiscoveryFilters => {
	if (typeof value !== 'object' || value === null) return false;
	const filters = value as Record<string, unknown>;
	return (
		['objects', 'tags', 'data', 'owners', 'dataTypes', 'certification'].every((key) =>
			isStringArrayOrNull(filters[key]),
		) &&
		['modified', 'documentation', 'columnsCount', 'attributesCount'].every((key) =>
			isObjectOrNull(filters[key]),
		) &&
		typeof filters.description === 'boolean' &&
		typeof filters.tagNames === 'boolean'
	);
};

const isRecentSearch = (value: unknown): value is RecentSearch =>
	typeof value === 'object' &&
	value !== null &&
	typeof (value as RecentSearch).term === 'string' &&
	((value as RecentSearch).summary === null ||
		typeof (value as RecentSearch).summary === 'string') &&
	((value as RecentSearch).filters === null ||
		isDiscoveryFilters((value as RecentSearch).filters));

const readRaw = (): string | null => {
	const key = storageKey();
	if (key === null) return null;
	try {
		return window.localStorage.getItem(key);
	} catch {
		return null;
	}
};

const snapshot = (): readonly RecentSearch[] => {
	const raw = readRaw();
	if (raw === cachedRaw) return cachedList;
	cachedRaw = raw;
	try {
		const parsed: unknown = raw === null ? [] : JSON.parse(raw);
		cachedList = Array.isArray(parsed)
			? parsed.filter(isRecentSearch).slice(0, RECENT_SEARCHES_LIMIT)
			: EMPTY;
	} catch {
		cachedList = EMPTY;
	}
	return cachedList;
};

const notify = () => listeners.forEach((listener) => listener());

const subscribe = (listener: () => void) => {
	listeners.add(listener);
	// Another tab's searches arrive as a storage event.
	const handleStorage = (event: StorageEvent) => {
		if (event.key === storageKey()) listener();
	};
	window.addEventListener('storage', handleStorage);
	return () => {
		listeners.delete(listener);
		window.removeEventListener('storage', handleStorage);
	};
};

const sameSearch = (a: RecentSearch, b: RecentSearch) =>
	a.term === b.term && JSON.stringify(a.filters) === JSON.stringify(b.filters);

/**
 * Remember a search, newest first. Running the same search again moves it to
 * the top instead of listing it twice. A term too short to search is not kept unless filters carry it.
 */
export const addRecentSearch = (search: RecentSearch): void => {
	const key = storageKey();
	if (key === null) return;
	const term = search.term.trim();
	// A search by filters alone has no term, which Discovery runs all the same. A term that is
	// there but too short to search is never kept, filters or not.
	const searchable =
		term.length >= GLOBAL_SEARCH_MIN_QUERY_LENGTH || (term === '' && search.filters !== null);
	if (!searchable) return;
	const entry = { ...search, term };
	const next = [entry, ...snapshot().filter((existing) => !sameSearch(existing, entry))].slice(
		0,
		RECENT_SEARCHES_LIMIT,
	);
	try {
		window.localStorage.setItem(key, JSON.stringify(next));
	} catch {
		// Storage full or blocked: the list is a convenience, so searching goes on without it.
		return;
	}
	notify();
};

/** The searches this browser has run, newest first. Empty on the server. */
export const useRecentSearches = (): readonly RecentSearch[] => {
	const { data } = useSession();
	const userId = data?.user.id ?? null;
	useEffect(() => {
		if (ownerId === userId) return;
		// A search queued for Discovery is the previous account's too; Back must not reopen it.
		if (ownerId !== null) clearQueuedDiscoverySearches();
		ownerId = userId;
		notify();
		try {
			// Before histories were kept per user they shared one key, readable by anyone after.
			window.localStorage.removeItem(STORAGE_PREFIX);
		} catch {
			// Blocked storage has nothing to clear.
		}
	}, [userId]);
	const list = useSyncExternalStore(subscribe, snapshot, () => EMPTY);
	// Until the effect has handed the store to this user, the list is still the last one's.
	return ownerId === userId ? list : EMPTY;
};
